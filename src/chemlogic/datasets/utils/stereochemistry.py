from __future__ import annotations

from rdkit import Chem

_ATROPISOMER_STEREO = (
    Chem.BondStereo.STEREOATROPCW,
    Chem.BondStereo.STEREOATROPCCW,
)

_ATOM_STEREO_TYPES = (
    Chem.StereoType.Atom_Tetrahedral,
    Chem.StereoType.Atom_SquarePlanar,
    Chem.StereoType.Atom_TrigonalBipyramidal,
    Chem.StereoType.Atom_Octahedral,
)

_BOND_STEREO_TYPES = (
    Chem.StereoType.Bond_Double,
    Chem.StereoType.Bond_Atropisomer,
    Chem.StereoType.Bond_Cumulene_Even,
)

_STATES = {
    Chem.StereoSpecified.Specified: "specified",
    Chem.StereoSpecified.Unspecified: "unspecified",
    Chem.StereoSpecified.Unknown: "unknown",
}


def _to_mol(mol_or_smiles: Chem.Mol | str) -> Chem.Mol:
    """Return a mutable copy of ``mol`` or a parsed molecule from ``smiles``."""
    if isinstance(mol_or_smiles, str):
        mol = Chem.MolFromSmiles(mol_or_smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {mol_or_smiles!r}")
        return mol
    return Chem.Mol(mol_or_smiles)


def _prepare(mol_or_smiles: Chem.Mol | str) -> Chem.Mol:
    """Return a heavy-atom copy with stereo and CIP labels assigned.

    The input is never mutated.  Cleaning removes stale tags when there is no
    explicit atropisomer bond; with one, cleaning is skipped so CW/CCW remains
    distinguishable.  ``flagPossibleStereoCenters`` keeps unspecified centers
    visible to :func:`stereo_signature`.
    """
    mol = _to_mol(mol_or_smiles)
    mol = Chem.RemoveHs(mol)
    # Cleaning removes stale tags, but RDKit can normalize atropisomer bond
    # stereo; keep it explicit when present so CW/CCW remain distinguishable.
    has_atropisomer = any(
        bond.GetStereo() in _ATROPISOMER_STEREO for bond in mol.GetBonds()
    )
    Chem.AssignStereochemistry(
        mol,
        cleanIt=not has_atropisomer,
        force=True,
        flagPossibleStereoCenters=True,
    )
    return mol


def assign_cip_labels(mol_or_smiles: Chem.Mol | str) -> dict[int, str]:
    """Return ``{atom_idx: CIP code}`` for stereocenters with an assigned label.

    The molecule is copied and CIP labels are assigned; the input is not
    modified.  Atoms without an assigned label (unspecified centers, for
    example) are omitted.  Double-bond E/Z is not an atom CIP code; use
    :func:`stereo_signature` for ``Bond_Cis``/``Bond_Trans`` descriptors.
    """
    return _cip_labels(_prepare(mol_or_smiles))


def _cip_labels(mol: Chem.Mol) -> dict[int, str]:
    """Return ``{atom_idx: CIP code}`` for atoms with a CIP label."""
    return {
        atom.GetIdx(): atom.GetProp("_CIPCode")
        for atom in mol.GetAtoms()
        if atom.HasProp("_CIPCode")
    }


def _bond_key(bond: Chem.Bond) -> tuple[int, int]:
    begin = bond.GetBeginAtomIdx()
    end = bond.GetEndAtomIdx()
    return (begin, end) if begin <= end else (end, begin)


def _descriptor_name(spec: Chem.StereoInfo) -> str:
    descriptor = spec.descriptor
    name = getattr(descriptor, "name", None)
    return str(name) if name else str(descriptor)


def _atropisomer_entries(mol: Chem.Mol) -> set[tuple]:
    """Entries for atropisomer axes stored directly on bonds."""
    entries = set()
    for bond in mol.GetBonds():
        if bond.GetStereo() == Chem.BondStereo.STEREOATROPCW:
            entries.add(("bond", *_bond_key(bond), "specified", "ATROPCW", 0))
        elif bond.GetStereo() == Chem.BondStereo.STEREOATROPCCW:
            entries.add(("bond", *_bond_key(bond), "specified", "ATROPCCW", 0))
    return entries


def _potential_specs(mol: Chem.Mol) -> list[Chem.StereoInfo]:
    """Return RDKit's potential-stereo specs, tolerating atropisomer axes.

    Atropisomer axes need explicit wedge information to be perceived.  When a
    molecule carries an atropisomer bond, temporarily clear that bond stereo
    before calling FindPotentialStereo (so perception does not trip over the
    missing wedge information) and restore it afterward; the atropisomer is
    also recovered directly from the bond's stereo by the signature.
    """
    atrop = [
        (bond, bond.GetStereo())
        for bond in mol.GetBonds()
        if bond.GetStereo() in _ATROPISOMER_STEREO
    ]
    for bond, _ in atrop:
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    try:
        return list(Chem.FindPotentialStereo(mol))
    finally:
        for bond, stereo in atrop:
            bond.SetStereo(stereo)


def stereo_signature(
    mol: Chem.Mol | str, *, include_unspecified: bool = False
) -> tuple:
    """Return a hashable signature of the stereo in ``mol``.

    Entries are tuples of the form::

        ("atom", atom_idx, state, label_or_cipher, descriptor)
        ("bond", begin_idx, end_idx, state, descriptor, permutation)

    ``state`` is ``"specified"``, ``"unspecified"``, or ``"unknown"``.
    Atom entries carry the CIP code (``"R"``/``"S"``/``"?"``) when one is
    assigned.  By default only specified stereo is included; pass
    ``include_unspecified=True`` to also record unspecified and unknown
    centers/bonds, which is useful for auditing why two inputs differ.

    Atom indices refer to the heavy-atom graph (hydrogens are removed).  The
    input molecule is not modified.
    """
    mol = _prepare(mol)
    cip = _cip_labels(mol)
    entries: set[tuple] = _atropisomer_entries(mol)

    for spec in _potential_specs(mol):
        state = _STATES.get(spec.specified, "unknown")
        if state != "specified" and not include_unspecified:
            continue

        if spec.type in _ATOM_STEREO_TYPES:
            idx = int(spec.centeredOn)
            entries.add(("atom", idx, state, cip.get(idx, "?"), _descriptor_name(spec)))
        elif spec.type in _BOND_STEREO_TYPES:
            bond = mol.GetBondWithIdx(int(spec.centeredOn))
            entries.add(
                (
                    "bond",
                    *_bond_key(bond),
                    state,
                    _descriptor_name(spec),
                    int(spec.permutation),
                )
            )
        else:
            # Keep an unrecognized stereo type visible instead of dropping it.
            entries.add(
                (
                    "other",
                    str(spec.type),
                    str(spec.centeredOn),
                    state,
                    _descriptor_name(spec),
                )
            )

    return tuple(sorted(entries, key=repr))


def stereo_matches(reference: Chem.Mol | str, candidate: Chem.Mol | str) -> bool:
    """Return whether every specified stereo descriptor in ``reference``
    is reproduced by ``candidate``.

    This is subset semantics, not full equality: if the input leaves a center
    unspecified, a candidate that assigns one enantiomer from 3D coordinates
    still matches. Use :func:`stereo_key` when full stereo equivalence is
    required.

    Both molecules are renumbered into canonical order before comparison, so
    the result does not depend on the input atom ordering.
    """
    reference_stereo = set(
        stereo_signature(_canonical_mol(reference), include_unspecified=False)
    )
    candidate_stereo = set(
        stereo_signature(_canonical_mol(candidate), include_unspecified=False)
    )
    return reference_stereo <= candidate_stereo


def canonical_stereo_smiles(mol_or_smiles: Chem.Mol | str) -> str:
    """Return the canonical isomeric SMILES for ``mol``/``smiles``.

    Canonicalization removes input atom-order and encoding differences while
    preserving tetrahedral and double-bond stereo.  RDKit may not represent
    atropisomer stereo in SMILES; use :func:`stereo_key` when that matters.
    """
    mol = _prepare(mol_or_smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def _canonical_order(mol: Chem.Mol) -> list[int]:
    """Return atom indices in RDKit canonical order."""
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=True)
    return sorted(range(mol.GetNumAtoms()), key=lambda idx: ranks[idx])


def _canonical_mol(mol_or_smiles: Chem.Mol | str) -> Chem.Mol:
    """Return a heavy-atom copy renumbered into RDKit canonical order."""
    mol = _to_mol(mol_or_smiles)
    mol = Chem.RemoveHs(mol)
    return Chem.RenumberAtoms(mol, _canonical_order(mol))


def stereo_key(mol_or_smiles: Chem.Mol | str) -> tuple[str, tuple]:
    """Return a canonical stereo key independent of input atom order.

    The molecule is renumbered into RDKit canonical order before the
    signature is computed, so the signature indices (and therefore the key)
    are comparable across different SMILES encodings.  The key is
    ``(canonical_isomeric_smiles, stereo_signature)``.  The signature is
    necessary because canonical SMILES can drop atropisomer stereo; it also
    keeps the key explicit about CIP labels and any stereo type RDKit
    reports.
    """
    canonical_mol = _canonical_mol(mol_or_smiles)
    return (
        Chem.MolToSmiles(canonical_mol, isomericSmiles=True, canonical=True),
        stereo_signature(canonical_mol, include_unspecified=False),
    )


def stereo_report(mol_or_smiles: Chem.Mol | str) -> str:
    """Return a human-readable summary of specified stereo in ``mol``."""
    mol = _prepare(mol_or_smiles)
    parts = []

    for spec in _potential_specs(mol):
        if spec.specified != Chem.StereoSpecified.Specified:
            continue
        if spec.type in _ATOM_STEREO_TYPES:
            parts.append(f"atom {spec.centeredOn}: {_descriptor_name(spec)}")
        elif spec.type in _BOND_STEREO_TYPES:
            bond = mol.GetBondWithIdx(int(spec.centeredOn))
            parts.append(f"bond {_bond_key(bond)}: {_descriptor_name(spec)}")
        else:
            parts.append(f"{spec.type}: {_descriptor_name(spec)}")

    for bond, stereo in (
        (bond, bond.GetStereo())
        for bond in mol.GetBonds()
        if bond.GetStereo() in _ATROPISOMER_STEREO
    ):
        label = "CW" if stereo == Chem.BondStereo.STEREOATROPCW else "CCW"
        parts.append(f"bond {_bond_key(bond)}: atropisomer {label}")

    return "; ".join(parts) if parts else "no specified stereo"
