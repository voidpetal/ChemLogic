from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from chemlogic.datasets.utils.stereochemistry import (
    stereo_matches,
    stereo_report,
    stereo_signature,
)

# Silence RDKit's noisy embedding warnings unless the caller asks for them.
_RDKIT_LOGGER = RDLogger.logger()


@dataclass(frozen=True)
class Conformer3D:
    """A 3D conformer and its per-atom coordinates.

    Attributes:
        mol: RDKit molecule (with explicit hydrogens and a conformer).
        coordinates: ``(n_atoms, 3)`` float array in Angstroms.  When
            ``align=True`` (default) the array is centered and aligned to the
            principal axes; the conformer in ``mol`` is updated to match.
    """

    mol: Chem.Mol
    coordinates: np.ndarray


def _align_to_principal_axes(coordinates: np.ndarray) -> np.ndarray:
    """Center and rotate coordinates onto their principal axes.

    Args:
        coordinates: ``(n_atoms, 3)`` array.

    Returns:
        A new ``(n_atoms, 3)`` array with zero centroid and principal axes
        aligned to x/y/z, ordered by descending variance.
    """
    coords = np.asarray(coordinates, dtype=float)
    centroid = coords.mean(axis=0)
    centered = coords - centroid

    if len(centered) < 3:
        # A single atom has no orientation; two atoms define one axis only.
        return centered

    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    # eigh returns ascending eigenvalues; most variance first.
    order = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, order]

    coordinates = centered @ eigenvectors

    # Fix the sign of each axis deterministically from the data.  Eigenvectors
    # are defined up to sign; without this, the same molecule can come back
    # mirrored/rotated depending on the input orientation.
    for axis in (1, 2):
        if coordinates[np.argmax(np.abs(coordinates[:, axis])), axis] < 0:
            eigenvectors[:, axis] *= -1.0
            coordinates[:, axis] *= -1.0

    # Enforce a right-handed frame; the x-axis sign follows from this.
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 0] *= -1.0
        coordinates[:, 0] *= -1.0

    return coordinates


def _stereochemistry_signature(
    mol: Chem.Mol,
) -> tuple:
    """Return the stereo signature used for 3D verification.

    Thin wrapper over :func:`stereochemistry.stereo_signature`; specified
    tetrahedral centers (with CIP codes) and double-bond stereo are included,
    while unspecified centers are not.
    """
    return stereo_signature(mol, include_unspecified=False)


def _stereochemistry_matches(
    reference: Chem.Mol,
    candidate: Chem.Mol,
) -> bool:
    """Return whether every specified stereo descriptor in ``reference`` is matched."""
    return stereo_matches(reference, candidate)


def _format_stereo(mol: Chem.Mol) -> str:
    return stereo_report(mol)


def _build_conformer(
    mol: Chem.Mol,
    *,
    seed: int,
    optimize: bool,
    align: bool,
    explicit_hydrogens: bool = True,
) -> Conformer3D | None:
    """Embed/optimize/align one conformer, returning None if embedding fails."""
    if explicit_hydrogens:
        mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useRandomCoords = False

    if AllChem.EmbedMolecule(mol, params) != 0:
        # Retry with random initial coordinates for rigid/strained cases.
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None

    if optimize:
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol):
                AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
            elif AllChem.UFFHasAllMoleculeParams(mol):
                AllChem.UFFOptimizeMolecule(mol, maxIters=1000)
        except Exception:
            # Optimization is a refinement, not a requirement for a valid
            # embedded conformer.
            pass

    conf = mol.GetConformer()
    coordinates = np.array(conf.GetPositions(), dtype=float)

    if align:
        coordinates = _align_to_principal_axes(coordinates)
        conf.SetPositions(coordinates)

    return Conformer3D(mol=mol, coordinates=coordinates)


def generate_3d_coordinates(
    smiles: str,
    *,
    seed: int = 42,
    optimize: bool = True,
    align: bool = True,
    explicit_hydrogens: bool = True,
    verify_stereochemistry: bool = True,
    max_stereo_retries: int = 3,
) -> Conformer3D:
    """Generate a 3D conformer for ``smiles`` and return its coordinates.

    Args:
        smiles: Input SMILES string.
        seed: Random seed passed to the ETKDG embedding.  Same seed + same
            RDKit version -> deterministic conformer.
        optimize: Optimize geometries with MMFF94 (or UFF when MMFF parameters
            are unavailable).
        align: Center on the centroid and align to principal axes.
        verify_stereochemistry: If True (default), check that the generated
            conformer preserves the stereochemistry explicitly specified in
            ``smiles`` (tetrahedral centers and double-bond stereo).  If a
            mismatch is found, retry with ``seed + 1``, ... up to
            ``max_stereo_retries`` extra attempts, then raise ValueError.
            Unspecified stereocenters are not enforced.
        max_stereo_retries: Number of extra conformer attempts to make after
            the first when stereochemistry verification fails.

    Returns:
        A :class:`Conformer3D` whose ``coordinates`` array has one row per
        atom, in the same order as ``mol.GetAtoms()``.  Hydrogens are included
        when ``explicit_hydrogens=True`` (default); otherwise the heavy-atom
        graph is embedded.  When verification
        succeeds, the molecule's chiral tags/ bond stereo are assigned from
        the 3D coordinates.

    Raises:
        ValueError: If ``smiles`` is invalid, no conformer can be embedded,
            or specified stereochemistry cannot be matched within the retry
            budget.
    """
    base_mol = Chem.MolFromSmiles(smiles)
    if base_mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    if max_stereo_retries < 0:
        raise ValueError("max_stereo_retries must be non-negative")

    last_result: Conformer3D | None = None
    last_stereo: str | None = None

    for attempt in range(max_stereo_retries + 1):
        result = _build_conformer(
            base_mol,
            seed=seed + attempt,
            optimize=optimize,
            align=align,
            explicit_hydrogens=explicit_hydrogens,
        )
        if result is None:
            continue

        last_result = result
        if not verify_stereochemistry:
            return result

        Chem.AssignStereochemistryFrom3D(result.mol, 0, True)
        if _stereochemistry_matches(base_mol, result.mol):
            return result

        last_stereo = _format_stereo(result.mol)

    if last_result is None:
        raise ValueError(f"Could not embed a 3D conformer for SMILES: {smiles!r}")

    raise ValueError(
        f"Could not generate a 3D conformer matching the input stereochemistry "
        f"for {smiles!r} after {max_stereo_retries + 1} attempt(s). "
        f"Input stereo: {_format_stereo(base_mol)}; last 3D stereo: {last_stereo}. "
        f"Check the SMILES stereochemistry or pass verify_stereochemistry=False."
    )


def coordinates_for_smiles(
    smiles: str,
    *,
    seed: int = 42,
    optimize: bool = True,
    align: bool = True,
    verify_stereochemistry: bool = True,
    max_stereo_retries: int = 3,
) -> np.ndarray:
    """Convenience wrapper returning only the ``(n_atoms, 3)`` array."""
    return generate_3d_coordinates(
        smiles,
        seed=seed,
        optimize=optimize,
        align=align,
        verify_stereochemistry=verify_stereochemistry,
        max_stereo_retries=max_stereo_retries,
    ).coordinates
