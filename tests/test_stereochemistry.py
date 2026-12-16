"""Tests for stereochemical canonicalization (CIP labels and stereo keys)."""

import pytest
from rdkit import Chem

from chemlogic.datasets.utils.stereochemistry import (
    assign_cip_labels,
    canonical_stereo_smiles,
    stereo_key,
    stereo_matches,
    stereo_report,
    stereo_signature,
)


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("C[C@H](O)CC", {1: "S"}),
        ("C[C@@H](O)CC", {1: "R"}),
        ("N[C@@H](C)C(=O)O", {1: "S"}),
        ("F[C@](Cl)(Br)I", {1: "S"}),
        ("C[C@H](F)Cl", {1: "R"}),
    ],
)
def test_cip_labels_tetrahedral_centers(smiles, expected):
    assert assign_cip_labels(smiles) == expected


def test_cip_labels_ring_and_bridge_centers():
    # Norbornane-2-carboxylic acid: one specified center, two unspecified
    # bridgehead centers.  Only the specified center gets a CIP label.
    assert assign_cip_labels("O=C(O)[C@H]1CC2CC1C2") == {3: "S"}

    # 2-methylcyclopentanol analog: the methyl-bearing ring carbon is not
    # specified and must not appear in the CIP map.
    assert assign_cip_labels("C1[C@H](O)CCC1C") == {1: "R"}


def test_cip_labels_absent_for_unspecified_center():
    assert assign_cip_labels("CC(O)CC") == {}


def test_canonical_smiles_is_atom_order_invariant():
    # Different atom order / SMILES encoding, same R enantiomer.
    assert canonical_stereo_smiles("C[C@@H](O)CC") == "CC[C@@H](C)O"
    assert canonical_stereo_smiles("C[C@@H](O)CC") == canonical_stereo_smiles(
        "O[C@H](C)CC"
    )
    assert stereo_key("C[C@@H](O)CC") == stereo_key("O[C@H](C)CC")

    # The enantiomer must not collapse into the same key.
    assert stereo_key("C[C@H](O)CC") != stereo_key("C[C@@H](O)CC")


def test_meso_and_enantiomer_are_distinguished():
    # 2,3-butanediol: the two same-orientation inputs are the same meso
    # compound (R,S), while the opposite-orientation inputs are the S,S /
    # R,R enantiomer pair.
    meso_a = "C[C@H](O)[C@H](O)C"
    meso_b = "C[C@@H](O)[C@@H](O)C"
    enantiomer_a = "C[C@H](O)[C@@H](O)C"
    enantiomer_b = "C[C@@H](O)[C@H](O)C"

    assert stereo_key(meso_a) == stereo_key(meso_b)
    assert stereo_key(enantiomer_a) != stereo_key(enantiomer_b)
    assert stereo_key(meso_a) != stereo_key(enantiomer_a)

    # Canonical labels for the meso form are R,S (in canonical order).
    _, meso_signature = stereo_key(meso_a)
    labels = {
        entry[1]: entry[3]
        for entry in meso_signature
        if entry[0] == "atom" and entry[2] == "specified"
    }
    assert sorted(labels.values()) == ["R", "S"]


def test_double_bond_cis_trans_is_preserved():
    trans = stereo_signature("F/C=C/F")
    cis = stereo_signature("F/C=C\\F")

    assert len(trans) == 1
    assert len(cis) == 1
    trans_entry, cis_entry = trans[0], cis[0]
    assert trans_entry[1:3] == cis_entry[1:3]  # same double bond
    assert trans_entry[4] == "Bond_Trans"
    assert cis_entry[4] == "Bond_Cis"
    assert stereo_key("F/C=C/F") != stereo_key("F/C=C\\F")
    assert canonical_stereo_smiles("F/C=C/F") != canonical_stereo_smiles("F/C=C\\F")


def test_unspecified_center_is_not_required_for_match():
    # The input does not specify an enantiomer, so a candidate that assigns
    # one from 3D coordinates must still match.
    assert stereo_signature("CC(O)CC") == ()
    assert stereo_matches("CC(O)CC", "C[C@H](O)CC")
    assert not stereo_matches("C[C@H](O)CC", "CC(O)CC")

    unspecified = [
        entry
        for entry in stereo_signature("CC(O)CC", include_unspecified=True)
        if entry[0] == "atom" and entry[2] == "unspecified"
    ]
    assert len(unspecified) == 1


def test_stere_matches_is_atom_order_invariant():
    # Same stereoisomer written with different atom order / @ notation.
    assert stereo_matches("C[C@@H](O)CC", "O[C@H](C)CC")
    assert not stereo_matches("C[C@H](O)CC", "C[C@@H](O)CC")


def test_atropisomer_axes_are_distinct_from_canonical_smiles():
    # RDKit's canonical SMILES drops atropisomer stereo, so the stereo key
    # must carry the axis descriptor separately.  The two axes are built by
    # labeling the inter-ring bond explicitly (perception from plain SMILES
    # is not available in this RDKit version).
    def with_axis(cw: bool) -> Chem.Mol:
        mol = Chem.MolFromSmiles("Cc1c(C)cccc1-c1c(C)cccc1C")
        axis = next(
            bond
            for bond in mol.GetBonds()
            if bond.GetBondType() == Chem.BondType.SINGLE
            and bond.GetBeginAtom().IsInRing()
            and bond.GetEndAtom().IsInRing()
            and bond.GetBeginAtom().GetDegree() == 3
            and bond.GetEndAtom().GetDegree() == 3
        )
        axis.SetStereo(
            Chem.BondStereo.STEREOATROPCW if cw else Chem.BondStereo.STEREOATROPCCW
        )
        return mol

    cw = with_axis(True)
    ccw = with_axis(False)
    atrop_bond = next(
        bond
        for bond in cw.GetBonds()
        if bond.GetStereo()
        in (Chem.BondStereo.STEREOATROPCW, Chem.BondStereo.STEREOATROPCCW)
    )
    begin, end = sorted((atrop_bond.GetBeginAtomIdx(), atrop_bond.GetEndAtomIdx()))

    assert canonical_stereo_smiles(cw) == canonical_stereo_smiles(ccw)
    assert stereo_key(cw) != stereo_key(ccw)
    assert ("bond", begin, end, "specified", "ATROPCW", 0) in stereo_signature(cw)
    assert ("bond", begin, end, "specified", "ATROPCCW", 0) in stereo_signature(ccw)
    assert "atropisomer CW" in stereo_report(cw)
    assert "atropisomer CCW" in stereo_report(ccw)
