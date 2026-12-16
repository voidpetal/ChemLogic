"""Tests for stereochemistry preservation in 3D conformer generation."""

import numpy as np
import pytest
from rdkit import Chem

from chemlogic.datasets.utils import coordinates as coordinates_module
from chemlogic.datasets.utils.coordinates import (
    _stereochemistry_matches,
    generate_3d_coordinates,
)
from chemlogic.datasets.utils.stereochemistry import assign_cip_labels, stereo_signature

ENANTIOMER_PAIRS = [
    ("C[C@H](O)CC", "C[C@@H](O)CC"),
    ("C[C@H](F)Cl", "C[C@@H](F)Cl"),
]


@pytest.mark.parametrize(("smiles_a", "smiles_b"), ENANTIOMER_PAIRS)
def test_enantiomer_coordinates_are_distinct_and_match_input(smiles_a, smiles_b):
    result_a = generate_3d_coordinates(smiles_a, seed=42)
    result_b = generate_3d_coordinates(smiles_b, seed=42)

    assert not np.allclose(result_a.coordinates, result_b.coordinates)
    assert _stereochemistry_matches(Chem.MolFromSmiles(smiles_a), result_a.mol)
    assert _stereochemistry_matches(Chem.MolFromSmiles(smiles_b), result_b.mol)


def test_stereo_mismatch_is_detected():
    wrong = generate_3d_coordinates(
        "C[C@@H](O)CC", seed=42, verify_stereochemistry=False
    )
    reference = Chem.MolFromSmiles("C[C@H](O)CC")

    assert not _stereochemistry_matches(reference, wrong.mol)


@pytest.mark.parametrize("smiles", ["F/C=C/F", "F/C=C\\F"])
def test_double_bond_stereo_is_preserved(smiles):
    result = generate_3d_coordinates(smiles, seed=42)

    assert _stereochemistry_matches(Chem.MolFromSmiles(smiles), result.mol)


def test_unspecified_center_is_not_enforced():
    smiles = "CC(O)CC"
    result = generate_3d_coordinates(smiles, seed=42)

    # The input does not specify which enantiomer this is, so verification
    # must pass even though the 3D conformer has one defined.
    assert _stereochemistry_matches(Chem.MolFromSmiles(smiles), result.mol)


def test_retry_uses_next_seed_when_first_attempt_mismatches(monkeypatch):
    wrong = generate_3d_coordinates(
        "C[C@@H](O)CC", seed=42, verify_stereochemistry=False
    )
    correct = generate_3d_coordinates("C[C@H](O)CC", seed=43)
    calls = []

    def fake_build(base_mol, *, seed, optimize, align, explicit_hydrogens=True):
        calls.append(seed)
        return wrong if len(calls) == 1 else correct

    monkeypatch.setattr(coordinates_module, "_build_conformer", fake_build)

    result = generate_3d_coordinates("C[C@H](O)CC", seed=42, max_stereo_retries=1)

    assert calls == [42, 43]
    assert _stereochemistry_matches(Chem.MolFromSmiles("C[C@H](O)CC"), result.mol)


def test_exhausted_retries_raise(monkeypatch):
    wrong = generate_3d_coordinates(
        "C[C@@H](O)CC", seed=42, verify_stereochemistry=False
    )
    calls = []

    def fake_build(base_mol, *, seed, optimize, align, explicit_hydrogens=True):
        calls.append(seed)
        return wrong

    monkeypatch.setattr(coordinates_module, "_build_conformer", fake_build)

    with pytest.raises(ValueError, match="stereochemistry"):
        generate_3d_coordinates("C[C@H](O)CC", seed=42, max_stereo_retries=1)

    assert calls == [42, 43]


def test_verification_can_be_disabled(monkeypatch):
    wrong = generate_3d_coordinates(
        "C[C@@H](O)CC", seed=42, verify_stereochemistry=False
    )

    def fake_build(base_mol, *, seed, optimize, align, explicit_hydrogens=True):
        return wrong

    monkeypatch.setattr(coordinates_module, "_build_conformer", fake_build)

    result = generate_3d_coordinates(
        "C[C@H](O)CC", seed=42, verify_stereochemistry=False
    )

    assert result is wrong
    assert not _stereochemistry_matches(Chem.MolFromSmiles("C[C@H](O)CC"), wrong.mol)


@pytest.mark.parametrize(
    ("smiles", "expected_cip"),
    [
        ("C[C@H](O)CC", {1: "S"}),
        ("C[C@@H](O)CC", {1: "R"}),
        ("N[C@@H](C)C(=O)O", {1: "S"}),
        ("C[C@H](F)Cl", {1: "R"}),
    ],
)
def test_3d_cip_labels_match_input(smiles, expected_cip):
    result = generate_3d_coordinates(smiles, seed=42)

    assert assign_cip_labels(result.mol) == expected_cip
    assert _stereochemistry_matches(Chem.MolFromSmiles(smiles), result.mol)


def test_3d_ring_bridge_specified_center_with_unspecified_bridgeheads():
    smiles = "O=C(O)[C@H]1CC2CC1C2"
    result = generate_3d_coordinates(smiles, seed=42)
    reference = Chem.MolFromSmiles(smiles)

    # The input specifies only the carbinol center; the bridgeheads are
    # unspecified.  The 3D conformer may assign them, and that must not be
    # treated as a mismatch.
    assert assign_cip_labels(reference) == {3: "S"}
    assert _stereochemistry_matches(reference, result.mol)
    assert assign_cip_labels(result.mol)[3] == "S"
    assert len([e for e in stereo_signature(result.mol) if e[0] == "atom"]) >= 2


@pytest.mark.parametrize(
    "smiles",
    [
        "C[C@H](O)[C@H](O)C",
        "C[C@@H](O)[C@@H](O)C",
    ],
)
def test_3d_meso_2_3_butanediol(smiles):
    result = generate_3d_coordinates(smiles, seed=42)

    assert _stereochemistry_matches(Chem.MolFromSmiles(smiles), result.mol)
    assert sorted(assign_cip_labels(result.mol).values()) == ["R", "S"]
