"""Tests for 3D conformer generation and ChemLogic integration."""

import re

import numpy as np
import pytest
from rdkit import Chem

from chemlogic.datasets.SmilesDataset import SmilesDataset
from chemlogic.datasets.utils.coordinates import (
    _align_to_principal_axes,
    generate_3d_coordinates,
)
from chemlogic.utils.Pipeline import Pipeline


def _example_lines(path):
    return [line for line in path.read_text().splitlines() if line.strip()]


def _coordinate_facts(line, name):
    return re.findall(rf"<([^>]*)> {name}\((\d+)\)", line)


class TestCoordinateGeneration:
    def test_generates_valid_coordinates(self):
        result = generate_3d_coordinates("CCO", seed=42)
        coords = result.coordinates
        n_atoms = result.mol.GetNumAtoms()

        assert coords.shape == (n_atoms, 3)
        assert np.isfinite(coords).all()
        # Centered on the centroid when alignment is enabled.
        assert np.allclose(coords.mean(axis=0), 0.0, atol=1e-8)

        # All bonded distances are chemically plausible.
        conf = result.mol.GetConformer()
        for bond in result.mol.GetBonds():
            p1 = conf.GetAtomPosition(bond.GetBeginAtomIdx())
            p2 = conf.GetAtomPosition(bond.GetEndAtomIdx())
            distance = np.linalg.norm(p1 - p2)
            assert 0.5 < distance < 2.5, f"unphysical bond length: {distance}"

    @pytest.mark.parametrize("smiles", ["c1ccccc1", "CC(=O)O", "CCCCCC"])
    def test_generates_for_common_molecules(self, smiles):
        result = generate_3d_coordinates(smiles, seed=42)
        assert result.coordinates.shape[0] == result.mol.GetNumAtoms()
        assert result.mol.GetConformer().Is3D()

    def test_deterministic_for_same_seed(self):
        a = generate_3d_coordinates("CCCCCC", seed=7).coordinates
        b = generate_3d_coordinates("CCCCCC", seed=7).coordinates
        assert np.allclose(a, b)

    def test_different_seeds_differ_for_flexible_molecule(self):
        a = generate_3d_coordinates("CCCCCC", seed=1).coordinates
        b = generate_3d_coordinates("CCCCCC", seed=2).coordinates
        assert not np.allclose(a, b)

    def test_invalid_smiles_raises(self):
        with pytest.raises(ValueError, match="Invalid SMILES"):
            generate_3d_coordinates("not_a_smiles")

    def test_alignment_is_rotation_invariant(self):
        coords = generate_3d_coordinates("CCCCCC", seed=3).coordinates

        # Random proper rotation (det = +1).
        a = np.random.default_rng(0).normal(size=(3, 3))
        q, r = np.linalg.qr(a)
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        rotated = coords @ q.T

        realigned = _align_to_principal_axes(rotated)
        assert np.allclose(realigned, coords, atol=1e-6)


class TestDatasetIntegration:
    def test_3d_coordinates_in_examples(self, tmp_path):
        smiles = ["CCO", "CC(=O)O"]
        ds = SmilesDataset(
            smiles,
            labels=[0, 1],
            param_size=4,
            dataset_name="test_3d_facts",
            use_3d=True,
            output_directory=str(tmp_path),
            keep=True,
        )
        assert ds is not None
        lines = _example_lines(tmp_path / "test_3d_facts_examples.txt")
        # Default graph is heavy-atom only (implicit hydrogens), so the
        # coordinate predicates must match the heavy-atom count.
        expected_atoms = [
            Chem.MolFromSmiles(smiles[i]).GetNumAtoms() for i in range(len(smiles))
        ]

        for line, n_atoms in zip(lines, expected_atoms, strict=True):
            assert len(_coordinate_facts(line, "x_coord")) == n_atoms
            assert len(_coordinate_facts(line, "y_coord")) == n_atoms
            assert len(_coordinate_facts(line, "z_coord")) == n_atoms

    def test_no_coordinates_by_default(self, tmp_path):
        SmilesDataset(
            ["CCO", "CC(=O)O"],
            labels=[0, 1],
            param_size=4,
            dataset_name="test_no_3d",
            output_directory=str(tmp_path),
            keep=True,
        )
        content = (tmp_path / "test_no_3d_examples.txt").read_text()
        assert "x_coord(" not in content
        assert "y_coord(" not in content
        assert "z_coord(" not in content

    def test_scalar_conformer_seed_is_used_for_all_samples(self, tmp_path):
        smiles = ["CCOCC"] * 5
        SmilesDataset(
            smiles,
            labels=[0] * 5,
            param_size=4,
            dataset_name="test_3d_seed",
            use_3d=True,
            conformer_seed=42,
            output_directory=str(tmp_path),
            keep=True,
        )
        lines = _example_lines(tmp_path / "test_3d_seed_examples.txt")
        x0 = [float(_coordinate_facts(line, "x_coord")[0][0]) for line in lines]
        # One scalar seed must produce identical conformers for identical
        # molecules; there is no per-sample seed list.
        assert len(set(x0)) == 1


@pytest.mark.slow
class TestPipelineIntegration:
    """Full Pipeline tests require the Java/PyNeuraLogic backend."""

    def test_template_contains_coordinate_rules(self):
        pipeline = Pipeline(
            "test_3d_template",
            "gnn",
            4,
            1,
            smiles_list=["CCO", "CC(=O)O", "c1ccccc1"],
            labels=[0, 1, 0],
            use_3d=True,
            task="classification",
        )
        template = str(pipeline.template)
        assert "x_coord" in template
        assert "y_coord" in template
        assert "z_coord" in template

    def test_template_without_3d_has_no_coordinate_rules(self):
        pipeline = Pipeline(
            "test_no_3d_template",
            "gnn",
            4,
            1,
            smiles_list=["CCO", "CC(=O)O", "c1ccccc1"],
            labels=[0, 1, 0],
            use_3d=False,
            task="classification",
        )
        template = str(pipeline.template)
        assert "x_coord" not in template
        assert "y_coord" not in template
        assert "z_coord" not in template

    def test_use_3d_requires_smiles_dataset(self):
        with pytest.raises(ValueError, match="requires smiles_list"):
            Pipeline("mutagen", "gnn", 4, 1, use_3d=True)

    def test_predictions_depend_on_coordinates(self, tmp_path):
        """A trained 3D model must react to changed coordinates; a 2D model must not."""
        smiles = [
            "CCO",
            "CC(=O)O",
            "c1ccccc1",
            "CC(C)O",
            "CCCO",
            "c1ccc(O)cc1",
            "CC(=O)c1ccccc1",
            "CCN",
            "CCOCC",
            "CC(C)=O",
            "CCCCCC",
            "CCCCCCC",
        ]
        scores = []
        for smi in smiles:
            mol = Chem.AddHs(Chem.MolFromSmiles(smi))
            conf = generate_3d_coordinates(smi, seed=42).mol.GetConformer()
            coords = np.array(conf.GetPositions())
            zs = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])
            scores.append(float((zs * coords[:, 0]).sum()))
        scores = np.array(scores)
        labels = (scores > np.median(scores)).astype(int).tolist()

        model = Pipeline(
            "test_3d_wiring",
            "gnn",
            8,
            2,
            smiles_list=smiles,
            labels=labels,
            use_3d=True,
            conformer_seed=42,
            task="classification",
        )
        model.train_test_cycle(
            epochs=80, lr=0.01, early_stopping_rounds=200, split_ratio=0.75
        )

        original = np.array(model.inference(smiles))

        # Re-encode the same molecules with different conformers and run the
        # trained evaluator on that dataset.
        permuted = SmilesDataset(
            smiles,
            labels=labels,
            param_size=8,
            dataset_name="test_3d_permuted",
            use_3d=True,
            conformer_seed=43,
            output_directory=str(tmp_path / "permuted"),
            keep=True,
        )
        built = model.evaluator.build_dataset(permuted.data, batch_size=1)
        permuted_predictions = np.array(list(model.evaluator.test(built)))

        assert np.abs(original - permuted_predictions).max() > 1e-4

        # 2D model: changing the conformer seed must not change predictions.
        model_2d = Pipeline(
            "test_2d_wiring",
            "gnn",
            8,
            2,
            smiles_list=smiles,
            labels=labels,
            use_3d=False,
            task="classification",
        )
        model_2d.train_test_cycle(
            epochs=80, lr=0.01, early_stopping_rounds=200, split_ratio=0.75
        )
        preds_2d_a = np.array(model_2d.inference(smiles))
        model_2d.conformer_seed = 999
        preds_2d_b = np.array(model_2d.inference(smiles))
        assert np.allclose(preds_2d_a, preds_2d_b, atol=1e-6)

    def test_checkpoint_roundtrip_preserves_3d(self, tmp_path):
        smiles = ["CCO", "CC(=O)O", "c1ccccc1", "CC(C)O", "CCCO", "CCN"]
        labels = [0, 1, 0, 0, 0, 1]
        model = Pipeline(
            "test_3d_checkpoint",
            "gnn",
            8,
            2,
            smiles_list=smiles,
            labels=labels,
            use_3d=True,
            conformer_seed=42,
            task="classification",
        )
        model.train_test_cycle(
            epochs=40, lr=0.01, early_stopping_rounds=100, split_ratio=0.66
        )
        original = np.array(model.inference(smiles))

        filepath = tmp_path / "model"
        model.save_checkpoint(filepath)
        loaded = Pipeline.from_checkpoint(filepath, smiles_list=smiles, labels=labels)
        restored = np.array(loaded.inference(smiles))

        assert loaded.use_3d
        assert loaded.conformer_seed == 42
        assert len(restored) == len(original)
        assert np.allclose(original, restored, atol=1e-4)
