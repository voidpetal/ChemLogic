import os
import tempfile
import unittest
from pathlib import Path

from neuralogic.core import R, Settings, V

from chemlogic.datasets import SmilesDataset
from chemlogic.datasets.datasets import get_dataset
from chemlogic.datasets.utils.smiles_conversion import smiles_to_pyg
from chemlogic.knowledge_base.chemrules import get_chem_rules
from chemlogic.utils.Pipeline import Pipeline


class TestImplicitHydrogens(unittest.TestCase):
    def _ground(self, smiles, predicate, explicit, kwargs, output_directory, name):
        dataset = SmilesDataset(
            smiles_list=[smiles],
            labels=[1],
            param_size=1,
            dataset_name=name,
            output_directory=output_directory,
            explicit_hydrogens=explicit,
        )
        kb = get_chem_rules(
            "chem",
            dataset.node_embed,
            dataset.edge_embed,
            dataset.connection,
            1,
            dataset.halogens,
            single_bond=dataset.single_bond,
            double_bond=dataset.double_bond,
            triple_bond=dataset.triple_bond,
            aromatic_bonds=dataset.aromatic_bonds,
            carbon=dataset.carbon,
            hydrogen=dataset.hydrogen,
            oxygen=dataset.oxygen,
            nitrogen=dataset.nitrogen,
            sulfur=dataset.sulfur,
            phosphor=dataset.phosphor,
            key_atoms=dataset.key_atom_type,
            **kwargs,
        )
        dataset += kb
        dataset.flatten()
        grounding = dataset.build(Settings()).ground(dataset.data)[0]
        dataset.clear()
        return bool(grounding.get_atoms(R.get(f"chem_{predicate}")(V.X)))

    def test_functional_groups_in_both_h_modes(self):
        cases = [
            ("CO", "hydroxyl", {"oxy": True}, True),
            ("CCO", "alcoholic", {"oxy": True}, True),
            ("CC=O", "aldehyde", {"oxy": True}, True),
            ("CC(C)=O", "ketone", {"oxy": True}, True),
            ("CC(=O)O", "carboxylic_acid", {"oxy": True}, True),
            ("Oc1ccccc1", "phenol", {"oxy": True}, True),
            ("COC", "ether", {"oxy": True}, True),
            ("COc1ccccc1", "ether", {"oxy": True}, True),
            ("CC(OC)(OC)C", "acetal", {"oxy": True}, True),
            ("COC(=O)OC", "acetal", {"oxy": True}, False),
            ("C(=O)OC", "ester", {"oxy": True}, True),
            ("CC(=O)OC", "ester", {"oxy": True}, True),
            ("CN", "amine", {"nitro": True}, True),
            ("CCN", "amine", {"nitro": True}, True),
            ("CNC", "amine", {"nitro": True}, True),
            ("CN(C)C", "amine", {"nitro": True}, True),
            ("CC(N)=O", "amide", {"nitro": True}, True),
            ("CC(=O)NC", "amide", {"nitro": True}, True),
            ("CC(=O)N(C)C", "amide", {"nitro": True}, True),
            ("C(=O)N", "amide", {"nitro": True}, True),
            ("C(=O)N(C)C", "amide", {"nitro": True}, True),
            ("CN(C)C(=O)OC", "amide", {"nitro": True}, False),
            ("CNC(=O)OC", "amide", {"nitro": True}, False),
            ("CS", "thiol", {"sulfuric": True}, True),
            ("CS(=O)(=O)C", "sulfone", {"sulfuric": True}, True),
            ("CC=NC", "imine", {"nitro": True}, True),
            ("CC(C)(C)C", "saturated", {}, True),
        ]

        with tempfile.TemporaryDirectory(
            ignore_cleanup_errors=True
        ) as output_directory:
            for index, (smiles, predicate, kwargs, expected) in enumerate(cases):
                results = {}
                for explicit in (False, True):
                    with self.subTest(
                        smiles=smiles,
                        predicate=predicate,
                        explicit_hydrogens=explicit,
                    ):
                        result = self._ground(
                            smiles,
                            predicate,
                            explicit,
                            kwargs,
                            output_directory,
                            f"implicit_h_{index}_{explicit}",
                        )
                        results[explicit] = result
                        self.assertEqual(result, expected)
                # A/B: the explicit and implicit graphs must ground the rule
                # identically for every case.
                self.assertEqual(results[False], results[True])

    def test_has_h_feature_matches_rdkit(self):
        implicit = smiles_to_pyg(
            "CC(N)=O",
            explicit_hydrogens=False,
            atom_features=["has_h"],
        )
        explicit = smiles_to_pyg(
            "CC(N)=O",
            explicit_hydrogens=True,
            atom_features=["has_h"],
        )

        self.assertEqual(implicit.has_h.tolist(), [1, 0, 1, 0])
        self.assertEqual(explicit.has_h[:4].tolist(), [1, 0, 1, 0])
        self.assertTrue((explicit.has_h[4:] == 0).all())

    def test_ab_dataset_representation(self):
        cases = ["CCO", "CC=O", "CN(C)C", "CS", "Oc1ccccc1"]
        for smiles in cases:
            implicit = smiles_to_pyg(
                smiles,
                explicit_hydrogens=False,
                atom_features=["has_h"],
            )
            explicit = smiles_to_pyg(
                smiles,
                explicit_hydrogens=True,
                atom_features=["has_h"],
            )
            heavy_atoms = implicit.x.size(0)
            self.assertEqual(
                implicit.has_h.tolist(),
                explicit.has_h[:heavy_atoms].tolist(),
            )
            self.assertTrue((explicit.has_h[heavy_atoms:] == 0).all())

    def test_get_dataset_and_pipeline_explicit_hydrogens(self):
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                implicit = get_dataset(
                    "implicit_smiles",
                    4,
                    smiles_list=["CCO"],
                    labels=[0],
                    explicit_hydrogens=False,
                )
                explicit = get_dataset(
                    "explicit_smiles",
                    4,
                    smiles_list=["CCO"],
                    labels=[0],
                    explicit_hydrogens=True,
                )

                self.assertFalse(implicit.explicit_hydrogens)
                self.assertTrue(explicit.explicit_hydrogens)
                self.assertNotIn(
                    ",<1> h(", Path(implicit.data.examples_file).read_text()
                )
                self.assertIn(",<1> h(", Path(explicit.data.examples_file).read_text())

                default_dataset = get_dataset(
                    "default_smiles",
                    4,
                    smiles_list=["CCO"],
                    labels=[0],
                )
                self.assertFalse(default_dataset.explicit_hydrogens)

                pipeline = Pipeline(
                    "implicit_smiles",
                    "gnn",
                    param_size=4,
                    layers=1,
                    smiles_list=["CCO"],
                    labels=[0],
                    explicit_hydrogens=False,
                )
                self.assertFalse(pipeline.dataset.explicit_hydrogens)
                self.assertFalse(pipeline._architecture_params["explicit_hydrogens"])
            finally:
                os.chdir(old_cwd)

    def test_default_is_implicit_hydrogens(self):
        graph = smiles_to_pyg("CO")
        # Default is a heavy-atom graph: two atoms, no explicit H nodes.
        self.assertEqual(graph.x.size(0), 2)
        explicit = smiles_to_pyg("CO", explicit_hydrogens=True)
        # Explicit mode retains the old six-atom representation.
        self.assertEqual(explicit.x.size(0), 6)


if __name__ == "__main__":
    unittest.main()
