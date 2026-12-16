from pandas import DataFrame

from chemlogic.datasets.CustomDataset import CustomDataset
from chemlogic.datasets.DHFR import DHFR
from chemlogic.datasets.ER import ER
from chemlogic.datasets.MUTAG import MUTAG
from chemlogic.datasets.PTC import PTC
from chemlogic.datasets.PTCFM import PTCFM
from chemlogic.datasets.PTCFR import PTCFR
from chemlogic.datasets.PTCMM import PTCMM
from chemlogic.datasets.SmilesDataset import SmilesDataset

# Dataset registry
DATASET_CLASSES = {
    "mutagen": MUTAG,
    "ptc": PTC,
    "ptc_fr": PTCFR,
    "ptc_mm": PTCMM,
    "ptc_fm": PTCFM,
    "dhfr": DHFR,
    "er": ER,
    "custom": CustomDataset,
    "smiles": SmilesDataset,
}

# Dataset sizes
DATASET_LENGTHS = {
    "anti_sarscov2_activity": 1484,
    "blood_brain_barrier": 2030,
    "carcinogenous": 280,
    "cox": 303,
    "cyp2c9_substrate": 669,
    "cyp2d6_substrate": 667,
    "cyp3a4_substrate": 670,
    "dhfr": 393,
    "er": 446,
    "human_intestinal_absorption": 578,
    "mutagen": 183,
    "oral_bioavailability": 640,
    "p_glycoprotein_inhibition": 1218,
    "pampa_permeability": 2034,
    "ptc": 344,
    "ptc_fm": 349,
    "ptc_fr": 351,
    "ptc_mm": 336,
    "skin_reaction": 404,
    "splice_ai": 7962,
}

# Custom dataset names
CUSTOM_DATASETS = {
    "anti_sarscov2_activity",
    "blood_brain_barrier",
    "carcinogenous",
    "cyp2c9_substrate",
    "cyp2d6_substrate",
    "cyp3a4_substrate",
    "human_intestinal_absorption",
    "oral_bioavailability",
    "p_glycoprotein_inhibition",
    "pampa_permeability",
    "skin_reaction",
}

# All available datasets
AVAILABLE_DATASETS = sorted(set(DATASET_CLASSES.keys()) - {"custom"} | CUSTOM_DATASETS)


def get_available_datasets():
    """Returns a list of all available dataset names."""
    return AVAILABLE_DATASETS


def get_dataset_len(name):
    """Returns the number of entries in a dataset, or 0 if unknown."""
    return DATASET_LENGTHS.get(name, 0)


def get_dataset(
    dataset_name,
    param_size,
    examples=None,
    queries=None,
    smiles_list: list[str] = None,
    labels: list[int] = None,
    atom_features: str | list[str] | None = None,
    bond_features: str | list[str] | None = None,
    graph_features: dict | None = None,
    num_outputs: int = 1,
    explicit_hydrogens: bool = False,
    use_3d: bool = False,
    conformer_seed: int = 42,
    optimize_3d: bool = True,
    bond_types: list[str] | None = None,
    single_bond: str | None = None,
    double_bond: str | None = None,
    triple_bond: str | None = None,
    aliphatic_bonds: list[str] | None = None,
    aromatic_bonds: list[str] | None = None,
    phosphor: str | None = None,
):
    """
    Instantiates a dataset class based on its name.

    Args:
        dataset_name (str): Name of the dataset.
        param_size (int): Parameter size.
        examples (str, optional): Path to examples file (for custom datasets).
        queries (str, optional): Path to queries file (for custom datasets).
        smiles_list (list[str], optional): A list of smiles strings to build the dataset with.
        labels (list[int], optional): A list of integer labels to build the dataset with.
        atom_features (str | list[str] | None): Atom features to extract as node-level predicates.
            - None: No additional features (default, backward compatible)
            - 'all': Extract all available RDKit atom features
            - list[str]: Extract only specified features (e.g., ['formal_charge', 'is_aromatic'])
        bond_features (str | list[str] | None): Bond features to extract as edge-level predicates.
            - None: No additional features (default, backward compatible)
            - 'all': Extract all 4 available RDKit bond features
            - list[str]: Extract only specified features (e.g., ['is_aromatic', 'is_conjugated'])
        bond_types (list[str] | None): Encoded bond predicates for custom example files.
        single_bond, double_bond, triple_bond (str | None): Custom bond-order predicates.
        aliphatic_bonds, aromatic_bonds (list[str] | None): Custom bond-role predicates.
        phosphor (str | None): Dataset-specific phosphorus atom predicate for custom files.
        use_3d (bool): Generate 3D conformers and add x/y/z atom predicates
        (SMILES input only).
        conformer_seed (int): Random seed for ETKDG conformer generation; the
            same seed is used for every molecule.
        optimize_3d (bool): Optimize 3D conformers with MMFF94/UFF.
    Returns:
        An instance of the dataset class.

    Raises:
        ValueError: If the dataset name is invalid.
    """
    # Dataset from SMILES list
    if smiles_list is not None:
        df = DataFrame(
            {"smiles": smiles_list, "target": labels, **(graph_features or {})}
        )
        return SmilesDataset(
            smiles_list=df,
            param_size=param_size,
            dataset_name=dataset_name,
            atom_features=atom_features,
            bond_features=bond_features,
            num_outputs=num_outputs,
            explicit_hydrogens=explicit_hydrogens,
            use_3d=use_3d,
            conformer_seed=conformer_seed,
            optimize_3d=optimize_3d,
        )

    # Custom dataset with custom examples/queries files, or from custom datasets
    if (examples and queries) or dataset_name in CUSTOM_DATASETS:
        return CustomDataset(
            examples,
            queries,
            param_size,
            dataset_name,
            bond_types=bond_types,
            single_bond=single_bond or "b_1",
            double_bond=double_bond or "b_2",
            triple_bond=triple_bond or "b_3",
            aliphatic_bonds=aliphatic_bonds,
            aromatic_bonds=aromatic_bonds,
            phosphor="p" if phosphor is None else phosphor,
        )

    dataset_class = DATASET_CLASSES.get(dataset_name)
    if dataset_class is None:
        raise ValueError(
            f"Invalid dataset name: {dataset_name}\nAvailable datasets: {', '.join(get_available_datasets())}"
        )

    return dataset_class(param_size)
