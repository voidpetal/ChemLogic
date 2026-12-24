from neuralogic.core import Model, R, Transformation, V

from chemlogic.knowledge_base.functional_groups.GeneralFunctionalGroups import (
    GeneralFunctionalGroups,
)
from chemlogic.knowledge_base.functional_groups.Hydrocarbons import Hydrocarbons
from chemlogic.knowledge_base.functional_groups.NitrogenGroups import NitrogenGroups
from chemlogic.knowledge_base.functional_groups.OxygenGroups import OxygenGroups
from chemlogic.knowledge_base.functional_groups.PhosphorusGroups import (
    PhosphorusGroups,
)
from chemlogic.knowledge_base.functional_groups.RelaxedFunctionalGroups import (
    RelaxedFunctionalGroups,
)
from chemlogic.knowledge_base.functional_groups.RingGroups import RingGroups
from chemlogic.knowledge_base.functional_groups.SulfurGroups import SulfurGroups
from chemlogic.knowledge_base.subgraph_patterns.CyclePattern import CyclePattern


def _move_relaxed_rules_to_functional(template, layer_name, param_size):
    """Fold relaxed group aggregations into the combined functional groups."""
    combined = f"{layer_name}_functional_group"
    relaxed_idxs = [
        i
        for i, rule in enumerate(template)
        if "relaxed_functional_group" in str(rule.head) and ":-" in str(rule)
    ]
    if not relaxed_idxs:
        return

    new_rules = []
    for i, rule in enumerate(template):
        if i in relaxed_idxs:
            body = rule.body[0] if len(rule.body) == 1 else tuple(rule.body)
            new_rules.append(R.get(combined)(V.X)[param_size] <= body)

    for i in sorted(relaxed_idxs, reverse=True):
        del template[i]

    for rule in new_rules:
        template.add_rule(rule)


def get_chem_rules(
    layer_name: str,
    node_embed: str,
    edge_embed: str,
    connection: str,
    param_size: int,
    halogens: list,
    output_layer_name: str = "predict",
    output_layer_transformation=Transformation.IDENTITY,
    single_bond=None,
    double_bond=None,
    triple_bond=None,
    aromatic_bonds=None,
    carbon=None,
    hydrogen=None,
    has_h="has_h",
    oxygen=None,
    nitrogen=None,
    sulfur=None,
    phosphor=None,
    path=None,
    hydrocarbons=False,
    nitro=False,
    sulfuric=False,
    oxy=False,
    rings=False,
    relaxations=False,
    key_atoms: list = None,
    funnel=False,
    phosphorus_groups=False,
):
    """Build and combine the selected chemical-rule templates.

    Composes the requested functional-group templates and wires the output
    into the specified output layer. When `funnel=True` the param_size is forced to
    1, making each rule's weight a single interpretable scalar.
    Args:
        layer_name (str): Prefix used for all generated predicate names.
        node_embed (str): Node embedding predicate name.
        edge_embed (str): Edge embedding predicate name.
        connection (str): Bond connectivity predicate name.
        param_size (int): Embedding dimension.
        halogens (list[str]): Halogen atom predicate names.
        output_layer_name (str): Output predicate to wire rules into. Default "predict".
        output_layer_transformation: NeuraLogic output transformation. Default IDENTITY.
        single_bond: Single bond predicate name.
        double_bond: Double bond predicate name.
        triple_bond: Triple bond predicate name.
        aromatic_bonds (list[str]): Aromatic bond predicate names.
        carbon (str): Carbon atom predicate name.
        hydrogen (str): Hydrogen atom predicate name.
        has_h (str): Boolean has-H atom predicate name.
        oxygen (str): Oxygen atom predicate name.
        nitrogen (str): Nitrogen atom predicate name.
        sulfur (str): Sulfur atom predicate name.
        phosphor (str): Phosphorus atom predicate name.
        path: Path predicate name, if subgraph paths are used.
        hydrocarbons (bool): Enable hydrocarbon group rules.
        nitro (bool): Enable nitrogen-containing group rules.
        sulfuric (bool): Enable sulfur-containing group rules.
        oxy (bool): Enable oxygen-containing group rules.
        rings (bool): Enable aromatic and fused-ring group rules.
        phosphorus_groups (bool): Enable phosphorus-containing group rules.
        relaxations (bool): Enable relaxed/generalised pattern rules.
        key_atoms (list[str]): Key atom predicate names for general rules.
        funnel (bool): Force param_size=1 for scalar interpretable weights.

    Returns:
        neuralogic.core.Model: Model containing rules for the enabled
            functional group categories. The template defines predicates of
            the form `{layer_name}_<group>` (e.g. `chem_nitro`, `chem_hydroxyl`)
            aggregated into `{layer_name}_chem_rules(X)`, which is wired into
            `output_layer_name`.
    """

    template = Model()
    if funnel:
        param_size = 1

    for b in aromatic_bonds:
        template.add_rules(
            [(R.get(f"{layer_name}_aromatic_bond")(V.B)[param_size,] <= R.get(b)(V.B))]
        )

    for a in halogens:
        template.add_rules(
            [(R.get(f"{layer_name}_halogen")(V.X)[param_size,] <= R.get(a)(V.X))]
        )
    if relaxations:
        for b in [single_bond, double_bond, triple_bond]:
            template.add_rules(
                [
                    (
                        R.get(f"{layer_name}_aliphatic_bond")(V.B)[param_size,]
                        <= R.get(b)(V.B)
                    )
                ]
            )

        if key_atoms is None:
            key_atoms = []

        for a in key_atoms:
            template.add_rules(
                [(R.get(f"{layer_name}_key_atom")(V.A)[param_size,] <= R.get(a)(V.A))]
            )
            template.add_rules(
                [(R.get(f"{layer_name}_noncarbon")(V.A)[param_size,] <= R.get(a)(V.A))]
            )

        template.add_rules(
            [(R.get(f"{layer_name}_key_atom")(V.A)[param_size,] <= R.get(carbon)(V.A))]
        )

    if param_size == 1:
        template.add_rules(
            [
                (
                    R.get(output_layer_name)[param_size,]
                    <= R.get(f"{layer_name}_chem_rules")(V.X)
                )
                | [output_layer_transformation]
            ]
        )
        param_size = (param_size,)
    else:
        template.add_rules(
            [
                (
                    R.get(output_layer_name)[1, param_size]
                    <= R.get(f"{layer_name}_chem_rules")(V.X)
                )
                | [output_layer_transformation]
            ]
        )
        param_size = (param_size, param_size)

    template = (
        GeneralFunctionalGroups(
            layer_name=layer_name,
            node_embed=node_embed,
            edge_embed=edge_embed,
            connection=connection,
            param_size=param_size,
            single_bond=single_bond,
            double_bond=double_bond,
            triple_bond=triple_bond,
            aromatic_bond=f"{layer_name}_aromatic_bond",
            hydrogen=hydrogen,
            has_h=has_h,
            carbon=carbon,
            oxygen=oxygen,
        )
        + template
    )  # because neuralogic.template + chemlogic.template appends it whole to the list

    template.add_rules(
        [
            R.get(f"{layer_name}_functional_group")(V.X)[param_size]
            <= R.get(f"{layer_name}_general_groups")(V.X)
        ]
    )

    if path:
        template.add_rules(
            [
                R.get(f"{layer_name}_connected_groups")(V.X, V.Y)
                <= (
                    R.get(f"{layer_name}_functional_group")(V.X)[param_size],
                    R.get(f"{layer_name}_functional_group")(V.Y)[param_size],
                    R.get(path)(V.X, V.Y),
                )
            ]
        )
        if relaxations:
            template.add_rules(
                [
                    R.get(f"{layer_name}_connected_groups")(V.X, V.Y)
                    <= (
                        R.get(f"{layer_name}_relaxed_functional_group")(V.X)[
                            param_size
                        ],
                        R.get(f"{layer_name}_relaxed_functional_group")(V.Y)[
                            param_size
                        ],
                        R.get(path)(V.X, V.Y),
                    )
                ]
            )

    if hydrocarbons:
        template = (
            Hydrocarbons(layer_name=layer_name, param_size=param_size, carbon=carbon)
            + template
        )
        template.add_rules(
            [
                R.get(f"{layer_name}_functional_group")(V.X)[param_size]
                <= R.get(f"{layer_name}_hydrocarbon_groups")(V.X)
            ]
        )
    if oxy:
        template = (
            CyclePattern(
                layer_name=layer_name,
                node_embed=node_embed,
                edge_embed=edge_embed,
                connection=connection,
                param_size=param_size,
                min_cycle_size=3,
                max_cycle_size=10,
            )
            + template
        )
        template = (
            OxygenGroups(
                layer_name=layer_name,
                param_size=param_size,
                carbon=carbon,
                oxygen=oxygen,
                hydrogen=hydrogen,
                has_h=has_h,
            )
            + template
        )
        template.add_rules(
            [
                R.get(f"{layer_name}_functional_group")(V.X)[param_size]
                <= R.get(f"{layer_name}_oxy_groups")(V.X)
            ]
        )
    if nitro:
        template = (
            NitrogenGroups(
                layer_name=layer_name,
                param_size=param_size,
                carbon=carbon,
                oxygen=oxygen,
                nitrogen=nitrogen,
                has_h=has_h,
            )
            + template
        )
        template.add_rules(
            [
                R.get(f"{layer_name}_functional_group")(V.X)[param_size]
                <= R.get(f"{layer_name}_nitrogen_groups")(V.X)
            ]
        )
    if sulfuric:
        template = (
            SulfurGroups(
                layer_name=layer_name,
                param_size=param_size,
                carbon=carbon,
                oxygen=oxygen,
                hydrogen=hydrogen,
                nitrogen=nitrogen,
                sulfur=sulfur,
                has_h=has_h,
            )
            + template
        )
        template.add_rules(
            [
                R.get(f"{layer_name}_functional_group")(V.X)[param_size]
                <= R.get(f"{layer_name}_sulfuric_groups")(V.X)
            ]
        )
    if phosphorus_groups:
        phosphorus_template = PhosphorusGroups(
            layer_name=layer_name,
            param_size=param_size,
            carbon=carbon,
            oxygen=oxygen,
            nitrogen=nitrogen,
            phosphor=phosphor,
        )
        if phosphorus_template:
            template = phosphorus_template + template
            template.add_rules(
                [
                    R.get(f"{layer_name}_functional_group")(V.X)[param_size]
                    <= R.get(f"{layer_name}_phosphorus_groups")(V.X)
                ]
            )

    if rings:
        template = (
            RingGroups(
                layer_name=layer_name,
                node_embed=node_embed,
                edge_embed=edge_embed,
                param_size=param_size,
                carbon=carbon,
                aromatic_bonds=aromatic_bonds,
            )
            + template
        )
        template.add_rules(
            [
                R.get(f"{layer_name}_functional_group")(V.X)[param_size]
                <= R.get(f"{layer_name}_ring_groups")(V.X)
            ]
        )
    if relaxations:
        template = (
            RelaxedFunctionalGroups(
                layer_name=layer_name,
                param_size=param_size,
                connection=connection,
                carbon=carbon,
                include_benzene_ring=not rings,
            )
            + template
        )
        _move_relaxed_rules_to_functional(template, layer_name, param_size)

    template.add_rules(
        [
            (
                R.get(f"{layer_name}_chem_rules")(V.X)[param_size]
                <= (
                    R.get(f"{layer_name}_functional_group")(V.X)[param_size],
                    R.get(f"{layer_name}_relaxed_functional_group")(V.X)[param_size],
                )
            )
        ]
    )

    return template
