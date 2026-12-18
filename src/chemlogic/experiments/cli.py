
"""Configuration-driven runner for single ChemLogic experiments."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from chemlogic.datasets.datasets import get_available_datasets
from chemlogic.utils.Pipeline import Pipeline

from ._arch import normalize_architecture


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(ConfigModel):
    csv: Path
    smiles_column: str = "SMILES"
    target_column: str = "Tm"


class MLflowConfig(ConfigModel):
    enabled: bool = True
    tracking_uri: str | None = None
    experiment: str = "ChemLogic"
    run_name: str | None = None
    log_config: bool = True


class ExperimentConfig(ConfigModel):
    # Experiment
    dataset: str = "custom"
    model: str = "gnn"
    task: Literal["classification", "regression"] | None = None

    # Architecture
    param_size: int = Field(default=4, ge=1)
    layers: int = Field(default=2, ge=1)
    architecture: str = "bare"

    # Graph parameters
    max_depth: int = Field(default=2, ge=1)
    max_subgraph_depth: int = Field(default=5, ge=0)
    max_cycle_size: int = Field(default=10, ge=3)

    # Training
    batches: int = Field(default=1, ge=1)
    epochs: int = Field(default=100, ge=1)
    lr: float = Field(default=1e-3, gt=0)
    split_ratio: float = Field(default=0.75, gt=0, lt=1)

    # Features
    chemical_rules: bool = False
    subgraphs: bool = False
    atom_features: str | list[str] | None = None
    bond_features: str | list[str] | None = None
    graph_features: dict[str, list[float]] | None = None

    # Input data
    smiles_list: list[str] | None = None
    labels: list[float] | None = None
    data: DataConfig | None = None

    # Tracking
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)

    @model_validator(mode="after")
    def validate_data_source(self) -> ExperimentConfig:
        if self.data is not None and (
            self.smiles_list is not None or self.labels is not None
        ):
            raise ValueError(
                "Provide either 'data' or 'smiles_list'/'labels', not both."
            )

        if (self.smiles_list is None) != (self.labels is None):
            raise ValueError(
                "'smiles_list' and 'labels' must be provided together."
            )

        if self.smiles_list is not None:
            if not self.smiles_list:
                raise ValueError("Training data cannot be empty.")

            if len(self.smiles_list) != len(self.labels):
                raise ValueError(
                    "'smiles_list' and 'labels' must have equal lengths."
                )

        return self


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

def _read_config_file(path: Path) -> dict[str, Any]:
    content = path.read_text(encoding="utf-8")

    match path.suffix.lower():
        case ".json":
            raw = json.loads(content)

        case ".yaml" | ".yml":
            try:
                import yaml
            except ImportError as exc:
                raise ConfigError(
                    "YAML support requires PyYAML. "
                    "Install it with: pip install pyyaml"
                ) from exc

            raw = yaml.safe_load(content)

        case _:
            raise ConfigError(
                f"Unsupported config extension {path.suffix!r}. "
                "Use .json, .yaml or .yml."
            )

    if not isinstance(raw, dict):
        raise ConfigError("Configuration must be a mapping.")

    return raw


def _apply_overrides(
    config: dict[str, Any],
    overrides: Sequence[str],
) -> dict[str, Any]:
    """Apply KEY=VALUE overrides to a raw configuration dictionary."""

    for override in overrides:
        key, separator, raw_value = override.partition("=")

        if not separator or not key.strip():
            raise ConfigError(f"Invalid override: {override!r}")

        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value

        parts = key.strip().split(".")
        target = config

        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ConfigError(f"Unknown configuration path: {key!r}")

            target = target[part]

        if parts[-1] not in target:
            raise ConfigError(f"Unknown configuration setting: {key!r}")

        target[parts[-1]] = value

    return config


def load_config(
    path: str | Path,
    overrides: Sequence[str] | None = None,
) -> ExperimentConfig:
    """Load, override and validate a JSON/YAML experiment configuration."""

    config_path = Path(path).expanduser()

    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        raw = _read_config_file(config_path)
        raw = _apply_overrides(raw, overrides or [])
        return ExperimentConfig.model_validate(raw)

    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration:\n{exc}") from exc


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_config(config: ExperimentConfig) -> None:
    """Validate experiment-specific constraints."""

    if not config.dataset.strip():
        raise ConfigError("Dataset must not be empty.")

    if not config.model.strip():
        raise ConfigError("Model must not be empty.")

    try:
        normalize_architecture(config.architecture)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    if config.data is None and config.smiles_list is None:
        available = set(get_available_datasets())

        if config.dataset not in available:
            raise ConfigError(
                f"Unknown dataset {config.dataset!r}. "
                f"Available datasets: {', '.join(sorted(available))}. "
                "Alternatively, provide custom data."
            )


# ---------------------------------------------------------------------------
# Data resolution
# ---------------------------------------------------------------------------

def resolve_data(
    config: ExperimentConfig,
) -> tuple[list[str] | None, list[float] | None]:
    """Resolve training data from inline configuration or CSV."""

    if config.data is None:
        return config.smiles_list, config.labels

    path = config.data.csv.expanduser()

    if not path.is_file():
        raise ConfigError(f"Data file not found: {path}")

    frame = pd.read_csv(path)

    required = {
        config.data.smiles_column,
        config.data.target_column,
    }

    missing = required - set(frame.columns)

    if missing:
        raise ConfigError(
            f"{path}: missing columns: {', '.join(sorted(missing))}"
        )

    smiles = frame[config.data.smiles_column]
    labels = frame[config.data.target_column]

    if smiles.isna().any() or labels.isna().any():
        raise ConfigError(f"{path}: dataset contains missing values.")

    if frame.empty:
        raise ConfigError(f"{path}: dataset is empty.")

    return smiles.astype(str).tolist(), labels.tolist()


# ---------------------------------------------------------------------------
# MLflow tracking
# ---------------------------------------------------------------------------

def log_mlflow(
    config: ExperimentConfig,
    metrics: Mapping[str, float],
) -> str | None:
    """Log experiment parameters, configuration and metrics to MLflow."""

    tracking = config.mlflow

    if not tracking.enabled:
        return None

    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError(
            "MLflow is enabled but not installed. "
            "Install ChemLogic[experiments] or disable tracking."
        ) from exc

    if tracking.tracking_uri:
        mlflow.set_tracking_uri(tracking.tracking_uri)

    mlflow.set_experiment(tracking.experiment)

    params = config.model_dump(
        mode="json",
        exclude={
            "data",
            "mlflow",
            "smiles_list",
            "labels",
        },
    )

    params = {
        key: (
            json.dumps(value, sort_keys=True)
            if isinstance(value, (dict, list))
            else "" if value is None
            else value
        )
        for key, value in params.items()
    }

    run_name = tracking.run_name or f"{config.dataset}-{config.model}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)

        if tracking.log_config:
            mlflow.log_dict(
                config.model_dump(mode="json"),
                "config.json",
            )

        mlflow.log_metrics(dict(metrics))

    return run.info.run_id


# ---------------------------------------------------------------------------
# Experiment execution
# ---------------------------------------------------------------------------

def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    """Run one experiment and return its metrics and MLflow run ID."""

    validate_config(config)

    smiles, labels = resolve_data(config)

    pipeline = Pipeline(
        config.dataset,
        config.model,
        config.param_size,
        config.layers,
        config.max_depth,
        max_subgraph_depth=config.max_subgraph_depth,
        max_cycle_size=config.max_cycle_size,
        architecture=normalize_architecture(config.architecture),
        subgraphs=config.subgraphs or None,
        chem_rules=config.chemical_rules or None,
        smiles_list=smiles,
        labels=labels,
        task=config.task,
        atom_features=config.atom_features,
        bond_features=config.bond_features,
        graph_features=config.graph_features,
    )

    train_loss, test_loss, metric, _ = pipeline.train_test_cycle(
        lr=config.lr,
        epochs=config.epochs,
        split_ratio=config.split_ratio,
        batches=config.batches,
    )

    metrics = {
        "train_loss": float(train_loss),
        "test_loss": float(test_loss),
        "metric": float(metric),
    }

    run_id = log_mlflow(config, metrics)

    return {
        "metrics": metrics,
        "run_id": run_id,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chemlogic.experiments",
        description="Run a ChemLogic experiment from a JSON/YAML config.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to experiment configuration.",
    )

    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override configuration values using dotted paths.",
    )

    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print configuration without training.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = load_config(args.config, args.set)

        if args.no_mlflow:
            config.mlflow.enabled = False

        validate_config(config)

    except (ConfigError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(
            json.dumps(
                config.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    result = run_experiment(config)

    print("Experiment finished")
    print(f"  dataset: {config.dataset}")
    print(f"  model: {config.model}")

    for name, value in result["metrics"].items():
        print(f"  {name}: {value:.6f}")

    if result["run_id"]:
        print(f"  MLflow run: {result['run_id']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
