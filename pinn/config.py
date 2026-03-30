from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict


def _load_yaml_if_available(path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required for YAML config files. Install with: pip install pyyaml"
        ) from exc

    with path.open("r", encoding="utf-8") as fp:
        data = yaml.safe_load(fp)
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return data


def load_config(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        return _load_yaml_if_available(path)
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)
        if not isinstance(data, dict):
            raise ValueError(f"Config root must be a mapping: {path}")
        return data
    raise ValueError(f"Unsupported config format: {path}")


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


@dataclass
class PathsConfig:
    data_root: str = "data"
    output_root: str = "output/pinn"
    pred_dataset: str = "pinn_pred"


@dataclass
class DataConfig:
    datasets: list[str] = field(default_factory=lambda: ["wcsph", "wcsph1", "wcsph2"])
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    dt: float = 0.004
    rollout_steps: int = 4
    train_max_samples: int = -1
    val_max_samples: int = 256
    test_max_samples: int = 256


@dataclass
class ModelConfig:
    hidden_dim: int = 1024
    depth: int = 4
    dropout: float = 0.0
    neighbor_count: int = 64
    per_neighbor_fc_layers: int = 2
    post_conv_fc_layers: int = 2
    mlp_layers: int = 2
    conv_kernel_size: int = 5


@dataclass
class TrainConfig:
    seed: int = 42
    device: str = "auto"
    epochs: int = 30
    batch_size: int = 1
    lr: float = 0.001
    weight_decay: float = 1e-6
    grad_clip: float = 1.0
    amp: bool = True
    save_every: int = 1


@dataclass
class LossConfig:
    w_vel: float = 1.0
    w_viscosity: float = 1.0
    w_incompressibility: float = 1.0
    w_barrier: float = 1.0


@dataclass
class PhysicsConfig:
    """SPH physics parameters (separate from loss weights)."""
    h: float = 0.04              # smoothing radius in normalised [0,1] space
    viscosity_coeff: float = 0.01
    rest_density: float = 1000.0 # rho_0 (kg/m^3 or simulation units)
    particle_mass: float = 1.0


@dataclass
class Config:
    experiment: str = "baseline_medium_physics"
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)


    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Config":
        cfg = Config()
        if "experiment" in data:
            cfg.experiment = str(data["experiment"])

        def apply(section_name: str, section_obj: Any) -> None:
            override = data.get(section_name, {})
            if not isinstance(override, dict):
                raise ValueError(f"Section '{section_name}' must be a mapping")
            for key, value in override.items():
                if section_name == "loss":
                    if key == "w_density":
                        key = "w_incompressibility"
                    elif key == "w_boundary":
                        key = "w_barrier"
                    elif key in {"w_pos", "w_rollout", "pair_count", "boundary_margin"}:
                        # Ignore deprecated loss keys from old config versions.
                        continue
                if section_name == "physics":
                    # Accept rho_0 as an alias for rest_density.
                    if key == "rho_0":
                        key = "rest_density"
                    # dim is derived from the data; ignore if present in config.
                    elif key == "dim":
                        continue
                if not hasattr(section_obj, key):
                    raise ValueError(f"Unknown key '{section_name}.{key}'")
                setattr(section_obj, key, value)

        apply("paths", cfg.paths)
        apply("data", cfg.data)
        apply("model", cfg.model)
        apply("train", cfg.train)
        apply("loss", cfg.loss)
        apply("physics", cfg.physics)
        return cfg



def load_merged_config(base_path: Path, override_path: Path | None = None) -> Config:
    base = load_config(base_path)
    merged = base
    if override_path is not None:
        override = load_config(override_path)
        merged = deep_update(base, override)
    return Config.from_dict(merged)
