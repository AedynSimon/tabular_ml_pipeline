from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class TrainingConfig:
    data_path: Path
    target_col: str
    model_name: str = "random_forest"   # or "gradient_boosting"
    test_size: float = 0.2
    n_iter: int = 20
    output_dir: Path = Path("artifacts")


def load_config(config_path: Optional[str]) -> TrainingConfig:
    """
    Load TrainingConfig from a YAML file, or raise if not provided.
    """
    if config_path is None:
        raise ValueError("config_path must be provided to load_config().")

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at: {path}")

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    # Minimal validation / defaults
    return TrainingConfig(
        data_path=Path(raw["data_path"]),
        target_col=raw["target_col"],
        model_name=raw.get("model_name", "random_forest"),
        test_size=float(raw.get("test_size", 0.2)),
        n_iter=int(raw.get("n_iter", 20)),
        output_dir=Path(raw.get("output_dir", "artifacts")),
    )
