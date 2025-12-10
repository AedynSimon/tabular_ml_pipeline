from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import TrainingConfig


def load_dataset(cfg: TrainingConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load dataset from disk and perform train/test split.
    """
    df = pd.read_csv(cfg.data_path)

    if cfg.target_col not in df.columns:
        raise ValueError(
            f"Target column '{cfg.target_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    X = df.drop(columns=[cfg.target_col])
    y = df[cfg.target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        random_state=42,
        stratify=y if len(y.unique()) > 1 else None,
    )

    return X_train, X_test, y_train, y_test
