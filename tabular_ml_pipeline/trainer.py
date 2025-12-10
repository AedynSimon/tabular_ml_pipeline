from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from .config import TrainingConfig
from .data import load_dataset
from .preprocessing import build_preprocessor
from .models import get_model_and_search_space
from .metrics import evaluate_classifier


def train_and_evaluate(cfg: TrainingConfig) -> Dict[str, Any]:
    """
    Train an end-to-end ML pipeline and persist artifacts to disk.
    Returns a summary dict with paths & key metrics.
    """
    # Load dataset
    X_train, X_test, y_train, y_test = load_dataset(cfg)

    # Build preprocessing on full feature set
    full_df = pd.concat([X_train, X_test], axis=0)
    preprocessor, num_features, cat_features = build_preprocessor(full_df)

    # Build model & search space
    model, param_distributions = get_model_and_search_space(cfg.model_name)

    # Pipeline
    clf = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    # Hyperparameter search
    search = RandomizedSearchCV(
        clf,
        param_distributions=param_distributions,
        n_iter=cfg.n_iter,
        scoring="roc_auc",
        n_jobs=-1,
        cv=3,
        verbose=2,
        random_state=42,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)

    # Scores
    if hasattr(best_model, "predict_proba"):
        y_scores = best_model.predict_proba(X_test)[:, 1]
    elif hasattr(best_model, "decision_function"):
        y_scores = best_model.decision_function(X_test)
    else:
        y_scores = None

    # Metrics & plots
    metrics = evaluate_classifier(
        y_true=y_test,
        y_pred=y_pred,
        y_scores=y_scores,
        output_dir=cfg.output_dir,
        search_best_params=search.best_params_,
        search_best_score=search.best_score_,
    )

    # Save model & feature info
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = cfg.output_dir / "best_model.joblib"
    joblib.dump(best_model, model_path)

    feature_info = {
        "numeric_features": num_features,
        "categorical_features": cat_features,
    }
    feature_info_path = cfg.output_dir / "feature_info.json"
    feature_info_path.write_text(
        pd.Series(feature_info).to_json(indent=4), encoding="utf-8"
    )

    summary = {
        "model_path": str(model_path),
        "feature_info_path": str(feature_info_path),
        "metrics_path": str(cfg.output_dir / "metrics.json"),
        "metrics": metrics,
    }

    return summary
