from typing import Dict, Any, Tuple

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


def get_model_and_search_space(model_name: str) -> Tuple[Any, Dict[str, list]]:
    """
    Factory that returns an sklearn estimator and its hyperparameter search space.
    """
    if model_name == "random_forest":
        model = RandomForestClassifier(random_state=42, n_jobs=-1)
        param_distributions = {
            "model__n_estimators": [100, 200, 300, 500],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        }
    elif model_name == "gradient_boosting":
        model = GradientBoostingClassifier(random_state=42)
        param_distributions = {
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [3, 5, 7],
        }
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    return model, param_distributions
