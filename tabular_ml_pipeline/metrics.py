from pathlib import Path
from typing import Dict, Any

import json
import numpy as np
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    roc_curve,
    average_precision_score,
)
import matplotlib.pyplot as plt


def plot_roc_curve(y_true, y_scores, output_path: Path, pos_label=None) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=pos_label)
    plt.figure()
    plt.plot(fpr, tpr, label="ROC curve")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def evaluate_classifier(
    y_true,
    y_pred,
    y_scores,
    output_dir: Path,
    search_best_params: Dict[str, Any],
    search_best_score: float,
) -> Dict[str, Any]:
    """
    Compute evaluation metrics, save ROC curve, and return everything as a dict.
    """
    metrics = {
        "best_params": search_best_params,
        "best_cv_score": float(search_best_score),
    }

    # Classification report
    report = classification_report(y_true, y_pred, output_dict=True)
    metrics["classification_report"] = report

    # ROC / PR (for binary classification)
    try:
        labels = np.unique(y_true)
        if len(labels) == 2 and y_scores is not None:
            # Choose the "positive" class as the last label (e.g. 'Yes' in ['No', 'Yes'])
            pos_label = labels[-1]

            # roc_auc_score does NOT take pos_label; it just uses y_scores as "score for positive class"
            metrics["test_roc_auc"] = float(
                roc_auc_score(y_true, y_scores)
            )

            # average_precision_score *does* need pos_label when labels aren't 0/1
            metrics["test_avg_precision"] = float(
                average_precision_score(y_true, y_scores, pos_label=pos_label)
            )

            roc_path = output_dir / "roc_curve.png"
            plot_roc_curve(y_true, y_scores, roc_path, pos_label=pos_label)
            metrics["roc_curve_path"] = str(roc_path)
    except Exception as e:
        metrics["roc_error"] = str(e)

    # Persist metrics
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    return metrics
