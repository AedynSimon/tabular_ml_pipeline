# Tabular ML Pipeline – Customer Churn Prediction

End-to-end **machine learning pipeline** for **customer churn prediction** on the Telco Customer Churn dataset.

This project is designed to look and feel like a real production-style ML system:

- Modular Python package (`tabular_ml_pipeline/`)
- Config-driven training with hyperparameter search
- Automated preprocessing for numeric & categorical features
- Evaluation with ROC-AUC, average precision, and classification report
- FastAPI service for online inference
- CLI for training (with YAML config or quick flags)

---

## Features

- **End-to-end pipeline**: from CSV to trained model and metrics
- **Automated preprocessing** using `ColumnTransformer`:
  - Numeric features: median imputation + standard scaling
  - Categorical features: most-frequent imputation + one-hot encoding
- **Modeling**:
  - RandomForest classifier
  - Hyperparameter search with `RandomizedSearchCV` (cross-validated)
- **Metrics & Artifacts**:
  - ROC-AUC, Average Precision, accuracy, F1, full classification report
  - ROC curve plot saved as PNG
  - JSON file with all metrics and best hyperparameters
  - Saved model as a single serialized pipeline (`joblib`)
- **API**:
  - FastAPI app exposing `/health` and `/predict` endpoints
  - JSON-based batch prediction
- **CLI**:
  - Train via YAML config or quick one-off command-line flags

---

## Project Structure

```text
tabular_ml_pipeline/
├─ tabular_ml_pipeline/
│  ├─ __init__.py           # Package metadata
│  ├─ config.py             # TrainingConfig dataclass + YAML loader
│  ├─ data.py               # Dataset loading and train/test split
│  ├─ preprocessing.py      # ColumnTransformer-based preprocessing
│  ├─ models.py             # Model factory + hyperparameter spaces
│  ├─ metrics.py            # Evaluation, JSON metrics, ROC curve
│  ├─ trainer.py            # Train & evaluate end-to-end pipeline
│  ├─ api.py                # FastAPI app for inference
│  ├─ cli.py                # Command-line interface (CLI)
├─ data/
│  └─ telco_churn.csv       # Telco customer churn dataset (not committed)
├─ artifacts/               # Trained model + metrics (generated at runtime)
├─ config.yaml              # Training configuration
├─ requirements.txt
├─ .gitignore
└─ .venv/                   # Virtual environment (not committed)
```
