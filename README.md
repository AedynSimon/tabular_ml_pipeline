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

## Setup
1. Clone and enter the project
```bash
git clone <your-repo-url>.git
cd tabular_ml_pipeline
```

2. Create and activate virtualenv
```bash
python3 -m venv .venv
source .venv/bin/activate   # macOS / Linux

# On Windows (PowerShell)
# .venv\Scripts\Activate.ps1
```

3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

requirements.txt includes:
* pandas
* numpy
* scikit-learn
* joblib
* matplotlib
* pyyaml
* fastapi
* uvicorn
* pydantic

## Data
This project expects a Telco Customer Churn-style dataset with a target column called Churn, for example:
```csv
customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges,Churn
7590-VHVEG,Female,0,Yes,No,1,No,No phone service,DSL,No,Yes,No,No,No,No,Month-to-month,Yes,Electronic check,29.85,29.85,No
5575-GNVDE,Male,0,No,No,34,Yes,No,DSL,Yes,No,Yes,No,No,No,One year,No,Mailed check,56.95,1889.5,No
3668-QPYBK,Male,0,No,No,2,Yes,No,DSL,Yes,Yes,No,No,No,No,Month-to-month,Yes,Mailed check,53.85,108.15,Yes
...
```
Place your CSV as:
```text
data/telco_churn.csv
```
Note: The dataset itself is not committed to version control and is listed in .gitignore

## Configuration
Training is controlled by a YAML config file at the repo root:
```yaml
# config.yaml
data_path: data/telco_churn.csv
target_col: Churn
model_name: random_forest
test_size: 0.2
n_iter: 40
output_dir: artifacts
```
* data_path - path to your CSV data
* target_col - name of the target label column
* model_name - currently random_forest
* test_size - fraction of data used for test set
* n_iter - number of hyperparameter samples for RandomizedSearchCV
* output_dir - where artifacts (model + metrics) will be saved

## Training (CLI)
The project exposes CLI via the module tabular_ml_pipeline.cli
***Option 1: Train from YAML config***
```bash
python -m tabular_ml_pipeline.cli train-from-config --config config.yaml
```
This will:
1. Load the dataset from data_path
2. Split into train/test
3. Build a preprocessing pipeline:
   * Numeric: median imputation + StandardScaler
   * Categorical: most-frequence imputation + OneHotEncoder
4. Build a RandomForest model and hyperparameter space
5. Run RandomizedSearchCV with cross-validation
6. Evaluate on the test set
7. Save artifacts to output_dir(e.g. artifacts/)

***Option 2: Quick train with flags***
```bash
python -m tabular_ml_pipeline.cli quick-train \
  --data-path data/telco_churn.csv \
  --target-col Churn \
  --model-name random_forest \
  --test-size 0.2 \
  --n-iter 40 \
  --output-dir artifacts
```

## Generated Artifacts
After training, the following files are created in artifacts/:
* best_model.joblib
Serialized sklearn Pipeline (preprocessor + model), ready for inference.

* metrics.json
JSON dictionary including:
  * best_params - best hyperparameters found during search
  * best_cv_score - best cross-validated ROC-AUC on the training folds
  * classification_report - per-class precision/recall/F1/support + accuracy
  * test_roc_auc - ROC-AUC score on the held-out test set
  * test_avg_precision -  Average Precision (PR-AUC) on the test set
  * roc_curve_path - path to the ROC curve PNG

* feature_info.json
Lists which features were treated as numeric vs categorical.

* roc_curve.png
ROC curve plot for the test set.

Example performance (with Telco churn data):
* Test ROC-AUC: ~0.83
* Test accuracy: ~0.80

## FastAPI Inference Service
The trained model is served via a FastAPI app defined in tabular_ml_pipeline/api.py

***Start the API***
Make sure training has been run so that artifacts/best_model.joblib exists.
```bash
uvicorn tabular_ml_pipeline.api:app --reload --port 8000
```
* Swagger UI: http://127.0.0.1:8000/docs
* ReDoc: http://127.0.0.1:8000/redoc

## Endpoints
GET /health
Simple health check.
```bash
curl http://127.0.0.1:8000/health
```
Example response:
```json
{ "status": "ok" }
```
POST /predict
Accepts a JSON body with a records field containing a list of records (one dict per customer).
Each record should include the same feature columns as the training data (except the target Churn).

Example request:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "records": [
      {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 60.0,
        "TotalCharges": 720.0
      }
    ]
  }'
```
Example response (shape):
```json
{
  "probabilities": [0.42],
  "predictions": [0]
}
```
* probabilities – predicted probability of the positive class (e.g. churn = “Yes”)
* predictions – predicted class index (from the model’s internal encoding)

## Implementation Details
	* Language: Python 3.12
	* Core libraries:
  	* scikit-learn – modeling, pipelines, hyperparameter search
  	* pandas / numpy – data handling
  	* matplotlib – ROC curve plotting
  	* FastAPI + Uvicorn – serving the model
  	* PyYAML – configuration loading
	* Preprocessing:
  	* Numeric columns detected via dtype (int, float)
  	* Categorical columns detected via dtype (object, category, bool)
  	* All preprocessing and model steps combined into a single sklearn Pipeline, so the model can be saved and re-loaded with the exact same transforms.
	* Model Selection:
	  *  RandomizedSearchCV over a predefined hyperparameter grid for RandomForest:
    	* n_estimators
    	* max_depth
    	* min_samples_split
    	* min_samples_leaf
	* Uses ROC-AUC as the optimization metric during cross-validation.
