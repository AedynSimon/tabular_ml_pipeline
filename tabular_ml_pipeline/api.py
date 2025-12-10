from pathlib import Path
from typing import List, Dict, Any

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


# You can change this default path to whatever you like
DEFAULT_MODEL_PATH = Path("artifacts/best_model.joblib")


class PredictRequest(BaseModel):
    """
    Request body for inference.

    Example:
    {
      "records": [
        {"age": 30, "income": 50000, "country": "US"},
        {"age": 45, "income": 80000, "country": "UK"}
      ]
    }
    """
    records: List[Dict[str, Any]]


class PredictResponse(BaseModel):
    probabilities: List[float]
    predictions: List[int]


def create_app(model_path: Path = DEFAULT_MODEL_PATH) -> FastAPI:
    app = FastAPI(title="Tabular ML Pipeline API")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Train the model first."
        )

    model = joblib.load(model_path)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictResponse)
    async def predict(req: PredictRequest):
        df = pd.DataFrame(req.records)
        preds = model.predict(df)

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(df)[:, 1].tolist()
        else:
            probs = [0.0] * len(preds)

        return PredictResponse(
            probabilities=probs,
            predictions=[int(p) for p in preds],
        )

    return app


app = create_app()  # Uvicorn entrypoint
