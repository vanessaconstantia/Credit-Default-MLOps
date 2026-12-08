
import os
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.preprocess import clean_data, feature_engineering


# ==================================
# Application configuration
# ==================================

app = FastAPI(
    title="Credit Default Prediction API",
    description="API for predicting credit card default risk",
    version="1.0.0",
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = BASE_DIR / "model.pkl"
MODEL_VERSION_PATH = BASE_DIR / "model_version.txt"


# ==================================
# Model loading
# ==================================

@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def get_model():
    try:
        return load_model()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model is not available: {str(exc)}",
        ) from exc


# ==================================
# Frontend
# ==================================

if not FRONTEND_DIR.is_dir():
    raise RuntimeError(
        f"Frontend directory not found: {FRONTEND_DIR}"
    )

app.mount(
    "/frontend",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="frontend",
)


@app.get("/")
def home():
    return FileResponse(
        FRONTEND_DIR / "index.html"
    )


# ==================================
# Request schema
# ==================================

class CreditApplication(BaseModel):
    LIMIT_BAL: float
    SEX: int
    EDUCATION: int
    MARRIAGE: int
    AGE: int

    PAY_1: int
    PAY_2: int
    PAY_3: int
    PAY_4: int
    PAY_5: int
    PAY_6: int

    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float

    PAY_AMT1: float
    PAY_AMT2: float
    PAY_AMT3: float
    PAY_AMT4: float
    PAY_AMT5: float
    PAY_AMT6: float


# ==================================
# Health check
# ==================================

@app.get("/health")
def health():

    model_version = (
        MODEL_VERSION_PATH.read_text().strip()
        if MODEL_VERSION_PATH.is_file()
        else "unknown"
    )

    try:
        model = get_model()

        return {
            "status": "healthy",
            "model_loaded": model is not None,
            "model_file": str(MODEL_PATH),
            "model_version": model_version,
        }

    except HTTPException as exc:
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "model_file": str(MODEL_PATH),
            "model_version": model_version,
            "detail": exc.detail,
        }


# ==================================
# Prediction
# ==================================

@app.post("/predict")
def predict(application: CreditApplication):

    model = get_model()

    # Convert request into DataFrame
    df = pd.DataFrame(
        [application.model_dump()]
    )

    # Apply training preprocessing
    df = clean_data(df)
    df = feature_engineering(df)

    # Predict default
    prediction = int(
        model.predict(df)[0]
    )

    # Calculate default probability
    probability = float(
        model.predict_proba(df)[0][1]
    )

    risk = (
        "High Risk"
        if prediction == 1
        else "Low Risk"
    )

    return {
        "prediction": prediction,
        "probability_default": round(probability, 4),
        "risk": risk,
    }
