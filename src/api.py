import os
from pathlib import Path

import joblib

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import pandas as pd

from src.preprocess import clean_data, feature_engineering


app = FastAPI(
    title="Credit Default Prediction API",
    description="API for predicting credit card default risk",
    version="1.0.0"
)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
MODEL_VERSION_PATH = Path(BASE_DIR, "model_version.txt")


# Load trained model
model = joblib.load(MODEL_PATH)


# Serve frontend
app.mount(
    "/frontend",
    StaticFiles(directory=FRONTEND_DIR),
    name="frontend"
)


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


@app.get("/")
def home():
    return FileResponse(
        os.path.join(FRONTEND_DIR, "index.html")
    )


@app.get("/health")
def health():
    model_version = (
        MODEL_VERSION_PATH.read_text().strip()
        if MODEL_VERSION_PATH.exists()
        else "unknown"
    )

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_file": str(MODEL_PATH),
        "model_version": model_version,
    }


@app.post("/predict")
def predict(application: CreditApplication):

    # Convert request to DataFrame
    df = pd.DataFrame([application.model_dump()])

    # Apply the same preprocessing used during training
    df = clean_data(df)
    df = feature_engineering(df)

    # Prediction
    prediction = int(model.predict(df)[0])

    # Probability of default
    probability = float(
        model.predict_proba(df)[0][1]
    )

    risk = "High Risk" if prediction == 1 else "Low Risk"

    return {
        "prediction": prediction,
        "probability_default": round(probability, 4),
        "risk": risk
    }