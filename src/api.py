
import os
import logging
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd
import psycopg

from psycopg.types.json import Jsonb
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.preprocess import clean_data, feature_engineering


# ==================================
# Application configuration
# ==================================

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
        logger.exception("Failed to load model")

        raise HTTPException(
            status_code=503,
            detail="Model is not available",
        ) from exc


# ==================================
# Prediction logging - Supabase
# ==================================

def save_prediction_log(
    input_features,
    prediction,
    probability,
    risk,
):

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        logger.error(
            "DATABASE_URL is not configured"
        )
        return False

    try:

        model_version = (
            MODEL_VERSION_PATH.read_text().strip()
            if MODEL_VERSION_PATH.is_file()
            else "unknown"
        )

        with psycopg.connect(
            database_url,
            connect_timeout=10,
            sslmode="require",
        ) as conn:

            conn.execute(
                """
                INSERT INTO public.prediction_logs (
                    input_features,
                    prediction,
                    probability_default,
                    risk,
                    model_version
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    Jsonb(input_features),
                    prediction,
                    probability,
                    risk,
                    model_version,
                ),
            )

        logger.info(
            "Prediction successfully saved to Supabase"
        )

        return True

    except Exception as exc:

        logger.exception(
            "Failed to save prediction log: %s",
            str(exc),
        )

        return False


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

@app.get("/db-check")
def db_check():

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        return {
            "database_connected": False,
            "message": "DATABASE_URL is missing"
        }

    try:
        with psycopg.connect(
            database_url,
            connect_timeout=10,
            sslmode="require",
        ) as conn:

        result = conn.execute("""
                    SELECT
                        current_database(),
                        current_schema(),
                        COUNT(*)
                    FROM public.prediction_logs
                """).fetchone()

            return {
                "database_connected": True,
                "database": result[0],
                "schema": result[1],
                "total_prediction_logs": result[2],
            }

        except Exception:
            logger.exception("Database diagnostic failed")

            return {
                "database_connected": False,
                "message": "Database diagnostic failed"
            }

# ==================================
# Prediction
# ==================================


import os
import logging
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.preprocess import clean_data, feature_engineering


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Credit Default Prediction API",
    description="API for predicting credit card default risk",
    version="1.0.0",
)

BASE_DIR = Path(__file__).resolve().parent.parent

FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = BASE_DIR / "model.pkl"
MODEL_VERSION_PATH = BASE_DIR / "model_version.txt"


# ==========================================
# MODEL LOADING
# ==========================================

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

        logger.exception("Model loading failed")

        raise HTTPException(
            status_code=503,
            detail="Model is not available",
        ) from exc


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_database_connection():

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not configured"
        )

    return psycopg.connect(
        database_url,
        connect_timeout=10,
        sslmode="require",
    )


# ==========================================
# SAVE PREDICTION TO SUPABASE
# ==========================================

def save_prediction_log(
    input_features,
    prediction,
    probability,
    risk,
):

    try:

        model_version = (
            MODEL_VERSION_PATH.read_text().strip()
            if MODEL_VERSION_PATH.is_file()
            else "unknown"
        )

        with get_database_connection() as conn:

            conn.execute(
                """
                INSERT INTO public.prediction_logs (
                    input_features,
                    prediction,
                    probability_default,
                    risk,
                    model_version
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    Jsonb(input_features),
                    prediction,
                    probability,
                    risk,
                    model_version,
                ),
            )

        logger.info(
            "Prediction successfully saved to Supabase"
        )

        return True

    except Exception:

        logger.exception(
            "Failed to save prediction log"
        )

        return False


# ==========================================
# FRONTEND
# ==========================================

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


# ==========================================
# REQUEST SCHEMA
# ==========================================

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


# ==========================================
# HEALTH CHECK
# ==========================================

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
            "model_version": model_version,
        }

    except HTTPException as exc:

        return {
            "status": "unhealthy",
            "model_loaded": False,
            "model_version": model_version,
            "detail": exc.detail,
        }


# ==========================================
# DATABASE DIAGNOSTIC
# ==========================================

@app.get("/db-check")
def db_check():

    try:

        with get_database_connection() as conn:

            result = conn.execute(
                """
                SELECT
                    current_database(),
                    current_schema(),
                    COUNT(*)
                FROM public.prediction_logs
                """
            ).fetchone()

        return {
            "database_connected": True,
            "database": result[0],
            "schema": result[1],
            "total_prediction_logs": result[2],
        }

    except Exception:

        logger.exception(
            "Database diagnostic failed"
        )

        raise HTTPException(
            status_code=503,
            detail="Database connection or query failed",
        )


# ==========================================
# PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(application: CreditApplication):

    # Load model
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

    # Determine risk classification
    if probability >= 0.60:

        risk = "High Risk"

    elif probability >= 0.30:

        risk = "Medium Risk"

    else:

        risk = "Low Risk"

    # Save prediction to Supabase
    saved = save_prediction_log(
        input_features=application.model_dump(),
        prediction=prediction,
        probability=probability,
        risk=risk,
    )

    # Log prediction result
    logger.info(
        "Prediction result: "
        "prediction=%s, probability=%.4f, "
        "risk=%s, log_saved=%s",
        prediction,
        probability,
        risk,
        saved,
    )

    # Return response
    return {
        "prediction": prediction,
        "probability_default": round(probability, 4),
        "risk": risk,
        "log_saved": saved,
    }
