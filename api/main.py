"""FastAPI prediction service with request logging and Prometheus metrics."""
import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger("heart-disease-api")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
bundle = None

app = FastAPI(
    title="Heart Disease Risk Classification API",
    description="Educational demonstration API. Not for clinical diagnosis or treatment.",
    version="1.0.0"
)
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

class PatientFeatures(BaseModel):
    age: float = Field(..., ge=1, le=120)
    sex: int = Field(..., ge=0, le=1)
    cp: int = Field(..., ge=1, le=4)
    trestbps: float = Field(..., gt=0, le=300)
    chol: float = Field(..., gt=0, le=1000)
    fbs: int = Field(..., ge=0, le=1)
    restecg: int = Field(..., ge=0, le=2)
    thalach: float = Field(..., gt=0, le=300)
    exang: int = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0, le=10)
    slope: int = Field(..., ge=1, le=3)
    ca: float = Field(..., ge=0, le=3)
    thal: int = Field(..., ge=3, le=7)

class PredictionResponse(BaseModel):
    prediction: Literal[0, 1]
    label: str
    confidence: float
    probability_disease: float
    disclaimer: str

@app.on_event("startup")
def load_model():
    global bundle
    if not MODEL_PATH.exists():
        logger.error("Model artifact not found at %s. Run python -m src.train first.", MODEL_PATH)
        return
    bundle = joblib.load(MODEL_PATH)
    logger.info("Loaded model artifact: %s", MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok" if bundle is not None else "model_not_loaded"}

@app.get("/")
def root():
    return {"service": "heart-disease-risk-api", "docs": "/docs", "health": "/health"}

@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientFeatures, request: Request):
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Train the model first.")
    row = pd.DataFrame([patient.model_dump()])
    model = bundle["model"]
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0][1])
    confidence = probability if prediction == 1 else 1.0 - probability
    logger.info(
        "prediction request_id=%s prediction=%s probability_disease=%.5f",
        request.headers.get("x-request-id", "not-provided"), prediction, probability
    )
    return PredictionResponse(
        prediction=prediction,
        label="disease_present" if prediction == 1 else "disease_not_detected",
        confidence=round(confidence, 5),
        probability_disease=round(probability, 5),
        disclaimer="Educational model only; not a medical diagnosis. Consult a qualified clinician."
    )
