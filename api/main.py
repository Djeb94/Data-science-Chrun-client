"""
Lancer :
python -m uvicorn api.main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal
import numpy as np
import pandas as pd
import joblib
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

MODELS_PATH = os.path.join(os.path.dirname(__file__), "..", "models")

from api.crm_strategy import get_crm_strategy


app = FastAPI(
    title="Churn Prediction API",
    description="API de prédiction du churn — EFREI M1 Data Engineering & IA",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
scaler = None
ohe = None
feature_names = []
num_cols = []
cat_cols = []
model_info = {}


@app.on_event("startup")
async def load_model():
    global model, scaler, ohe, feature_names, num_cols, cat_cols, model_info

    print("1 - Début startup")

    try:
        print("2 - Chargement scaler")
        scaler = joblib.load(os.path.join(MODELS_PATH, "scaler.pkl"))

        print("3 - Chargement ohe")
        ohe = joblib.load(os.path.join(MODELS_PATH, "ohe.pkl"))

        print("4 - Chargement feature_names")
        feature_names = joblib.load(os.path.join(MODELS_PATH, "feature_names.pkl"))

        print("5 - Chargement col_order")
        col_order = joblib.load(os.path.join(MODELS_PATH, "col_order.pkl"))

        num_cols = col_order["num_cols"]
        cat_cols = col_order["cat_cols"]

        print("6 - Préprocessing OK")

    except Exception as e:
        print(e)

    print("7 - Lecture JSON")

    info_path = os.path.join(MODELS_PATH, "best_model_name.json")

    with open(info_path) as f:
        model_info = json.load(f)

    print(model_info)

    best_name = model_info["best_model"].lower().replace(" ", "_")

    print(best_name)

    model_path = os.path.join(MODELS_PATH, f"{best_name}.pkl")

    print(model_path)

    print("8 - Chargement modèle")

    model = joblib.load(model_path)

    print("9 - FIN")


class ClientFeatures(BaseModel):

    age: int = Field(..., ge=18, le=100)
    gender: Literal["Male", "Female"]

    tenure_months: int = Field(..., ge=0, le=120)

    contract_type: Literal["Monthly", "Quarterly", "Yearly"]

    monthly_fee: float = Field(..., gt=0)

    total_revenue: float = Field(..., ge=0)

    payment_failures: int = Field(..., ge=0, le=20)

    monthly_logins: int = Field(..., ge=0)

    avg_session_time: float = Field(..., ge=0)

    support_tickets: int = Field(..., ge=0)

    nps_score: float = Field(..., ge=-100, le=100)

    customer_segment: Literal["Individual", "SME", "Enterprise"] = "Individual"

    signup_channel: Literal["Web", "Mobile", "Referral"] = "Web"

    payment_method: Literal["Card", "PayPal", "Bank Transfer"] = "Card"

    weekly_active_days: int = Field(3, ge=0, le=7)

    features_used: int = Field(5, ge=0)

    usage_growth_rate: float = 0.0

    last_login_days_ago: int = Field(7, ge=0)

    discount_applied: Literal["Yes", "No"] = "No"

    price_increase_last_3m: Literal["Yes", "No"] = "No"

    avg_resolution_time: float = 25.0

    complaint_type: Literal["Technical", "Billing", "Service", "Unknown"] = "Unknown"

    csat_score: float = Field(3.0, ge=1, le=5)

    escalations: int = 0

    email_open_rate: float = 0.5

    marketing_click_rate: float = 0.3

    survey_response: Literal["Satisfied", "Neutral", "Unsatisfied"] = "Neutral"

    referral_count: int = 1

    class Config:
        json_schema_extra = {
            "example": {
                "age": 35,
                "gender": "Female",
                "tenure_months": 6,
                "contract_type": "Monthly",
                "monthly_fee": 85,
                "total_revenue": 510,
                "payment_failures": 3,
                "monthly_logins": 5,
                "avg_session_time": 15,
                "support_tickets": 7,
                "nps_score": -20,
            }
        }


class PredictionResponse(BaseModel):

    churn_probability: float
    churn_prediction: int
    risk_level: str
    revenue_at_risk: float
    model_used: str

    priority: str
    channel: str
    delay: str

    recommendations: list[str]

    timestamp: str


def build_input(data: dict):

    df = pd.DataFrame([data])

    df["tickets_per_month"] = (
        df["support_tickets"] / max(df["tenure_months"].values[0], 1)
    )

    df["total_revenue_log"] = np.log1p(df["total_revenue"])

    cat_encoded = ohe.transform(df[cat_cols])

    cat_feat_names = list(ohe.get_feature_names_out(cat_cols))

    cat_df = pd.DataFrame(cat_encoded, columns=cat_feat_names)

    X_df = pd.concat([df[num_cols].reset_index(drop=True), cat_df], axis=1)

    X_df = X_df.reindex(columns=feature_names, fill_value=0)

    return scaler.transform(X_df.values)


@app.get("/")
async def root():

    return {
        "message": "Churn Prediction API",
        "docs": "/docs",
    }


@app.get("/health")
async def health():

    return {
        "status": "ok" if model is not None else "degraded",
        "model_loaded": model is not None,
        "model_name": model_info.get("best_model"),
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(client: ClientFeatures):

    if model is None or scaler is None or ohe is None:

        raise HTTPException(
            status_code=503,
            detail="Service indisponible. Lancez src/train.py."
        )

    try:

        X = build_input(client.model_dump())

    except Exception as e:

        raise HTTPException(
            status_code=422,
            detail=f"Erreur preprocessing : {e}"
        )

    proba = float(model.predict_proba(X)[0, 1])

    pred = int(proba >= 0.35)

    crm = get_crm_strategy(client, proba)

    return PredictionResponse(

        churn_probability=round(proba, 4),

        churn_prediction=pred,

        risk_level=crm["risk_level"],

        revenue_at_risk=round(client.monthly_fee * 12 * proba, 2),

        model_used=model_info.get("best_model", "Unknown"),

        priority=crm["priority"],

        channel=crm["channel"],

        delay=crm["delay"],

        recommendations=crm["recommendations"],

        timestamp=datetime.now().isoformat(),
    )


@app.get("/model-info")
async def model_info_endpoint():

    if not model_info:

        raise HTTPException(
            status_code=404,
            detail="Aucun modèle disponible."
        )

    return {

        "best_model": model_info.get("best_model"),

        "feature_count": len(feature_names),

        "model_loaded": model is not None,

        "timestamp": datetime.now().isoformat(),

    }