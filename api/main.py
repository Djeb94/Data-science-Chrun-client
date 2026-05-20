"""
Lancer : python -m uvicorn api.main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Literal
import numpy as np
import pandas as pd
import joblib
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

MODELS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models')

app = FastAPI(
    title="Churn Prediction API",
    description="API de prédiction du churn — EFREI M1 Data Engineering & IA",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model         = None
scaler        = None
ohe           = None
feature_names = []
num_cols      = []
cat_cols      = []
model_info    = {}


@app.on_event("startup")
async def load_model():
    global model, scaler, ohe, feature_names, num_cols, cat_cols, model_info

    try:
        scaler        = joblib.load(os.path.join(MODELS_PATH, 'scaler.pkl'))
        ohe           = joblib.load(os.path.join(MODELS_PATH, 'ohe.pkl'))
        feature_names = joblib.load(os.path.join(MODELS_PATH, 'feature_names.pkl'))
        col_order     = joblib.load(os.path.join(MODELS_PATH, 'col_order.pkl'))
        num_cols      = col_order['num_cols']
        cat_cols      = col_order['cat_cols']
    except Exception as e:
        print(f"[API] Erreur chargement preprocessing : {e}")

    info_path = os.path.join(MODELS_PATH, 'best_model_name.json')
    if os.path.exists(info_path):
        with open(info_path) as f:
            model_info = json.load(f)
        best_name  = model_info.get('best_model', '').lower().replace(' ', '_')
        model_path = os.path.join(MODELS_PATH, f'{best_name}.pkl')
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print(f"[API] Modèle chargé : {model_info.get('best_model')}")


class ClientFeatures(BaseModel):
    age:              int   = Field(..., ge=18, le=100)
    gender:           Literal['Male', 'Female']
    tenure_months:    int   = Field(..., ge=0, le=120)
    contract_type:    Literal['Monthly', 'Quarterly', 'Yearly']
    monthly_fee:      float = Field(..., gt=0)
    total_revenue:    float = Field(..., ge=0)
    payment_failures: int   = Field(..., ge=0, le=20)
    monthly_logins:   int   = Field(..., ge=0)
    avg_session_time: float = Field(..., ge=0)
    support_tickets:  int   = Field(..., ge=0)
    nps_score:        float = Field(..., ge=-100, le=100)
    customer_segment:       Literal['Individual', 'SME', 'Enterprise'] = 'Individual'
    signup_channel:         Literal['Web', 'Mobile', 'Referral'] = 'Web'
    payment_method:         Literal['Card', 'PayPal', 'Bank Transfer'] = 'Card'
    weekly_active_days:     int   = Field(3, ge=0, le=7)
    features_used:          int   = Field(5, ge=0)
    usage_growth_rate:      float = 0.0
    last_login_days_ago:    int   = Field(7, ge=0)
    discount_applied:       Literal['Yes', 'No'] = 'No'
    price_increase_last_3m: Literal['Yes', 'No'] = 'No'
    avg_resolution_time:    float = 25.0
    complaint_type:         Literal['Technical', 'Billing', 'Service', 'Unknown'] = 'Unknown'
    csat_score:             float = Field(3.0, ge=1, le=5)
    escalations:            int   = 0
    email_open_rate:        float = 0.5
    marketing_click_rate:   float = 0.3
    survey_response:        Literal['Satisfied', 'Neutral', 'Unsatisfied'] = 'Neutral'
    referral_count:         int   = 1

    class Config:
        json_schema_extra = {
            "example": {
                "age": 35, "gender": "Female", "tenure_months": 6,
                "contract_type": "Monthly", "monthly_fee": 85.0,
                "total_revenue": 510.0, "payment_failures": 3,
                "monthly_logins": 5, "avg_session_time": 15.0,
                "support_tickets": 7, "nps_score": -20.0
            }
        }


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction:  int
    risk_level:        str
    revenue_at_risk:   float
    model_used:        str
    recommendations:   list[str]
    timestamp:         str


def build_input(data: dict) -> np.ndarray:
    """Reconstruit le vecteur de features dans le même ordre qu'au moment du fit."""
    df = pd.DataFrame([data])
    df['tickets_per_month'] = df['support_tickets'] / max(df['tenure_months'].values[0], 1)
    df['total_revenue_log'] = np.log1p(df['total_revenue'])

    cat_encoded    = ohe.transform(df[cat_cols])
    cat_feat_names = list(ohe.get_feature_names_out(cat_cols))
    cat_df         = pd.DataFrame(cat_encoded, columns=cat_feat_names)

    X_df = pd.concat([df[num_cols].reset_index(drop=True), cat_df], axis=1)
    X_df = X_df.reindex(columns=feature_names, fill_value=0)

    return scaler.transform(X_df.values)


@app.get("/")
async def root():
    return {"message": "Churn Prediction API — EFREI M1", "docs": "/docs"}


@app.get("/health")
async def health():
    return {
        "status":       "ok" if model is not None else "degraded",
        "model_loaded": model is not None,
        "model_name":   model_info.get("best_model"),
        "timestamp":    datetime.now().isoformat()
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(client: ClientFeatures):
    if model is None or scaler is None or ohe is None:
        raise HTTPException(status_code=503, detail="Service non disponible. Lancez src/train.py.")
    try:
        X = build_input(client.dict())
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Erreur preprocessing : {e}")

    proba = float(model.predict_proba(X)[0, 1])
    pred  = int(proba >= 0.5)
    risk  = "high" if proba >= 0.7 else "medium" if proba >= 0.4 else "low"

    recs = []
    if client.payment_failures >= 3:
        recs.append("Contacter le client : echecs de paiement répétés")
    if client.nps_score < 0:
        recs.append("Programme satisfaction : NPS negatif")
    if client.support_tickets >= 5:
        recs.append("Escalade support : trop de tickets")
    if client.contract_type == 'Monthly' and proba > 0.5:
        recs.append("Proposer un contrat annuel avec remise")
    if client.monthly_logins < 5:
        recs.append("Campagne reengage : faible utilisation")
    if not recs:
        recs.append("Client stable")

    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn_prediction=pred,
        risk_level=risk,
        revenue_at_risk=round(client.monthly_fee * 12 * proba, 2),
        model_used=model_info.get("best_model", "unknown"),
        recommendations=recs,
        timestamp=datetime.now().isoformat()
    )


@app.get("/model-info")
async def model_info_endpoint():
    if not model_info:
        raise HTTPException(status_code=404, detail="Aucun modèle disponible.")
    return {
        "best_model":    model_info.get("best_model"),
        "feature_count": len(feature_names),
        "model_loaded":  model is not None,
        "timestamp":     datetime.now().isoformat()
    }
