"""
FastAPI backend for HR Employee Attrition Prediction
Model: smote_model.keras (final ANN trained on SMOTE-balanced data)
Preprocessor: preprocessor.joblib (ColumnTransformer fit on raw training data)
"""

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# --------------------------------------
# ---------------------------------------------------------------------------
def same(x):
    return x


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="HR Employee Attrition Prediction API",
    description="Predicts employee attrition risk using an ANN trained on the IBM HR dataset.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Load artifacts once at startup
# ---------------------------------------------------------------------------
PREPROCESSOR_PATH = "preprocessor.joblib"
MODEL_PATH = "smote_model.keras"

try:
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    preprocessor = None
    model = None
    print(f"[startup warning] Could not load artifacts: {e}")

# Column groups exactly as used to fit the ColumnTransformer in the notebook
ONE_HOT = ["BusinessTravel", "Department", "EducationField", "JobRole", "MaritalStatus"]
ORDINAL = ["Gender", "OverTime"]
STD = [
    "Age", "DailyRate", "DistanceFromHome", "EmployeeNumber", "HourlyRate",
    "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike",
    "TotalWorkingYears", "TrainingTimesLastYear", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]
PASSTHROUGH = [
    "Education", "EnvironmentSatisfaction", "JobInvolvement", "JobLevel",
    "JobSatisfaction", "PerformanceRating", "RelationshipSatisfaction",
    "StockOptionLevel", "WorkLifeBalance",
]
ALL_COLUMNS = ONE_HOT + ORDINAL + STD + PASSTHROUGH


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class EmployeeInput(BaseModel):
    # One-hot (nominal categorical)
    BusinessTravel: str = Field(..., example="Travel_Rarely")
    Department: str = Field(..., example="Research & Development")
    EducationField: str = Field(..., example="Life Sciences")
    JobRole: str = Field(..., example="Laboratory Technician")
    MaritalStatus: str = Field(..., example="Single")

    # Ordinal
    Gender: str = Field(..., example="Male")
    OverTime: str = Field(..., example="Yes")

    # Standard-scaled numeric
    Age: int = Field(..., example=32)
    DailyRate: int = Field(..., example=800)
    DistanceFromHome: int = Field(..., example=5)
    EmployeeNumber: int = Field(..., example=101)
    HourlyRate: int = Field(..., example=65)
    MonthlyIncome: int = Field(..., example=5000)
    MonthlyRate: int = Field(..., example=15000)
    NumCompaniesWorked: int = Field(..., example=2)
    PercentSalaryHike: int = Field(..., example=15)
    TotalWorkingYears: int = Field(..., example=8)
    TrainingTimesLastYear: int = Field(..., example=2)
    YearsAtCompany: int = Field(..., example=5)
    YearsInCurrentRole: int = Field(..., example=3)
    YearsSinceLastPromotion: int = Field(..., example=1)
    YearsWithCurrManager: int = Field(..., example=3)

    # Passthrough ordinal-numeric ratings
    Education: int = Field(..., ge=1, le=5, example=3)
    EnvironmentSatisfaction: int = Field(..., ge=1, le=4, example=3)
    JobInvolvement: int = Field(..., ge=1, le=4, example=3)
    JobLevel: int = Field(..., ge=1, le=5, example=2)
    JobSatisfaction: int = Field(..., ge=1, le=4, example=3)
    PerformanceRating: int = Field(..., ge=1, le=4, example=3)
    RelationshipSatisfaction: int = Field(..., ge=1, le=4, example=3)
    StockOptionLevel: int = Field(..., ge=0, le=3, example=1)
    WorkLifeBalance: int = Field(..., ge=1, le=4, example=3)


class PredictionOutput(BaseModel):
    attrition_probability: float
    attrition_prediction: str
    risk_tier: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def risk_tier_from_prob(p: float) -> str:
    if p < 0.30:
        return "Low"
    elif p < 0.60:
        return "Medium"
    return "High"


def run_prediction(payload: EmployeeInput) -> PredictionOutput:
    if preprocessor is None or model is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not loaded. Ensure preprocessor.joblib and "
                   "smote_model.keras are present next to app.py.",
        )

    row = {col: getattr(payload, col) for col in ALL_COLUMNS}
    df = pd.DataFrame([row])

    processed = preprocessor.transform(df)
    if hasattr(processed, "toarray"):
        processed = processed.toarray()

    prob = float(model.predict(processed, verbose=0)[0][0])
    label = "Yes" if prob > 0.5 else "No"

    return PredictionOutput(
        attrition_probability=round(prob, 4),
        attrition_prediction=label,
        risk_tier=risk_tier_from_prob(prob),
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "message": "HR Attrition Prediction API is running."}


@app.get("/health")
def health():
    return {
        "preprocessor_loaded": preprocessor is not None,
        "model_loaded": model is not None,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: EmployeeInput):
    return run_prediction(payload)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
