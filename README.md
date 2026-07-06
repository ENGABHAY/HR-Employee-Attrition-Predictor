# HR Employee Attrition Predictor

An ANN-based classifier that predicts whether an employee is likely to leave, trained on the IBM HR Employee Attrition dataset. The project covers the full pipeline — preprocessing, class-imbalance handling with SMOTE, model benchmarking, and deployment via a FastAPI backend with an interactive Streamlit dashboard.

## Overview

Employee attrition is a binary classification problem (`Yes` / `No`) with a naturally imbalanced target — most employees stay. Five ANN architectures were benchmarked with different regularization, dropout, and metric-tracking strategies (accuracy → PR-AUC → recall) to handle this imbalance. The final deployed model is trained on a SMOTE-balanced training set.

## Dataset

- **Source:** IBM HR Employee Attrition dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`)
- **Size:** 1,470 employees, 35 columns, no missing values
- **Target distribution:** 83.9% No / 16.1% Yes (imbalanced)

## Preprocessing

A `ColumnTransformer` handles four feature groups:

| Group | Technique | Columns |
|---|---|---|
| Nominal categorical | `OneHotEncoder` | BusinessTravel, Department, EducationField, JobRole, MaritalStatus |
| Binary categorical | `OrdinalEncoder` | Gender, OverTime |
| Continuous numeric | `StandardScaler` | Age, DailyRate, DistanceFromHome, EmployeeNumber, HourlyRate, MonthlyIncome, MonthlyRate, NumCompaniesWorked, PercentSalaryHike, TotalWorkingYears, TrainingTimesLastYear, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager |
| Ordinal-numeric ratings | Passthrough (`FunctionTransformer`) | Education, EnvironmentSatisfaction, JobInvolvement, JobLevel, JobSatisfaction, PerformanceRating, RelationshipSatisfaction, StockOptionLevel, WorkLifeBalance |

Constant/uninformative columns (`Over18`, `StandardHours`, `EmployeeCount`) are dropped.

The fitted transformer is saved as `preprocessor.joblib` and reused as-is at inference time — no re-encoding logic is duplicated in the app.

## Modeling

Class weights (`compute_class_weight`, balanced) were applied during training to counter the imbalance, alongside architecture and dropout variations across five models. The final model additionally uses **SMOTE** to oversample the minority class in the training set before fitting.

**Final model architecture (Dense + Normalization stack, recall-monitored early stopping):**

```
Dense(32, relu) → Normalization
Dense(64, relu, L1L2) → Normalization
Dense(128, relu) → Normalization
Dense(228, relu, L1L2) → Dropout(0.3)
Dense(1, sigmoid)
```

**Test set performance (threshold = 0.5, n = 147):**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| No (0) | 0.94 | 0.71 | 0.81 |
| Yes (1) | 0.33 | 0.75 | 0.46 |

Overall accuracy: 0.71 · Macro F1: 0.63

The model deliberately trades some precision on the minority class for higher recall — in an attrition-prediction context, catching more at-risk employees (even with some false positives) is generally more useful than missing them.

## Deployment

**Backend — FastAPI (`app.py`)**
- Loads `preprocessor.joblib` and `smote_model.keras` once at startup
- `POST /predict` — accepts raw employee attributes, applies the saved preprocessor, returns attrition probability, predicted label, and a risk tier (Low / Medium / High)
- `GET /health` — checks whether artifacts loaded successfully

**Frontend — Streamlit (`streamlit_app.py`)**
- Clean, dark-themed dashboard for entering employee details
- Plotly gauge visualization of attrition probability
- Color-coded risk tier badge (Low / Medium / High)

## Project Structure

```
├── app.py                  # FastAPI backend
├── streamlit_app.py        # Streamlit frontend
├── HR-Employee-Attrition.ipynb   # Full EDA, preprocessing, and model training notebook
├── preprocessor.joblib      # Fitted ColumnTransformer
├── smote_model.keras        # Final trained ANN
├── requirements.txt
└── README.md
```

## Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the backend
uvicorn app:app --reload

# 3. In a separate terminal, start the frontend
streamlit run streamlit_app.py
```

The Streamlit app expects the FastAPI backend to be running at `http://localhost:8000`.

## Tech Stack

- **ML/DL:** TensorFlow/Keras, scikit-learn, imbalanced-learn (SMOTE)
- **Backend:** FastAPI, Pydantic
- **Frontend:** Streamlit, Plotly
- **Data:** pandas, NumPy

## Notes

- `scikit-learn` version is pinned in `requirements.txt` to match the version the preprocessor was fitted with, since `ColumnTransformer`'s internal structure isn't guaranteed to be pickle-compatible across sklearn versions.
- The passthrough transformer uses a small custom function (`same`), which is redefined identically in `app.py` so the preprocessor can be unpickled correctly.

## Author

**Abhay Kadam**
[GitHub](https://github.com/ENGABHAY) · [LinkedIn](https://linkedin.com/in/kadamabhay)
