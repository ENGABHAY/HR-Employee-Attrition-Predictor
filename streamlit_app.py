"""
Streamlit frontend for HR Employee Attrition Prediction
Talks to the FastAPI backend (app.py) running on localhost:8000
"""

import requests
import streamlit as st
import plotly.graph_objects as go

API_URL = "http://localhost:8000/predict"

st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling — dark, professional, minimal
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"]  {
            font-family: 'IBM Plex Sans', sans-serif;
        }

        .stApp {
            background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
            color: #e5e7eb;
        }

        section[data-testid="stSidebar"] {
            background-color: #0b1220;
            border-right: 1px solid #1f2937;
        }

        h1, h2, h3 {
            color: #f9fafb;
            font-weight: 600;
        }

        .subtitle {
            color: #9ca3af;
            font-size: 0.95rem;
            margin-top: -0.6rem;
            margin-bottom: 1.5rem;
        }

        .metric-card {
            background-color: #111827;
            border: 1px solid #1f2937;
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            text-align: center;
        }

        .risk-badge {
            display: inline-block;
            padding: 0.35rem 1rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.9rem;
            letter-spacing: 0.02em;
        }

        .risk-low { background-color: rgba(16,185,129,0.15); color: #10b981; border: 1px solid #10b981; }
        .risk-medium { background-color: rgba(245,158,11,0.15); color: #f59e0b; border: 1px solid #f59e0b; }
        .risk-high { background-color: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid #ef4444; }

        div.stButton > button {
            background-color: #14b8a6;
            color: #06231f;
            font-weight: 600;
            border: none;
            border-radius: 8px;
            padding: 0.6rem 1.5rem;
            width: 100%;
            transition: 0.2s ease;
        }
        div.stButton > button:hover {
            background-color: #0d9488;
            color: white;
        }

        hr {
            border-color: #1f2937;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🧭 Employee Attrition Predictor")
st.markdown(
    '<p class="subtitle">ANN model (SMOTE-balanced) trained on the IBM HR Employee Attrition dataset</p>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar — categorical inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Profile & Role")

    business_travel = st.selectbox(
        "Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
    )
    department = st.selectbox(
        "Department", ["Research & Development", "Sales", "Human Resources"]
    )
    education_field = st.selectbox(
        "Education Field",
        ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"],
    )
    job_role = st.selectbox(
        "Job Role",
        [
            "Sales Executive", "Research Scientist", "Laboratory Technician",
            "Manufacturing Director", "Healthcare Representative", "Manager",
            "Sales Representative", "Research Director", "Human Resources",
        ],
    )
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    overtime = st.selectbox("OverTime", ["Yes", "No"])

# ---------------------------------------------------------------------------
# Main form — numeric inputs
# ---------------------------------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics & Pay")
    age = st.slider("Age", 18, 60, 32)
    daily_rate = st.number_input("Daily Rate", 100, 1500, 800)
    hourly_rate = st.number_input("Hourly Rate", 30, 100, 65)
    monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000, step=100)
    monthly_rate = st.number_input("Monthly Rate", 2000, 27000, 15000, step=100)
    percent_salary_hike = st.slider("Percent Salary Hike", 11, 25, 15)

with col2:
    st.subheader("Tenure & History")
    distance_from_home = st.slider("Distance From Home (km)", 1, 30, 5)
    employee_number = st.number_input("Employee Number", 1, 3000, 101)
    num_companies_worked = st.slider("Num Companies Worked", 0, 9, 2)
    total_working_years = st.slider("Total Working Years", 0, 40, 8)
    training_times_last_year = st.slider("Training Times Last Year", 0, 6, 2)
    years_at_company = st.slider("Years At Company", 0, 40, 5)
    years_in_current_role = st.slider("Years In Current Role", 0, 18, 3)
    years_since_last_promotion = st.slider("Years Since Last Promotion", 0, 15, 1)
    years_with_curr_manager = st.slider("Years With Current Manager", 0, 17, 3)

with col3:
    st.subheader("Satisfaction & Ratings")
    education = st.slider("Education (1=Below College, 5=Doctor)", 1, 5, 3)
    environment_satisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
    job_involvement = st.slider("Job Involvement", 1, 4, 3)
    job_level = st.slider("Job Level", 1, 5, 2)
    job_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
    performance_rating = st.slider("Performance Rating", 1, 4, 3)
    relationship_satisfaction = st.slider("Relationship Satisfaction", 1, 4, 3)
    stock_option_level = st.slider("Stock Option Level", 0, 3, 1)
    work_life_balance = st.slider("Work Life Balance", 1, 4, 3)

st.markdown("---")

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
predict_clicked = st.button("🔮 Predict Attrition Risk")

if predict_clicked:
    payload = {
        "BusinessTravel": business_travel,
        "Department": department,
        "EducationField": education_field,
        "JobRole": job_role,
        "MaritalStatus": marital_status,
        "Gender": gender,
        "OverTime": overtime,
        "Age": age,
        "DailyRate": daily_rate,
        "DistanceFromHome": distance_from_home,
        "EmployeeNumber": employee_number,
        "HourlyRate": hourly_rate,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": num_companies_worked,
        "PercentSalaryHike": percent_salary_hike,
        "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times_last_year,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_last_promotion,
        "YearsWithCurrManager": years_with_curr_manager,
        "Education": education,
        "EnvironmentSatisfaction": environment_satisfaction,
        "JobInvolvement": job_involvement,
        "JobLevel": job_level,
        "JobSatisfaction": job_satisfaction,
        "PerformanceRating": performance_rating,
        "RelationshipSatisfaction": relationship_satisfaction,
        "StockOptionLevel": stock_option_level,
        "WorkLifeBalance": work_life_balance,
    }

    try:
        with st.spinner("Scoring employee profile..."):
            response = requests.post(API_URL, json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()

        prob = result["attrition_probability"]
        label = result["attrition_prediction"]
        tier = result["risk_tier"]
        tier_class = {"Low": "risk-low", "Medium": "risk-medium", "High": "risk-high"}[tier]

        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%", "font": {"color": "#f9fafb", "size": 40}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#9ca3af"},
                        "bar": {"color": "#14b8a6"},
                        "bgcolor": "#111827",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 30], "color": "rgba(16,185,129,0.25)"},
                            {"range": [30, 60], "color": "rgba(245,158,11,0.25)"},
                            {"range": [60, 100], "color": "rgba(239,68,68,0.25)"},
                        ],
                    },
                    title={"text": "Attrition Probability", "font": {"color": "#e5e7eb", "size": 18}},
                )
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=320,
                margin=dict(t=60, b=10, l=30, r=30),
            )
            st.plotly_chart(fig, use_container_width=True)

        with res_col2:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="metric-card">
                    <p style="color:#9ca3af; margin-bottom:0.3rem;">Predicted Outcome</p>
                    <h2 style="margin:0;">{'⚠️ Likely to Leave' if label == 'Yes' else '✅ Likely to Stay'}</h2>
                    <br>
                    <p style="color:#9ca3af; margin-bottom:0.4rem;">Risk Tier</p>
                    <span class="risk-badge {tier_class}">{tier.upper()}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    except requests.exceptions.ConnectionError:
        st.error(
            "Could not reach the prediction API. Make sure app.py is running: "
            "`uvicorn app:app --reload`"
        )
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.markdown("---")
st.caption("Model: smote_model.keras · Preprocessor: preprocessor.joblib · Served via FastAPI + Streamlit")
