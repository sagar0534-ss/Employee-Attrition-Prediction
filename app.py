"""Streamlit dashboard for employee attrition prediction and risk scoring."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "attrition_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(page_title="Employee Attrition Risk", page_icon="📊", layout="wide")
st.title("📊 Employee Attrition Prediction & Risk Scoring")
st.caption("Machine Learning-based HR decision-support prototype")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()
if model is None:
    st.error("Trained model not found. First run: python generate_data.py, then python train_model.py")
    st.stop()

metadata = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
with st.sidebar:
    st.header("About this model")
    st.write(f"**Algorithm:** {metadata.get('model_name', 'Trained pipeline').replace('_', ' ').title()}")
    st.write("Risk score = predicted probability of attrition × 100.")
    st.warning("Prototype only. Scores are estimates, not facts or grounds for punitive employment decisions.")

def risk_band(score):
    if score <= 30:
        return "Low"
    if score <= 60:
        return "Medium"
    return "High"

tab1, tab2, tab3 = st.tabs(["Single employee", "Bulk CSV analysis", "Model information"])

with tab1:
    st.subheader("Enter employee information")
    expected = metadata.get("feature_columns", [])
    # The standard demo schema; dynamically intersect with trained features.
    defaults = {
        "Age": 32, "Department": "Research & Development", "JobRole": "Research Scientist",
        "MonthlyIncome": 6500, "JobLevel": 2, "YearsAtCompany": 4,
        "YearsInCurrentRole": 2, "YearsSinceLastPromotion": 1,
        "JobSatisfaction": 3, "EnvironmentSatisfaction": 3, "WorkLifeBalance": 3,
        "OverTime": "No", "BusinessTravel": "Travel_Rarely", "DistanceFromHome": 8,
        "TrainingTimesLastYear": 2, "StockOptionLevel": 1, "PerformanceRating": 3
    }
    values = {}
    cols = st.columns(3)
    for i, feature in enumerate(expected):
        default = defaults.get(feature, "")
        with cols[i % 3]:
            if feature in {"Department"}:
                values[feature] = st.selectbox(feature, ["Sales", "Research & Development", "Human Resources"], index=1)
            elif feature == "JobRole":
                roles = ["Sales Executive", "Research Scientist", "Laboratory Technician",
                         "Manufacturing Director", "Healthcare Representative", "Manager",
                         "Sales Representative", "Research Director", "Human Resources"]
                values[feature] = st.selectbox(feature, roles, index=1)
            elif feature == "OverTime":
                values[feature] = st.selectbox(feature, ["No", "Yes"])
            elif feature == "BusinessTravel":
                values[feature] = st.selectbox(feature, ["Non-Travel", "Travel_Rarely", "Travel_Frequently"], index=1)
            elif isinstance(default, int):
                values[feature] = st.number_input(feature, min_value=0, max_value=100000, value=default, step=1)
            else:
                values[feature] = st.text_input(feature, value=str(default))
    if st.button("Predict attrition risk", type="primary"):
        row = pd.DataFrame([values], columns=expected)
        probability = float(model.predict_proba(row)[0, 1])
        score = round(probability * 100, 1)
        band = risk_band(score)
        st.metric("Predicted attrition probability", f"{score}%")
        st.subheader(f"Risk category: {band}")
        st.progress(int(score))
        st.info("Interpretation: this score estimates model probability for this input; it does not explain why an employee may leave.")

with tab2:
    st.subheader("Upload employee data")
    st.write("Upload a CSV containing the same predictor columns used during training. Attrition target is optional.")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            if "Attrition" in data.columns:
                data = data.drop(columns=["Attrition"])
            missing = [c for c in expected if c not in data.columns]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            else:
                data = data[expected].copy()
                probabilities = model.predict_proba(data)[:, 1]
                output = data.copy()
                output["AttritionProbability"] = np.round(probabilities, 4)
                output["RiskScore"] = np.round(probabilities * 100, 1)
                output["RiskCategory"] = [risk_band(x) for x in output["RiskScore"]]
                st.dataframe(output, use_container_width=True)
                st.download_button(
                    "Download scored employees CSV",
                    output.to_csv(index=False).encode("utf-8"),
                    file_name="employee_attrition_risk_scores.csv",
                    mime="text/csv"
                )
                st.metric("Employees scored", len(output))
                st.metric("High-risk records", int((output["RiskCategory"] == "High").sum()))
        except Exception as exc:
            st.error(f"Could not process file: {exc}")

with tab3:
    st.subheader("Evaluation metrics")
    metrics = metadata.get("metrics", {})
    if metrics:
        st.dataframe(pd.DataFrame(metrics).T.style.format("{:.3f}"), use_container_width=True)
    else:
        st.info("Metrics metadata is unavailable.")
    st.markdown("""
    **Risk bands used in this prototype**
    - 0–30: Low
    - 31–60: Medium
    - 61–100: High

    **Important limitations**
    - Synthetic demo data is provided to make the project runnable.
    - A model trained on synthetic data is not suitable for operational HR decisions.
    - Real deployment requires lawful data access, data minimization, validation on representative data,
      calibration, subgroup/fairness audits, human review, and employee privacy safeguards.
    - Do not use protected characteristics or proxy variables to make adverse employment decisions.
    """)
