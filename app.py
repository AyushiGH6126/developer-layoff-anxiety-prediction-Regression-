import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Developer Layoff Anxiety Prediction", page_icon="📊", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


@st.cache_data
def load_meta():
    with open("meta.json") as f:
        return json.load(f)


@st.cache_data
def load_results():
    return pd.read_csv("results.csv")


model = load_model()
meta = load_meta()
results = load_results()
defaults, ranges = meta["defaults"], meta["ranges"]

# Sliders shown to the user. Every other feature stays at its typical value.
KEY = {
    "job_security_confidence": "Job security confidence",
    "ai_replacement_fear_score": "AI replacement fear",
    "anxiety_score": "General anxiety",
    "stress_level": "Stress level",
    "burnout_score": "Burnout score",
    "work_life_balance_rating": "Work-life balance",
    "weekly_work_hours": "Weekly work hours",
    "experience_years": "Years of experience",
}

st.title("Developer Layoff Anxiety Prediction - (Regression)")
st.caption("Predicts a developer's layoff anxiety score (1 to 10) from 47 survey features. Model: Linear Regression.")

m1, m2, m3 = st.columns(3)
m1.metric("Cross-validated R²", "0.686")
m2.metric("Average miss", "0.68 pts")
m3.metric("Predictions within 1 point", "75.6%")

tab1, tab2, tab3 = st.tabs(["Predict", "Actual vs predicted", "Model comparison"])

with tab1:
    st.write("Move the sliders to describe a developer. All other features stay at their typical value (median or most common).")
    left, right = st.columns([2, 1])
    row = dict(defaults)
    with left:
        for col, label in KEY.items():
            lo, hi = ranges[col]
            row[col] = st.slider(label, float(lo), float(hi), float(defaults[col]), step=0.1)
    pred = float(model.predict(pd.DataFrame([row]))[0])
    pred = min(max(pred, 1.0), 10.0)
    with right:
        st.metric("Predicted layoff anxiety", f"{pred:.2f} / 10")
        st.progress(pred / 10)
        st.caption(
            f"Typical error is about 0.68 points, so the likely range is "
            f"{max(pred - 0.68, 1):.1f} to {min(pred + 0.68, 10):.1f}."
        )

with tab2:
    results["error"] = results["predicted"] - results["actual"]
    a, b, c = st.columns(3)
    a.metric("Mean error", f"{results['error'].mean():.3f}")
    b.metric("Average miss", f"{results['error'].abs().mean():.2f}")
    c.metric("Within 1 point", f"{(results['error'].abs() <= 1).mean() * 100:.1f}%")
    st.scatter_chart(results, x="actual", y="predicted")
    st.caption("Each dot is one of the 1,000 test developers. The closer to a diagonal line, the better the prediction.")
    st.dataframe(results.head(15).round(2), use_container_width=True)

with tab3:
    comp = pd.DataFrame(
        {
            "Model": ["Mean baseline", "Random Forest", "Linear Regression"],
            "Test R²": [0.000, 0.665, 0.705],
            "Test RMSE": [1.569, 0.908, 0.852],
            "CV R² (5-fold)": [None, 0.648, 0.686],
        }
    )
    st.dataframe(comp, hide_index=True, use_container_width=True)
    st.bar_chart(comp.set_index("Model")[["Test R²", "CV R² (5-fold)"]])
    st.caption("Linear Regression won: the strong signals are mostly linear and many other features are near-noise.")
