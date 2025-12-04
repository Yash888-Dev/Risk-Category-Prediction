# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import os

st.set_page_config(page_title="Risk Category Predictor", layout="wide")

# ------------ FIXED MODEL PATH (no MODEL_PATH list) ------------
MODEL_FILE = "AI Impact on Jobs 2030.pkl"   # <-- your model filename here

def load_model():
    if not os.path.exists(MODEL_FILE):
        return None
    try:
        # Try loading via joblib first
        try:
            return joblib.load(MODEL_FILE)
        except:
            with open(MODEL_FILE, "rb") as f:
                return pickle.load(f)
    except Exception:
        return None

model = load_model()

# ---------------------------------------------------------------

# Load dataset for dropdown values (optional)
DATA_CSV = "AI_Impact_on_Jobs_2030.csv"
df_all = pd.read_csv(DATA_CSV) if os.path.exists(DATA_CSV) else None

def get_unique(col, fallback):
    if df_all is not None and col in df_all.columns:
        return sorted(df_all[col].dropna().unique().astype(str).tolist())
    return fallback

job_titles = get_unique("Job_Title", ["Data Analyst", "Software Engineer", "Teacher", "Nurse"])
education_levels = get_unique("Education_Level", ["High School", "Bachelors", "Masters", "PhD"])

st.title("🔮 Risk Category Predictor")

# --------------- Sidebar Input Fields -----------------
with st.sidebar:
    st.header("Input Features")

    job_title = st.selectbox("Job Title", job_titles)
    average_salary = st.number_input("Average Salary", min_value=0, value=55000)
    years_exp = st.number_input("Years Experience", min_value=0, value=3)
    education = st.selectbox("Education Level", education_levels)

    ai_exposure = st.slider("AI Exposure Index", 0.0, 1.0, 0.65, 0.01)
    tech_growth = st.slider("Tech Growth Factor", 0.0, 1.0, 0.45, 0.01)
    automation_prob = st.slider("Automation Probability 2030", 0.0, 1.0, 0.33, 0.01)

    skill_1 = st.slider("Skill 1 Score", 0.0, 1.0, 0.72, 0.01)
    skill_2 = st.slider("Skill 2 Score", 0.0, 1.0, 0.68, 0.01)
    skill_3 = st.slider("Skill 3 Score", 0.0, 1.0, 0.60, 0.01)

    uploaded_file = st.file_uploader("Upload CSV for Batch Prediction", type=["csv"])

    predict_btn = st.button("Predict")

# --------------- Single Prediction -----------------
sample = {
    "Job_Title": job_title,
    "Average_Salary": average_salary,
    "Years_Experience": years_exp,
    "Education_Level": education,
    "AI_Exposure_Index": ai_exposure,
    "Tech_Growth_Factor": tech_growth,
    "Automation_Probability_2030": automation_prob,
    "Skill_1": skill_1,
    "Skill_2": skill_2,
    "Skill_3": skill_3
}

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Single Prediction Input")
    st.json(sample)

    if predict_btn:
        if model is None:
            st.error("❌ Model file not found.\n\nPlace **trained_model.pkl** in the same folder as app.py.")
        else:
            try:
                df = pd.DataFrame([sample])
                pred = model.predict(df)[0]
                st.success(f"🎯 Predicted Risk Category: **{pred}**")

                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(df)[0]
                    classes = model.classes_
                    prob_df = pd.DataFrame({
                        "Class": classes,
                        "Probability": probs
                    }).sort_values("Probability", ascending=False)
                    st.table(prob_df)
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# --------------- Batch Prediction -----------------
with col1:
    st.markdown("---")
    st.subheader("Batch Prediction (CSV Upload)")

    if uploaded_file:
        try:
            df_up = pd.read_csv(uploaded_file)
            st.write("Uploaded preview:")
            st.dataframe(df_up.head())

            if st.button("Run Batch Prediction"):
                preds = model.predict(df_up)
                df_up["Predicted_Risk_Category"] = preds

                st.success("Batch prediction done!")
                st.dataframe(df_up.head())

                csv_out = df_up.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Predictions CSV",
                    csv_out,
                    "predictions.csv",
                    "text/csv"
                )
        except Exception as e:
            st.error(f"Error reading CSV: {e}")

# --------------- Model Info -----------------
with col2:
    st.subheader("Model Status")
    if model:
        st.success("Model Loaded")
        st.write("Model Type:", type(model))
        if hasattr(model, "classes_"):
            st.write("Classes:", list(model.classes_))
    else:
        st.error("Model NOT found")

    st.markdown("---")
    st.subheader("Sample JSON")
    st.code("""{
    "Job_Title": "Data Analyst",
    "Average_Salary": 55000,
    "Years_Experience": 3,
    "Education_Level": "Bachelors",
    "AI_Exposure_Index": 0.65,
    "Tech_Growth_Factor": 0.45,
    "Automation_Probability_2030": 0.33,
    "Skill_1": 0.72,
    "Skill_2": 0.68,
    "Skill_3": 0.60
}""")

