
import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Semiconductor Quality AI",
    page_icon="🏭",
    layout="wide"
)

st.title("Smart Semiconductor Quality Intelligence")
st.caption("AI-powered semiconductor manufacturing quality prediction")

MODEL_PATH = "models/quality_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Please run train_model.py first.")
    st.stop()

saved = joblib.load(MODEL_PATH)
model = saved["model"]
features = saved["features"]

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Module",
    ["Dashboard", "Quality Prediction", "Model Insights"]
)

if page == "Dashboard":
    st.header("Manufacturing Quality Dashboard")
    st.write("Predict potential manufacturing quality issues using machine learning.")

    col1, col2, col3 = st.columns(3)
    col1.metric("AI Model", "Random Forest")
    col2.metric("Input Features", len(features))
    col3.metric("Prediction Mode", "Real-time")

    st.info("This prototype uses synthetic manufacturing data for demonstration.")

elif page == "Quality Prediction":
    st.header("Wafer Process Quality Prediction")

    with st.form("prediction_form"):
        temperature = st.number_input("Temperature", 40.0, 100.0, 65.0)
        pressure = st.number_input("Pressure", 10.0, 50.0, 30.0)
        vibration = st.number_input("Vibration", 0.0, 10.0, 2.0)
        defect_rate = st.number_input("Defect Rate", 0.0, 15.0, 5.0)
        process_time = st.number_input("Process Time", 30.0, 200.0, 120.0)
        equipment_age = st.number_input("Equipment Age", 1, 100, 30)

        submitted = st.form_submit_button("Predict Quality")

    if submitted:
        input_data = pd.DataFrame([{
            "temperature": temperature,
            "pressure": pressure,
            "vibration": vibration,
            "defect_rate": defect_rate,
            "process_time": process_time,
            "equipment_age": equipment_age
        }])[features]

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        if prediction == 1:
            st.success("Predicted Quality: PASS")
        else:
            st.error("Predicted Quality: FAIL")

        st.metric(
            "Predicted Class Probability",
            f"{max(probabilities) * 100:.2f}%"
        )

elif page == "Model Insights":
    st.header("Random Forest Feature Importance")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(importance["Feature"], importance["Importance"])
    ax.set_xlabel("Feature Importance")
    ax.set_title("Manufacturing Quality Prediction")
    st.pyplot(fig)

    st.subheader("Feature Importance Data")
    st.dataframe(importance.sort_values("Importance", ascending=False))
