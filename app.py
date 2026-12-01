
import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="Food Delivery Predictor",
    page_icon="🚚",
    layout="centered"
)

# Load model and dataset
model = joblib.load("food_delivery_model.pkl")
df = pd.read_csv("Food_Delivery_Times.csv")

# Header
st.title("🚚 Food Delivery Time Prediction")
st.markdown(
    "### Smart delivery time estimation using Machine Learning"
)
st.write(
    "Enter the order and courier details below to estimate "
    "the expected delivery time."
)

st.divider()

# Input section
st.subheader("📦 Order Details")

col1, col2 = st.columns(2)

with col1:
    distance = st.slider(
        "Distance (km)",
        float(df["Distance_km"].min()),
        float(df["Distance_km"].max()),
        float(df["Distance_km"].median()),
        step=0.5
    )

    weather = st.selectbox(
        "Weather",
        ["Clear", "Foggy", "Rainy", "Snowy", "Windy"]
    )

    traffic = st.selectbox(
        "Traffic Level",
        ["Low", "Medium", "High"]
    )

with col2:
    time = st.selectbox(
        "Time of Day",
        ["Morning", "Afternoon", "Evening", "Night"]
    )

    vehicle = st.selectbox(
        "Vehicle Type",
        ["Scooter", "Bike", "Car"]
    )

    preparation = st.slider(
        "Preparation Time (minutes)",
        float(df["Preparation_Time_min"].min()),
        float(df["Preparation_Time_min"].max()),
        float(df["Preparation_Time_min"].median()),
        step=1.0
    )

experience = st.slider(
    "Courier Experience (years)",
    float(df["Courier_Experience_yrs"].min()),
    float(df["Courier_Experience_yrs"].max()),
    float(df["Courier_Experience_yrs"].median()),
    step=0.5
)

st.divider()

# Prediction
if st.button("🚀 Predict Delivery Time", use_container_width=True):

    input_data = pd.DataFrame([{
        "Distance_km": distance,
        "Weather": weather,
        "Traffic_Level": traffic,
        "Time_of_Day": time,
        "Vehicle_Type": vehicle,
        "Preparation_Time_min": preparation,
        "Courier_Experience_yrs": experience
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed!")

    st.metric(
        label="Estimated Delivery Time",
        value=f"{prediction:.1f} minutes"
    )

st.divider()

st.caption(
    "Food Delivery Time Prediction | Built with Python, "
    "Pandas, Scikit-learn and Streamlit"
)
