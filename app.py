import streamlit as st
import numpy as np
import joblib

# --- Load Saved Model + Scaler ---
saved_objects = joblib.load("wind_energy_forecasting.pkl")
model = saved_objects["model"]
scaler = saved_objects["scaler"]

# --- Streamlit UI ---
st.title("🌬️ Wind Energy Forecasting App")
st.write("Enter wind parameters to predict power output (kW)")

# --- User Input ---
wind_speed = st.number_input("🌪️Wind Speed (m/s)", min_value=0.0, step=0.1)
wind_direction = st.number_input("🧭Wind Direction (°)", min_value=0.0, max_value=360.0, step=1.0)
theoretical_power = st.number_input("🔋Theoretical Power Curve (kWh)", min_value=0.0, step=1.0)

# --- Predict Button ---
if st.button("🚀Predict Power Output"):
    # Create feature input
    features = np.array([[wind_speed, wind_direction, theoretical_power]])
    
    # Scale input
    features_scaled = scaler.transform(features)
    
    # Predict
    prediction = model.predict(features_scaled)
    
    st.success(f"⚡ Predicted Power Output: {prediction[0]:.2f} kW")
