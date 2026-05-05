import os
import random
import numpy as np
import pandas as pd
import pickle
import streamlit as st
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# -------------------------------
# Load Model (IMPORTANT FIX)
# -------------------------------

model = load_model("attention_lstm_model.h5", compile=False)

# -------------------------------
# Load Scalers
# -------------------------------

with open("scalers.pkl", "rb") as f:
    scalers = pickle.load(f)

window_size = 8

# -------------------------------
# Load Dataset Directly
# -------------------------------

zip_path = "Shanghai_T2DM.zip"
extract_path = "Shanghai_T2DM"

import zipfile
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

folder_path = os.path.join(extract_path, "Shanghai_T2DM")

all_data = []

for file in os.listdir(folder_path):
    if file.endswith(".xlsx"):
        df = pd.read_excel(os.path.join(folder_path, file))
        df.columns = df.columns.str.strip()
        glucose_col = [col for col in df.columns if "CGM" in col][0]
        df = df[['Date', glucose_col]]
        df.columns = ['Time', 'Glucose']
        df['Patient_ID'] = file.split("_")[0]
        all_data.append(df)

data = pd.concat(all_data, ignore_index=True)
data['Time'] = pd.to_datetime(data['Time'])
data = data.sort_values(['Patient_ID', 'Time'])

# -------------------------------
# Select Random Patient
# -------------------------------

patient_ids = data["Patient_ID"].unique()
selected_patient = random.choice(patient_ids)

patient_data = data[data["Patient_ID"] == selected_patient].copy()

recent_glucose = patient_data["Glucose"].values[-window_size:]

scaler = scalers[selected_patient]

input_array = np.array(recent_glucose).reshape(-1,1)
input_scaled = scaler.transform(input_array)
input_scaled = input_scaled.reshape(1, window_size, 1)

pred_scaled = model.predict(input_scaled, verbose=0)
prediction = scaler.inverse_transform(pred_scaled)[0][0]

# -------------------------------
# Dashboard UI
# -------------------------------

st.title("AI-Based Type 2 Glucose Prediction Dashboard")

st.subheader(f"Patient ID: {selected_patient}")

fig, ax = plt.subplots()
ax.plot(patient_data["Glucose"].values[-50:], label="Recent CGM")
ax.axhline(180, linestyle="--")
ax.axhline(70, linestyle="--")
ax.legend()

st.pyplot(fig)

st.subheader(f"Predicted 30-min Glucose: {round(prediction,2)} mg/dL")

# -------------------------------
# Alerts
# -------------------------------

trend = recent_glucose[-1] - recent_glucose[0]

if prediction > 180:
    st.error("⚠ Hyperglycemia Risk in 30 minutes")
elif prediction < 70:
    st.warning("⚠ Hypoglycemia Risk in 30 minutes")
else:
    st.success("✓ Glucose likely stable")

if trend > 20:
    st.warning("⚠ Rapidly Rising Glucose")
elif trend < -20:
    st.warning("⚠ Rapidly Dropping Glucose")