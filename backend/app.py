from flask import Flask, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import os
import random
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

WINDOW_SIZE = 8

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "attention_lstm_model.h5")
SCALER_PATH = os.path.join(BASE_DIR, "scalers.pkl")
DATA_DIR = os.path.join(BASE_DIR, "data")

model = load_model(MODEL_PATH, compile=False)

with open(SCALER_PATH, "rb") as f:
    scalers = pickle.load(f)

scaler = list(scalers.values())[0]

files = [f for f in os.listdir(DATA_DIR) if f.endswith(".xlsx")]

selected_file = random.choice(files)
print("Locked patient file:", selected_file)

df = pd.read_excel(os.path.join(DATA_DIR, selected_file))
df.columns = df.columns.str.strip()

df["Date"] = pd.to_datetime(df["Date"])
df["CGM (mg / dl)"] = df["CGM (mg / dl)"].astype(float)

timestamps = df["Date"].tolist()
glucose_series = df["CGM (mg / dl)"].round(2).tolist()

pointer = WINDOW_SIZE


def glucose_zone(value):
    if value < 70:
        return "🔴 Low Glucose"
    if value <= 140:
        return "🟢 In Range"
    if value <= 180:
        return "🟡 Slightly High"
    return "🔴 High Glucose"


def detect_trend(values):
    delta = values[-1] - values[-3]
    if delta > 15:
        return "Rapidly Rising"
    elif delta < -15:
        return "Rapidly Falling"
    return "Stable"


def trend_arrow(trend):
    if trend == "Rapidly Rising":
        return "↑ Rising"
    if trend == "Rapidly Falling":
        return "↓ Falling"
    return "→ Stable"


@app.route("/cgm", methods=["GET"])
def stream_cgm():
    global pointer

    if pointer >= len(glucose_series):
        pointer = WINDOW_SIZE

    current_glucose = round(float(glucose_series[pointer]), 2)

    latest_window = glucose_series[pointer - WINDOW_SIZE:pointer]

    arr = np.array(latest_window).reshape(-1, 1)
    scaled = scaler.transform(arr)
    scaled = scaled.reshape(1, WINDOW_SIZE, 1)

    pred_scaled = model.predict(scaled, verbose=0)
    prediction = scaler.inverse_transform(pred_scaled)[0][0]
    prediction = round(float(prediction), 2)

    trend = detect_trend(latest_window)
    trend_display = trend_arrow(trend)

    zone = glucose_zone(current_glucose)

    response = {
        "timestamp": timestamps[pointer].strftime("%H:%M"),
        "glucose": current_glucose,
        "prediction": prediction,
        "trend": trend_display,
        "zone": zone
    }

    pointer += 1

    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True)