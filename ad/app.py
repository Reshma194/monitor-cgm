# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS

from agents.risk import evaluate_patient
from agents.summary import generate_summary

app = Flask(__name__)
CORS(app)

# Dummy storage
patients = []

# 🔹 Add patient data
@app.route("/add-patient", methods=["POST"])
def add_patient():
    data = request.json

    insights = evaluate_patient(data)
    summary = generate_summary(data, insights)

    patient_record = {
        "data": data,
        "insights": insights,
        "summary": summary,
        "doctor_recommendation": ""
    }

    patients.append(patient_record)

    return jsonify({
        "message": "Patient analyzed",
        "summary": summary,
        "insights": insights
    })


# 🔹 Get all patients
@app.route("/patients", methods=["GET"])
def get_patients():
    return jsonify(patients)


# 🔹 Doctor adds recommendation
@app.route("/add-recommendation/<int:index>", methods=["POST"])
def add_recommendation(index):
    rec = request.json["recommendation"]

    patients[index]["doctor_recommendation"] = rec

    return jsonify({"message": "Recommendation added"})


if __name__ == "__main__":
    app.run(debug=True)