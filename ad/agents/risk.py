# agents/risk.py

def evaluate_patient(data):
    insights = []

    # Vitals
    if data["glucose"] > 180:
        insights.append("Hyperglycemia")

    if data["glucose"] < 70:
        insights.append("Hypoglycemia")

    if data["bp_sys"] > 140:
        insights.append("High Blood Pressure")

    if data["spo2"] < 95:
        insights.append("Low Oxygen Level")

    if data["temp"] > 99.5:
        insights.append("Fever")

    # Symptoms
    symptoms = data.get("symptoms", [])

    if "Frequent urination" in symptoms:
        insights.append("Diabetes symptom")

    if "Fatigue" in symptoms:
        insights.append("General weakness")

    if "Blurred vision" in symptoms:
        insights.append("Vision issue (possible diabetes)")

    return insights