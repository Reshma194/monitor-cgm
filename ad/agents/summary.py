# agents/summary.py
from utils.ollama import call_phi

def generate_summary(data, insights):

    prompt = f"""
You are a clinical assistant.

Patient vitals:
Glucose: {data['glucose']} mg/dL
BP: {data['bp_sys']}/{data['bp_dia']} mmHg
SpO2: {data['spo2']}%
Temperature: {data['temp']} F

Patient symptoms:
{data.get('symptoms', [])}

Detected conditions:
{insights}

Generate a doctor summary including:
- Key observations
- Possible condition interpretation
- Risk level

Keep it short and clear.
"""

    return call_phi(prompt)