import numpy as np
import pickle
from tensorflow.keras.models import load_model

model = load_model("attention_lstm_model.h5", compile=False)

# Load saved scalers
with open("scalers.pkl", "rb") as f:
    scalers = pickle.load(f)

window_size = 8


def predict_30min(input_values, patient_id):

    if len(input_values) != window_size:
        raise ValueError(f"Input must contain {window_size} values.")

    scaler = scalers[patient_id]

    input_array = np.array(input_values).reshape(-1, 1)
    input_scaled = scaler.transform(input_array)
    input_scaled = input_scaled.reshape(1, window_size, 1)

    pred_scaled = model.predict(input_scaled, verbose=0)
    pred_real = scaler.inverse_transform(pred_scaled)[0][0]

    return pred_real


# Example usage
patient_id = list(scalers.keys())[0]

example_input = [120, 115, 110, 105, 100, 98, 95, 92]

prediction = predict_30min(example_input, patient_id)

print("Input:", example_input)
print("Predicted glucose after 30 min:", round(prediction, 2), "mg/dL")