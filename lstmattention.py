import os
import numpy as np
import pandas as pd
import zipfile
import pickle

import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Attention
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error


# -------------------------------
# Extract Dataset
# -------------------------------

zip_path = "Shanghai_T2DM.zip"
extract_path = "Shanghai_T2DM"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

folder_path = os.path.join(extract_path, "Shanghai_T2DM")


# -------------------------------
# Load Data
# -------------------------------

all_data = []

for file in os.listdir(folder_path):
    if file.endswith(".xlsx") or file.endswith(".xls"):
        df = pd.read_excel(os.path.join(folder_path, file))
        df.columns = df.columns.str.strip()

        glucose_col = None
        for col in df.columns:
            if "CGM" in col:
                glucose_col = col
                break

        if glucose_col is None:
            continue

        df = df[['Date', glucose_col]]
        df.columns = ['Time', 'Glucose']
        df['Patient_ID'] = file.split("_")[0]

        all_data.append(df)

data = pd.concat(all_data, ignore_index=True)


# -------------------------------
# Preprocessing
# -------------------------------

data['Time'] = pd.to_datetime(data['Time'])
data = data[(data['Glucose'] > 40) & (data['Glucose'] < 400)]
data = data.sort_values(['Patient_ID', 'Time'])

data['Glucose'] = data.groupby('Patient_ID')['Glucose'].transform(lambda x: x.interpolate())
data = data.dropna()


# -------------------------------
# Patient-wise Normalization
# -------------------------------

scalers = {}
normalized_groups = []

for pid, group in data.groupby('Patient_ID'):
    scaler = MinMaxScaler()
    group = group.copy()
    group['Glucose'] = scaler.fit_transform(group[['Glucose']])
    scalers[pid] = scaler
    normalized_groups.append(group)

data = pd.concat(normalized_groups).reset_index(drop=True)


# -------------------------------
# Create Sequences
# -------------------------------

window_size = 8
horizon = 2

patients = data['Patient_ID'].unique()

train_patients = patients[:int(0.8 * len(patients))]
test_patients = patients[int(0.8 * len(patients)):]

X_train, Y_train = [], []
X_test, Y_test = [], []

for pid in train_patients:
    glucose = data[data['Patient_ID'] == pid]['Glucose'].values
    for i in range(len(glucose) - window_size - horizon):
        X_train.append(glucose[i:i+window_size])
        Y_train.append(glucose[i+window_size+horizon-1])

for pid in test_patients:
    glucose = data[data['Patient_ID'] == pid]['Glucose'].values
    for i in range(len(glucose) - window_size - horizon):
        X_test.append(glucose[i:i+window_size])
        Y_test.append(glucose[i+window_size+horizon-1])

X_train = np.array(X_train).reshape(-1, window_size, 1)
Y_train = np.array(Y_train)

X_test = np.array(X_test).reshape(-1, window_size, 1)
Y_test = np.array(Y_test)


# -------------------------------
# Build Attention LSTM
# -------------------------------

def build_lstm_attention():
    inputs = Input(shape=(window_size, 1))
    lstm_out = LSTM(64, return_sequences=True)(inputs)
    lstm_out = Dropout(0.2)(lstm_out)
    attention = Attention()([lstm_out, lstm_out])
    context = LSTM(32)(attention)
    outputs = Dense(1)(context)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

model = build_lstm_attention()

early_stop = EarlyStopping(patience=5, restore_best_weights=True)

model.fit(
    X_train, Y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# -------------------------------
# Save Model and Scalers
# -------------------------------

model.save("attention_lstm_model.keras")

with open("scalers.pkl", "wb") as f:
    pickle.dump(scalers, f)

print("Model and scalers saved successfully.")