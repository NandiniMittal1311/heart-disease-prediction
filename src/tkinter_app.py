import tkinter as tk
from tkinter import messagebox
import joblib
import numpy as np
import os

# Check if model and scaler exist
model_path = "src/heart_disease_model.pkl"
scaler_path = "src/scaler.pkl"

if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    messagebox.showerror("Error", "Model or scaler not found! Run train_and_save_model.py first.")
    exit()

# Load model and scaler
model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# Function to make prediction
def predict():
    try:
        # Get input values and convert to float
        data = [float(entries[f].get()) for f in feature_names]
        data_scaled = scaler.transform(np.array(data).reshape(1, -1))
        pred = model.predict(data_scaled)[0]
        if pred == 1:
            result_label.config(text="⚠️ Heart Disease Risk")
        else:
            result_label.config(text="✅ No Heart Disease")
    except ValueError:
        messagebox.showerror("Invalid input", "Please enter valid numeric values for all fields.")

# Tkinter window
root = tk.Tk()
root.title("Heart Disease Prediction")

# Features (must match your dataset)
feature_names = [
    'age','sex','cp','trestbps','chol','fbs','restecg',
    'thalach','exang','oldpeak','slope','ca','thal'
]

entries = {}

# Create input fields
for f in feature_names:
    frame = tk.Frame(root)
    frame.pack(pady=2)
    label = tk.Label(frame, text=f, width=25, anchor='w')
    label.pack(side='left')
    entry = tk.Entry(frame, width=10)
    entry.pack(side='left')
    entries[f] = entry

# Predict button
predict_button = tk.Button(root, text="Predict", command=predict, bg="blue", fg="white")
predict_button.pack(pady=10)

# Result label
result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

root.mainloop()
