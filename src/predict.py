import joblib
import numpy as np

# Load saved model and scaler
model = joblib.load("src/heart_disease_model.pkl")
scaler = joblib.load("src/scaler.pkl")

# Define feature names (must match your dataset columns order)
feature_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope',
    'ca', 'thal'
]

print("Enter patient details to predict heart disease (numeric values only):")

# Collect input interactively
patient_data = []
for feature in feature_names:
    while True:
        try:
            value = float(input(f"{feature}: "))
            patient_data.append(value)
            break
        except ValueError:
            print("Invalid input! Please enter a numeric value.")

# Convert to numpy array and scale
patient_array = np.array(patient_data).reshape(1, -1)
patient_scaled = scaler.transform(patient_array)

# Make prediction
prediction = model.predict(patient_scaled)[0]

# Output result
if prediction == 1:
    print("\n⚠️ Prediction: The patient may have heart disease.")
else:
    print("\n✅ Prediction: The patient is unlikely to have heart disease.")
