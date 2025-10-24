# train_and_save_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# 1️⃣ Load dataset
data_path = "data/heart_disease.csv"  # Adjust path if needed
data = pd.read_csv(data_path)

# Features and target
X = data.drop("target", axis=1)
y = data["target"]

# 2️⃣ Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3️⃣ Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4️⃣ Train Random Forest model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)

# 5️⃣ Create src folder if it doesn't exist
if not os.path.exists("src"):
    os.makedirs("src")

# 6️⃣ Save model and scaler
joblib.dump(rf, "src/heart_disease_model.pkl")
joblib.dump(scaler, "src/scaler.pkl")

print("✅ Model and scaler saved successfully in 'src/' folder!")
