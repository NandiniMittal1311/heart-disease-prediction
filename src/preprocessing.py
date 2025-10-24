# preprocessing.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

def load_data(path="../data/heart_disease.csv"):
    """Load the heart disease dataset."""
    data = pd.read_csv(path)
    X = data.drop("target", axis=1)
    y = data["target"]
    return X, y

def scale_features(X_train, X_test):
    """Scale features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    # Save the scaler
    joblib.dump(scaler, "../src/scaler.pkl")
    return X_train_scaled, X_test_scaled, scaler
