import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
import json


def load_model():
    """Load saved model, scaler, and feature names."""
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    with open("models/feature_names.json") as f:
        feature_names = json.load(f)
    return model, scaler, feature_names


def predict(input_dict):
    """
    Predict house price from a dictionary of features.

    Example input:
    {
        "MedInc": 5.0,
        "HouseAge": 20.0,
        "AveRooms": 6.0,
        "AveBedrms": 1.0,
        "Population": 800.0,
        "AveOccup": 3.0,
        "Latitude": 37.0,
        "Longitude": -120.0
    }
    """
    model, scaler, feature_names = load_model()

    df = pd.DataFrame([input_dict])

    # Apply same feature engineering as training
    df["RoomsPerHousehold"] = df["AveRooms"] / df["HouseAge"].replace(0, 1)
    df["BedroomsPerRoom"] = df["AveBedrms"] / df["AveRooms"].replace(0, 1)
    df["PopulationPerHousehold"] = df["Population"] / df["AveOccup"].replace(0, 1)
    df["LogPopulation"] = np.log1p(df["Population"])
    df["LogAveOccup"] = np.log1p(df["AveOccup"])

    # Align columns to training feature order
    df = df[feature_names]

    X_scaled = scaler.transform(df)
    price = model.predict(X_scaled)[0]

    return round(price, 2)


if __name__ == "__main__":
    # Example prediction
    sample = {
        "MedInc": 5.0,
        "HouseAge": 20.0,
        "AveRooms": 6.0,
        "AveBedrms": 1.0,
        "Population": 800.0,
        "AveOccup": 3.0,
        "Latitude": 37.0,
        "Longitude": -120.0,
    }

    price = predict(sample)
    print(f"\nPredicted House Price: ${price:,.2f}")
