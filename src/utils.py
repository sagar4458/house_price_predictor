import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_data():
    """
    Load the housing dataset from CSV.
    Returns a cleaned pandas DataFrame.
    """
    df = pd.read_csv("data/housing.csv")
    return df


def feature_engineering(df):
    """
    Add new features derived from existing ones.
    """
    df = df.copy()

    # Rooms per household
    df["RoomsPerHousehold"] = df["AveRooms"] / df["HouseAge"].replace(0, 1)

    # Bedrooms ratio
    df["BedroomsPerRoom"] = df["AveBedrms"] / df["AveRooms"].replace(0, 1)

    # Population density per household
    df["PopulationPerHousehold"] = df["Population"] / df["AveOccup"].replace(0, 1)

    # Log transform skewed features
    df["LogPopulation"] = np.log1p(df["Population"])
    df["LogAveOccup"] = np.log1p(df["AveOccup"])

    return df


def preprocess(df, target_col="Price", test_size=0.2, random_state=42):
    """
    Split features and target, scale features, return train/test splits.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()


def get_feature_names(df, target_col="Price"):
    return [col for col in df.columns if col != target_col]
