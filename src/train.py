import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

from src.utils import load_data, feature_engineering, preprocess


def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model and return metrics dict."""
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n{'='*40}")
    print(f"  {model_name}")
    print(f"{'='*40}")
    print(f"  R² Score : {r2:.4f}")
    print(f"  RMSE     : ${rmse:,.0f}")
    print(f"  MAE      : ${mae:,.0f}")

    return {"model": model_name, "r2": round(r2, 4), "rmse": round(rmse, 2), "mae": round(mae, 2)}


def plot_model_comparison(results, save_path="models/model_comparison.png"):
    """Bar chart comparing all models."""
    df = pd.DataFrame(results)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Model Comparison", fontsize=16, fontweight="bold")

    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    for ax, metric, label in zip(
        axes,
        ["r2", "rmse", "mae"],
        ["R² Score (higher is better)", "RMSE in $ (lower is better)", "MAE in $ (lower is better)"]
    ):
        bars = ax.bar(df["model"], df[metric], color=colors)
        ax.set_title(label, fontsize=11)
        ax.set_xticklabels(df["model"], rotation=15, ha="right", fontsize=9)
        for bar, val in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + bar.get_height()*0.01,
                    f"{val:,.4f}" if metric == "r2" else f"${val:,.0f}",
                    ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved model comparison chart → {save_path}")


def plot_predictions(model, X_test, y_test, model_name, save_path="models/predictions.png"):
    """Actual vs Predicted scatter plot for best model."""
    y_pred = model.predict(X_test)

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.3, color="#4C72B0", s=10)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect prediction")
    plt.xlabel("Actual Price ($)", fontsize=12)
    plt.ylabel("Predicted Price ($)", fontsize=12)
    plt.title(f"Actual vs Predicted — {model_name}", fontsize=14)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved predictions chart → {save_path}")


def plot_feature_importance(model, feature_names, save_path="models/feature_importance.png"):
    """Feature importance from XGBoost."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(importances)), importances[indices], color="#55A868")
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha="right")
    plt.title("XGBoost Feature Importances", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved feature importance chart → {save_path}")


def plot_eda(df, save_path="models/eda.png"):
    """EDA: price distribution + correlation heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Price distribution
    axes[0].hist(df["Price"], bins=50, color="#4C72B0", edgecolor="white")
    axes[0].set_title("House Price Distribution", fontsize=13)
    axes[0].set_xlabel("Price ($)")
    axes[0].set_ylabel("Count")

    # Correlation heatmap
    corr = df[["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude", "Price"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1], annot_kws={"size": 8})
    axes[1].set_title("Feature Correlation Heatmap", fontsize=13)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved EDA chart → {save_path}")


def train():
    print("\n Loading dataset...")
    df = load_data()
    print(f"  Dataset shape: {df.shape}")
    print(f"  Price range: ${df['Price'].min():,.0f} — ${df['Price'].max():,.0f}")

    print("\n Running EDA...")
    os.makedirs("models", exist_ok=True)
    plot_eda(df, save_path="models/eda.png")

    print("\n Engineering features...")
    df = feature_engineering(df)

    print("\n Preprocessing...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)
    print(f"  Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    # Define models
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1),
        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0
        ),
    }

    results = []
    trained_models = {}

    print("\n Training models...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)
        trained_models[name] = model

    # Save best model (XGBoost)
    best_model = trained_models["XGBoost"]
    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    with open("models/feature_names.json", "w") as f:
        json.dump(feature_names, f)

    with open("models/results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n Saved: models/best_model.pkl")
    print(" Saved: models/scaler.pkl")

    # Plots
    print("\n Generating charts...")
    plot_model_comparison(results)
    plot_predictions(best_model, X_test, y_test, "XGBoost")
    plot_feature_importance(best_model, feature_names)

    print("\n Training complete!")
    print(" Best model: XGBoost")
    best = [r for r in results if r["model"] == "XGBoost"][0]
    print(f" R² = {best['r2']} | RMSE = ${best['rmse']:,.0f} | MAE = ${best['mae']:,.0f}")


if __name__ == "__main__":
    train()
