# 🏠 House Price Predictor

A machine learning project that predicts house prices from housing/demographic features, benchmarking four regression models — Linear Regression, Ridge, Lasso, and XGBoost — and shipping the best-performing model behind an interactive Streamlit dashboard.

The project covers the full regression workflow: exploratory data analysis, feature engineering, model training and comparison, and a production-style web app for live predictions.

---

## Features

- **End-to-end regression pipeline** — from raw data to a deployed, interactive prediction app
- **Multi-model benchmarking** — Linear, Ridge, Lasso, and XGBoost trained and compared side-by-side on identical train/test splits
- **Feature engineering** — derived features (rooms per household, bedroom ratio, population density, log-transforms for skewed variables) to improve model signal beyond the raw inputs
- **Interactive Streamlit dashboard** — live price prediction, model comparison charts, and feature-importance visualization, styled with a custom dark theme
- **Reproducible training** — a single `train.py` script regenerates all models, metrics, and charts from scratch

---

## Dataset

The model is trained on a housing dataset of **20,640 records** with the following raw features:

| Feature | Description |
|---|---|
| `MedInc` | Median income in the block |
| `HouseAge` | Median house age |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block population |
| `AveOccup` | Average household occupancy |
| `Latitude` / `Longitude` | Geographic location |
| `Price` | Target variable — median house value |

### Engineered Features
On top of the raw columns, the pipeline derives:
- `RoomsPerHousehold` — rooms normalized by house age
- `BedroomsPerRoom` — bedroom-to-room ratio
- `PopulationPerHousehold` — population density per occupancy
- `LogPopulation`, `LogAveOccup` — log-transforms to reduce skew in heavy-tailed features

---

## Models Used

| Model | Notes |
|---|---|
| Linear Regression | Baseline, no regularization |
| Ridge Regression | L2 regularization |
| Lasso Regression | L1 regularization |
| **XGBoost Regressor** | Best performer — gradient-boosted trees |

All models are trained on an identical 80/20 train-test split (`random_state=42`) with standardized features (`StandardScaler`), ensuring a fair, apples-to-apples comparison.

---

## Results

| Model | R² Score | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 0.8971 | $32,683 | $25,606 |
| Ridge Regression | 0.8971 | $32,684 | $25,606 |
| Lasso Regression | 0.8971 | $32,683 | $25,606 |
| **XGBoost** | **0.9128** | **$30,090** | **$23,873** |

XGBoost outperforms the linear baselines across every metric, cutting RMSE by roughly **8%** and explaining **~91.3%** of the variance in house prices on unseen test data.

---

## Screenshots

**Dashboard Overview**
![House Price Predictor Dashboard](screenshots/House%20Price%20Predictor%20dashboard.png)

**Input Panel** — enter property details to get a live price prediction
![Input Panel](screenshots/input.png)

**Model Comparison** — side-by-side R², RMSE, and MAE across all four models
![Model Comparison](screenshots/model%20comparisions.png)

**Model Performance** — best model summary (XGBoost) with key metrics
![Model Performance](screenshots/model%20performance.png)

**Dashboard Layout** — full side navigation and app layout
![Side Layout](screenshots/side%20layout.png)

---

## Project Structure

```
house-price-predictor/
├── data/
│   └── housing.csv        # Training dataset (20,640 records)
├── models/                # Saved trained models, scaler, and metrics
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.json
│   ├── results.json
│   ├── eda.png
│   ├── model_comparison.png
│   ├── feature_importance.png
│   └── predictions.png
├── screenshots/           # App screenshots used in this README
├── src/
│   ├── train.py           # Trains all 4 models, saves metrics + charts
│   ├── predict.py         # Loads saved model for single-input prediction
│   └── utils.py           # Data loading, feature engineering, preprocessing
├── app.py                 # Streamlit web app
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **Language:** Python
- **Data & Modeling:** pandas, NumPy, scikit-learn, XGBoost
- **Visualization:** matplotlib, seaborn
- **App/Deployment:** Streamlit
- **Utilities:** joblib (model serialization)

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the models
```bash
python src/train.py
```
This trains all four models, evaluates them on the held-out test set, and saves the trained models, scaler, feature names, metrics (`results.json`), and comparison/EDA charts to the `models/` directory.

### 3. Run the web app
```bash
streamlit run app.py
```
This launches the interactive dashboard where you can input property details and get a live price prediction, alongside model comparison and feature-importance visualizations.

### 4. Run a standalone prediction (optional)
```bash
python src/predict.py
```
Runs a sample prediction using the saved model, useful for quick sanity checks without launching the full app.

---

## Future Improvements

- Add SHAP-based explainability for individual predictions, similar to the classification-side interpretability approach used in other projects
- Hyperparameter tuning for XGBoost (currently using default parameters) via Optuna or GridSearchCV
- Deploy the Streamlit app to a public host (Streamlit Community Cloud / Render) for a live demo link

---

## Author

**Gullinkala Mouli Sagar**
[GitHub](https://github.com/sagar4458) · [LinkedIn](https://www.linkedin.com/in/g-mouli-sagar-389621205/)
