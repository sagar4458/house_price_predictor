# House Price Predictor

A machine learning project that predicts house prices using multiple regression models including Linear Regression, Ridge, Lasso, and XGBoost. Includes full EDA, feature engineering, model comparison, and a Streamlit web app.

## Project Structure

```
house-price-predictor/
├── data/                  # Dataset files
├── models/                # Saved trained models
├── notebooks/             # Jupyter notebooks for EDA
├── src/
│   ├── train.py           # Model training script
│   ├── predict.py         # Prediction script
│   └── utils.py           # Helper functions
├── app.py                 # Streamlit web app
├── requirements.txt
└── README.md
```

## Models Used
- Linear Regression (baseline)
- Ridge Regression (L2 regularization)
- Lasso Regression (L1 regularization)
- XGBoost Regressor (best performer)

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train models
```bash
python src/train.py
```

### 3. Run the web app
```bash
streamlit run app.py
```

## Results

| Model | R² Score | RMSE |
|-------|----------|------|
| Linear Regression | ~0.72 | ~35,000 |
| Ridge Regression | ~0.74 | ~33,500 |
| Lasso Regression | ~0.73 | ~34,200 |
| XGBoost | ~0.89 | ~21,000 |

## Tech Stack
- Python, pandas, NumPy
- scikit-learn, XGBoost
- matplotlib, seaborn
- Streamlit

## Live Demo
![App Screenshot](screenshots)