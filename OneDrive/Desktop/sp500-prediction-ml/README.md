    # S&P 500 Direction Prediction (Machine Learning)

This project builds a binary classification model to predict whether the S&P 500 index will move **up or down** on the next trading day using historical price data and technical indicators.

The goal is to demonstrate a complete ML pipeline for financial time series:
data collection, feature engineering, model training, evaluation, and model saving.

## Data

- Source: Yahoo Finance via `yfinance`
- Ticker: `^GSPC` (S&P 500 index)
- Period: 2010-01-01 to 2025-01-01 (configurable)

## Features (Inputs to the Model)

Engineered from the closing price (`C`) and returns:

- `Return` – Daily percentage return
- `MA10`, `MA20`, `MA50` – 10, 20, and 50-day moving averages (trend)
- `Volatility20` – 20-day rolling standard deviation of returns (risk)
- `Momentum10` – 10-day price momentum (price vs. 10 days ago)
- `RSI14` – 14-day Relative Strength Index (overbought/oversold signal)

## Target (Label)

- `Target` = 1 if next day's closing price is higher than today's (`C_tomorrow > C_today`)
- `Target` = 0 otherwise

This turns the problem into **binary classification** (Up vs Down).

## Model

- Algorithm: Logistic Regression (from `scikit-learn`)
- Train/test split:
  - 80% training, 20% testing
  - `shuffle=False` to respect time order (past → future)
- Metrics:
  - Accuracy
  - Precision, Recall, F1-score
  - Confusion matrix
- The trained model is saved as:
  - `models/sp500_logreg_model.joblib`

## Project Structure

```text
sp500-prediction-ml/
├─ data/
├─ models/
│  └─ sp500_logreg_model.joblib
├─ notebooks/
│  └─ sp500_ml.ipynb
├─ requirements.txt
└─ README.md
