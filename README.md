# Predictive Analytics Using Historical Data (Demo Project)

This project builds a predictive model to forecast future trends from historical time-series data.

## What’s included
- Synthetic historical dataset generator (`data/synthetic_timeseries.csv`)
- Data cleaning & preprocessing
- Forecasting with:
  - Baseline regression (lag features)
  - Time-series model (SARIMAX)
- Evaluation metrics (MAE, RMSE, MAPE)
- Visualizations of historical vs. forecast

## How to run
### 1) Create/activate a virtual environment
```bat
python -m venv .venv
.venv\Scripts\activate
```

### 2) Install dependencies
```bat
pip install -r requirements.txt
```

### 3) Run the end-to-end pipeline
```bat
python main.py
```

Outputs:
- `data/synthetic_timeseries.csv`
- `outputs/metrics.json`
- `outputs/forecast.png`
- Console logs with evaluation results

