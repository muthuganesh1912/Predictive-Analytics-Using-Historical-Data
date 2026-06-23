from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error


def _make_lag_features(y: np.ndarray, lags: int):
    X = []
    y_out = []
    for i in range(lags, len(y)):
        X.append(y[i - lags : i])
        y_out.append(y[i])
    return np.asarray(X), np.asarray(y_out)


def train_baseline_and_forecast(preprocessed, lags: int = 12, alpha: float = 1.0):
    """Lag-feature regression baseline.

    Returns predictions aligned with preprocessed test length.
    """
    y_train_s = preprocessed["y_train_scaled"]
    y_test_s = preprocessed["y_test_scaled"]
    scaler = preprocessed["scaler"]

    # Create training design matrix from scaled training data
    X_train, y_train_reg = _make_lag_features(y_train_s, lags=lags)

    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_train, y_train_reg)

    # Forecast test steps recursively using last train points
    history = list(y_train_s[-lags:])
    preds_scaled = []
    for _ in range(len(y_test_s)):
        x = np.array(history[-lags:]).reshape(1, -1)
        yhat = model.predict(x)[0]
        preds_scaled.append(yhat)
        history.append(yhat)

    preds_scaled = np.asarray(preds_scaled)
    preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    return preds, None

