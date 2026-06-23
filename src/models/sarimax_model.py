from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX


def train_sarimax_and_forecast(preprocessed, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)):
    """SARIMAX forecast for the test horizon."""
    warnings.filterwarnings("ignore")

    y_train = preprocessed["y_train"]
    y_test = preprocessed["y_test"]

    model = SARIMAX(
        y_train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)

    forecast = res.forecast(steps=len(y_test))
    preds = np.asarray(forecast)
    return preds, None

