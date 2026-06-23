from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess(df: pd.DataFrame, target_col: str, date_col: str):
    df = df.copy()
    df = df.sort_values(date_col)

    # Handle missing target values by time-based interpolation.
    # pandas requires a DatetimeIndex for method="time".
    df = df.set_index(date_col)
    df[target_col] = df[target_col].interpolate(method="time")
    df[target_col] = df[target_col].bfill().ffill()
    df = df.reset_index()


    # Train/test split: last 20% as test (time-aware)
    n = len(df)
    test_size = int(n * 0.2)

    train_df = df.iloc[: n - test_size].copy()
    test_df = df.iloc[n - test_size :].copy()

    y_train = train_df[target_col].values
    y_test = test_df[target_col].values

    # For regression baseline we will create lag features later; keep scaler here for target
    scaler = StandardScaler()
    y_train_scaled = scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test_scaled = scaler.transform(y_test.reshape(-1, 1)).ravel()

    return {
        "df": df,
        "train_df": train_df,
        "test_df": test_df,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_scaled": y_train_scaled,
        "y_test_scaled": y_test_scaled,
        "scaler": scaler,
        "test_index": test_df[date_col].values,
        "target_col": target_col,
        "date_col": date_col,
    }

