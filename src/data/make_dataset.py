from __future__ import annotations

import numpy as np
import pandas as pd


def ensure_dataset(path) -> None:
    """Create a synthetic historical time-series dataset if it does not exist."""
    import os

    if os.path.exists(path):
        return

    rng = np.random.default_rng(42)

    # Monthly time series for 8 years
    dates = pd.date_range(start="2016-01-01", end="2023-12-01", freq="MS")
    n = len(dates)
    t = np.arange(n)

    # Components: trend + seasonality + noise
    trend = 0.05 * t
    seasonality = 10 * np.sin(2 * np.pi * t / 12) + 4 * np.cos(2 * np.pi * t / 6)
    noise = rng.normal(0, 2.5, size=n)

    value = 50 + trend + seasonality + noise

    df = pd.DataFrame({"date": dates, "value": value})

    # Add a few missing points for preprocessing demonstration
    missing_idx = rng.choice(n, size=max(3, n // 40), replace=False)
    df.loc[missing_idx, "value"] = np.nan

    # Sort and save
    df = df.sort_values("date").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

