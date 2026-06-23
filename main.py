import json
from pathlib import Path

import pandas as pd

from src.data.make_dataset import ensure_dataset
from src.features.preprocess import load_and_preprocess
from src.models.baseline import train_baseline_and_forecast
# SARIMAX is optional; import lazily to allow running without statsmodels

from src.evaluate.metrics import compute_metrics
from src.visualize.plot_forecast import plot_forecasts


def main():
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "synthetic_timeseries.csv"
    outputs_dir = root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    ensure_dataset(data_path)

    df = pd.read_csv(data_path, parse_dates=["date"])
    preprocessed = load_and_preprocess(df, target_col="value", date_col="date")

    # Baseline model
    baseline_preds, baseline_future_index = train_baseline_and_forecast(preprocessed)
    baseline_metrics = compute_metrics(
        y_true=preprocessed["y_test"],
        y_pred=baseline_preds,
    )

    # SARIMAX model (optional)
    sarimax_metrics = None
    sarimax_preds = None
    try:
        from src.models.sarimax_model import train_sarimax_and_forecast

        sarimax_preds, _ = train_sarimax_and_forecast(preprocessed)
        sarimax_metrics = compute_metrics(
            y_true=preprocessed["y_test"],
            y_pred=sarimax_preds,
        )
    except Exception as e:
        print("SARIMAX step skipped (statsmodels may be unavailable):", repr(e))


    results = {
        "baseline_lag_regression": baseline_metrics,
        "sarimax": sarimax_metrics,
    }

    with open(outputs_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    plot_forecasts(
        date_col_index=preprocessed["test_index"],
        y_train=preprocessed["y_train"],
        y_test=preprocessed["y_test"],
        baseline_pred=baseline_preds,
        sarimax_pred=sarimax_preds,
        title="Forecast comparison: Baseline vs SARIMAX",
        out_path=outputs_dir / "forecast.png",
    )

    print("Saved metrics to:", outputs_dir / "metrics.json")
    print("Saved plot to:", outputs_dir / "forecast.png")
    print("\nMetrics:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

