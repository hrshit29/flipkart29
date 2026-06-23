"""
Forecasting Module — Surge Prediction
(Extension: runs after main pipeline)

Uses SARIMA (via statsmodels) to predict violation counts
for the next 6 hours at a given cluster, enabling *proactive*
patrol deployment before congestion peaks.

Usage:
    from src.forecasting import fit_cluster_forecast, predict_next_hours
    model = fit_cluster_forecast(df, cluster_id=2)
    forecast = predict_next_hours(model, hours=6)
    print(forecast)

Requirements: pip install statsmodels
"""

import warnings
import pandas as pd
import numpy as np

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    warnings.warn("statsmodels not installed. Forecasting module disabled. "
                  "Run: pip install statsmodels")


def _build_hourly_series(df: pd.DataFrame, cluster_id: int) -> pd.Series:
    """Aggregate violation counts into an hourly time series for one cluster."""
    mask = df["cluster"] == cluster_id
    sub  = df[mask].copy()
    sub["hour_bucket"] = sub["created_datetime"].dt.floor("h")
    series = sub.groupby("hour_bucket").size()
    # Reindex to fill gaps with 0
    full_idx = pd.date_range(series.index.min(), series.index.max(), freq="h")
    return series.reindex(full_idx, fill_value=0)


def fit_cluster_forecast(df: pd.DataFrame, cluster_id: int):
    """
    Fit a SARIMA(1,0,1)(1,0,1,24) model on hourly violation counts
    for the specified cluster.

    Returns the fitted model result object, or None if statsmodels unavailable.
    """
    if not HAS_STATSMODELS:
        print("statsmodels not available — skipping forecast.")
        return None

    series = _build_hourly_series(df, cluster_id)

    if len(series) < 48:
        print(f"Cluster {cluster_id}: insufficient data for forecasting "
              f"(need ≥48h, got {len(series)}h).")
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            series,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, 24),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        result = model.fit(disp=False, maxiter=200)

    return result


def predict_next_hours(fitted_result, hours: int = 6) -> pd.DataFrame:
    """
    Generate an h-step ahead forecast with 95% confidence interval.

    Returns a DataFrame with columns:
        timestamp, predicted_violations, lower_95, upper_95, risk_flag
    """
    if fitted_result is None:
        return pd.DataFrame()

    forecast = fitted_result.get_forecast(steps=hours)
    mean     = forecast.predicted_mean
    ci       = forecast.conf_int(alpha=0.05)

    out = pd.DataFrame({
        "timestamp":             mean.index,
        "predicted_violations":  mean.values.clip(0).round(1),
        "lower_95":              ci.iloc[:, 0].clip(0).round(1),
        "upper_95":              ci.iloc[:, 1].clip(0).round(1),
    })

    # Flag hours where predicted count is in top quartile of training data
    threshold = fitted_result.model.endog.quantile(0.75)
    out["risk_flag"] = out["predicted_violations"] >= threshold

    return out


# ── Fallback: simple moving-average heuristic (no statsmodels needed) ─────────

def simple_hourly_forecast(df: pd.DataFrame, cluster_id: int, hours: int = 6) -> pd.DataFrame:
    """
    Lightweight fallback when statsmodels is unavailable.
    Uses a 4-week day-of-week + hour-of-day average.
    """
    mask = df["cluster"] == cluster_id
    sub  = df[mask].copy()

    sub["dow_hour"] = sub["day_of_week"].astype(str) + "_" + sub["hour"].astype(str)
    avg = sub.groupby("dow_hour").size() / sub["week"].nunique()

    now    = pd.Timestamp.now(tz="UTC").floor("h")
    rows   = []
    for i in range(1, hours + 1):
        ts      = now + pd.Timedelta(hours=i)
        key     = f"{ts.dayofweek}_{ts.hour}"
        pred    = avg.get(key, avg.mean())
        rows.append({
            "timestamp":             ts,
            "predicted_violations":  round(pred, 1),
            "lower_95":              round(max(pred * 0.6, 0), 1),
            "upper_95":              round(pred * 1.4, 1),
            "risk_flag":             pred >= avg.quantile(0.75),
        })
    return pd.DataFrame(rows)
