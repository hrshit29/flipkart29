"""
Stage 5 — Enforcement Window Analysis

For each cluster, finds:
  best_hour_window   — 2-hour window with the highest *weighted* violation rate
  best_day           — day of week with most violations
  hourly_profile     — JSON-serialisable dict of {hour: count} for the cluster

These drive the "when to deploy" recommendations in station briefs.
"""

import pandas as pd
import numpy as np
import json
from typing import List


DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _best_2h_window(hour_series: pd.Series) -> str:
    """Return the 2-hour window label with the highest total violations."""
    hourly = hour_series.value_counts().reindex(range(24), fill_value=0)
    # Rolling 2-hour sum
    best_start = int(
        pd.Series(
            [hourly[h % 24] + hourly[(h + 1) % 24] for h in range(24)]
        ).idxmax()
    )
    h1, h2 = best_start % 24, (best_start + 1) % 24
    return f"{_fmt_hour(h1)}–{_fmt_hour(h2+1)}"


def _fmt_hour(h: int) -> str:
    h = h % 24
    if h == 0:   return "12am"
    if h == 12:  return "12pm"
    return f"{h}am" if h < 12 else f"{h-12}pm"


def _best_day(dow_series: pd.Series) -> str:
    return DAY_NAMES[int(dow_series.value_counts().idxmax())]


def compute_enforcement_windows(
    df: pd.DataFrame,
    cluster_scores: pd.DataFrame,
    peak_hours: List[int],
) -> pd.DataFrame:
    """
    Attaches time-window columns to cluster_scores in place.

    New columns:
      best_hour_window  — e.g. "8am–10am"
      best_day          — e.g. "Sun"
      peak_window_count — violations that fall in the best peak window
      hourly_profile    — JSON string {hour: count}
    """
    clustered = df[df["cluster"] != -1]

    windows = {}
    for cid, grp in clustered.groupby("cluster"):
        hourly_counts = grp["hour"].value_counts().reindex(range(24), fill_value=0).to_dict()
        windows[cid] = {
            "best_hour_window": _best_2h_window(grp["hour"]),
            "best_day":         _best_day(grp["day_of_week"]),
            "hourly_profile":   json.dumps({str(k): int(v) for k, v in hourly_counts.items()}),
            "peak_window_count": int(grp["is_peak_hour"].sum()),
        }

    win_df = pd.DataFrame.from_dict(windows, orient="index").reset_index()
    win_df.columns = ["cluster_id"] + list(win_df.columns[1:])

    cluster_scores = cluster_scores.merge(win_df, on="cluster_id", how="left")
    return cluster_scores
