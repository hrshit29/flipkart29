"""
Stage 2 — Feature Engineering

Derived columns added to every violation row:
  congestion_weight   — how badly this violation type blocks traffic (1–13)
  hour                — 0-23
  day_of_week         — 0=Mon … 6=Sun
  month               — 1-12
  is_peak_hour        — bool: falls in defined peak windows
  violation_severity  — categorical: LOW / MEDIUM / HIGH / CRITICAL
  primary_violation   — simplified top-level violation tag
"""

import pandas as pd
import numpy as np
from typing import List


# ── Congestion weight rules ────────────────────────────────────────────────────
# Each keyword adds its weight; a single violation string may trigger several.
WEIGHT_RULES = [
    ("TRAFFIC LIGHT",   3),
    ("ZEBRA",           3),
    ("ROAD CROSSING",   3),
    ("MAIN ROAD",       3),
    ("DOUBLE PARKING",  2),
    ("BUSTOP",          2),
    ("SCHOOL",          2),
    ("HOSPITAL",        2),
    ("FOOTPATH",        1),
    ("WRONG PARKING",   1),
    ("NO PARKING",      1),
    ("OPPOSITE",        1),
]

PRIMARY_MAP = {
    "TRAFFIC LIGHT":   "signal_zone",
    "ZEBRA":           "signal_zone",
    "MAIN ROAD":       "arterial",
    "DOUBLE PARKING":  "double_park",
    "BUSTOP":          "transit_zone",
    "FOOTPATH":        "footpath",
    "WRONG PARKING":   "wrong_park",
    "NO PARKING":      "no_park",
}


def _congestion_weight(violation: str) -> int:
    score = 0
    for keyword, pts in WEIGHT_RULES:
        if keyword in violation:
            score += pts
    return max(score, 1)   # minimum weight 1


def _primary_violation(violation: str) -> str:
    for keyword, label in PRIMARY_MAP.items():
        if keyword in violation:
            return label
    return "other"


def _severity_label(weight: int) -> str:
    if weight >= 6:
        return "CRITICAL"
    if weight >= 4:
        return "HIGH"
    if weight >= 2:
        return "MEDIUM"
    return "LOW"


def engineer_features(df: pd.DataFrame, peak_hours: List[int]) -> pd.DataFrame:
    df = df.copy()

    # ── Congestion weight ──────────────────────────────────────────────────────
    df["congestion_weight"]   = df["violation_type"].apply(_congestion_weight)
    df["violation_severity"]  = df["congestion_weight"].apply(_severity_label)
    df["primary_violation"]   = df["violation_type"].apply(_primary_violation)

    # ── Temporal features ──────────────────────────────────────────────────────
    df["hour"]        = df["created_datetime"].dt.hour
    df["day_of_week"] = df["created_datetime"].dt.dayofweek   # 0=Mon
    df["month"]       = df["created_datetime"].dt.month
    df["week"]        = df["created_datetime"].dt.isocalendar().week.astype(int)

    df["is_peak_hour"] = df["hour"].isin(peak_hours)
    df["is_weekend"]   = df["day_of_week"].isin([5, 6])

    # ── Vehicle risk group ─────────────────────────────────────────────────────
    # Heavy vehicles + autos cause more blockage than two-wheelers
    heavy = {"LGV", "HGV", "PRIVATE BUS", "VAN", "MINI BUS", "MAXI-CAB"}
    medium = {"CAR", "PASSENGER AUTO", "GOODS AUTO"}
    df["vehicle_risk"] = df["vehicle_type"].apply(
        lambda v: "heavy" if v in heavy else ("medium" if v in medium else "light")
    )

    return df
