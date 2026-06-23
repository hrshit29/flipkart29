"""
Stage 1 — Ingestion & Cleaning
Loads raw CSV, standardises types, filters unusable rows.
"""

import pandas as pd
import numpy as np


# Bounding box for Bengaluru (generous margin)
LAT_MIN, LAT_MAX = 12.70, 13.35
LON_MIN, LON_MAX = 77.35, 77.85


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)

    # ── Datetime ───────────────────────────────────────────────────────────────
    df["created_datetime"] = (
    pd.to_datetime(
        df["created_datetime"],
        errors="coerce",
        utc=True
    )
    .dt.tz_convert("Asia/Kolkata")
)

    # ── Coordinates ────────────────────────────────────────────────────────────
    df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    # Drop rows that are unusable for spatial analysis
    df = df.dropna(subset=["latitude", "longitude", "created_datetime"])

    # Drop coordinates outside Bengaluru bounding box
    in_bbox = (
        df["latitude"].between(LAT_MIN, LAT_MAX)
        & df["longitude"].between(LON_MIN, LON_MAX)
    )
    df = df[in_bbox].copy()

    # ── Violation type ─────────────────────────────────────────────────────────
    df["violation_type"] = df["violation_type"].fillna("UNKNOWN").str.upper()

    # ── Vehicle type ───────────────────────────────────────────────────────────
    df["vehicle_type"] = df["vehicle_type"].fillna("UNKNOWN").str.upper()

    # ── Police station ─────────────────────────────────────────────────────────
    df["police_station"] = df["police_station"].fillna("Unknown").str.strip()

    # ── Reset index ────────────────────────────────────────────────────────────
    df = df.reset_index(drop=True)
    return df
