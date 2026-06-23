"""
Parking Congestion Intelligence Pipeline
Flipkart Hackathon — AI-driven parking enforcement prioritization

Pipeline stages:
  1. Ingest & clean raw violation CSV
  2. Feature engineering (congestion weight, temporal features)
  3. DBSCAN hotspot clustering (spatial)
  4. Congestion Impact Scoring per cluster
  5. Time-slot enforcement windows (peak analysis)
  6. Daily enforcement brief per police station
  7. Export: ranked hotspot CSV + station briefs + summary report
"""

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path

from src.ingestion    import load_and_clean
from src.features     import engineer_features
from src.clustering   import build_hotspot_clusters
from src.scoring      import compute_congestion_scores
from src.timeslots    import compute_enforcement_windows
from src.enforcement  import generate_station_briefs
from src.export       import export_all

DATA_PATH   = os.getenv("DATA_PATH", "data/jan_to_may_police_violation_anonymized791b166.csv")
OUTPUT_DIR  = Path(os.getenv("OUTPUT_DIR", "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Clustering config ──────────────────────────────────────────────────────────
DBSCAN_RADIUS_METERS = 50      # spatial radius for one "hotspot cluster"
DBSCAN_MIN_SAMPLES   = 10      # minimum violations to form a cluster
EARTH_RADIUS_KM      = 6371.0

# ── Scoring config ─────────────────────────────────────────────────────────────
PEAK_HOURS = list(range(8, 12)) + list(range(17, 22))   # 8-11am, 5-9pm


def run():
    print("=" * 60)
    print("  Parking Congestion Intelligence Pipeline")
    print("=" * 60)

    # Stage 1 — ingest
    print("\n[1/6] Loading & cleaning data ...")
    df = load_and_clean(DATA_PATH)
    print(f"      {len(df):,} violations loaded")

    # Stage 2 — features
    print("\n[2/6] Engineering features ...")
    df = engineer_features(df, PEAK_HOURS)
    print(f"      Congestion weight range: {df['congestion_weight'].min()}–{df['congestion_weight'].max()}")

    # Stage 3 — clustering
    print("\n[3/6] Building hotspot clusters (DBSCAN) ...")
    df, cluster_meta = build_hotspot_clusters(
        df,
        radius_m=DBSCAN_RADIUS_METERS,
        min_samples=DBSCAN_MIN_SAMPLES,
        earth_radius_km=EARTH_RADIUS_KM,
    )
    n_clusters = cluster_meta["cluster_id"].nunique()
    print(f"      {n_clusters} clusters found  |  "
          f"{(df['cluster'] == -1).sum():,} noise points discarded")

    # Stage 4 — scoring
    print("\n[4/6] Computing congestion impact scores ...")
    available_officers = int(os.getenv("AVAILABLE_OFFICERS", "50"))
    print(f"      Officers available: {available_officers}  "
          f"(override via AVAILABLE_OFFICERS env var)")
    cluster_scores = compute_congestion_scores(
        df,
        cluster_meta,
        available_officers=available_officers,
    )
    print(f"      Top severity: {cluster_scores['severity_score'].max():,.0f}  "
          f"(cluster {cluster_scores.iloc[0]['cluster_id']})")

    # Stage 5 — time slots
    print("\n[5/6] Computing enforcement windows ...")
    cluster_scores = compute_enforcement_windows(df, cluster_scores, PEAK_HOURS)

    # Stage 6 — station briefs
    print("\n[6/6] Generating per-station enforcement briefs ...")
    station_briefs = generate_station_briefs(cluster_scores, top_n=5)
    print(f"      Briefs generated for {len(station_briefs)} police stations")

    # Export
    print("\n[OUT] Exporting results ...")
    export_all(cluster_scores, station_briefs, df, OUTPUT_DIR)
    print(f"      Results saved to → {OUTPUT_DIR.resolve()}/")
    print("\n✓ Pipeline complete.")
    return cluster_scores, station_briefs


if __name__ == "__main__":
    run()
