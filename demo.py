"""
Hackathon Demo — Quick exploration script
Run this to reproduce all charts used in the presentation.
"""

import sys
sys.path.insert(0, ".")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.ingestion   import load_and_clean
from src.features    import engineer_features
from src.clustering  import build_hotspot_clusters
from src.scoring     import compute_congestion_scores
from src.timeslots   import compute_enforcement_windows
from src.enforcement import generate_station_briefs, brief_to_text
from src.forecasting import simple_hourly_forecast

PEAK_HOURS = list(range(8, 12)) + list(range(17, 22))
DATA_PATH  = "data/jan_to_may_police_violation_anonymized791b166.csv"

print("Loading data ...")
df = load_and_clean(DATA_PATH)
df = engineer_features(df, PEAK_HOURS)

print("Clustering ...")
df, meta = build_hotspot_clusters(df, radius_m=50, min_samples=10)
scores   = compute_congestion_scores(df, meta)
scores   = compute_enforcement_windows(df, scores, PEAK_HOURS)
briefs   = generate_station_briefs(scores, top_n=5)

# ── Chart 1: Top 10 hotspots ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
top10 = scores.head(10)
colors = {"CRITICAL": "#E24B4A", "HIGH": "#EF9F27", "MEDIUM": "#378ADD", "LOW": "#639922"}
bar_colors = [colors.get(str(t), "#888") for t in top10["risk_tier"]]

ax.barh(
    top10["junction_name"].fillna("Unknown").str[:35],
    top10["severity_score"],
    color=bar_colors,
)
ax.set_xlabel("Congestion Impact Score")
ax.set_title("Top 10 Parking Congestion Hotspots — Bengaluru")
ax.invert_yaxis()
patches = [mpatches.Patch(color=v, label=k) for k, v in colors.items()]
ax.legend(handles=patches, loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/chart_top10_hotspots.png", dpi=150)
print("Saved chart_top10_hotspots.png")

# ── Chart 2: Hourly violation pattern ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
hourly  = df.groupby("hour").size()
peak_mask = hourly.index.isin(PEAK_HOURS)
ax.bar(hourly.index[~peak_mask], hourly[~peak_mask], color="#B5D4F4", label="Off-peak")
ax.bar(hourly.index[peak_mask],  hourly[peak_mask],  color="#185FA5", label="Peak hours")
ax.set_xlabel("Hour of day")
ax.set_ylabel("Violations")
ax.set_title("Violations by Hour of Day")
ax.set_xticks(range(24))
ax.legend()
plt.tight_layout()
plt.savefig("outputs/chart_hourly.png", dpi=150)
print("Saved chart_hourly.png")

# ── Chart 3: Violation type breakdown ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
vt = {
    "Wrong parking":  164977,
    "No parking":     139050,
    "Main road":       23943,
    "Footpath":         3757,
    "Bus/school":       2403,
    "Double park":      2037,
    "Signal zone":       525,
}
bar_c = ["#B5D4F4","#B5D4F4","#F09595","#FAC775","#FAC775","#F0997B","#E24B4A"]
ax.barh(list(vt.keys()), list(vt.values()), color=bar_c)
ax.set_xlabel("Violation count")
ax.set_title("Violation Type Distribution")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("outputs/chart_violation_types.png", dpi=150)
print("Saved chart_violation_types.png")

# ── Chart 4: Spatial scatter ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 8))
sample = df[df["cluster"] != -1].sample(min(5000, len(df)), random_state=42)
sc = ax.scatter(
    sample["longitude"], sample["latitude"],
    c=sample["congestion_weight"],
    cmap="YlOrRd", s=2, alpha=0.5,
)
ax.scatter(
    scores.head(10)["centroid_lon"],
    scores.head(10)["centroid_lat"],
    s=120, marker="*", color="#185FA5", zorder=5, label="Top-10 hotspot"
)
plt.colorbar(sc, ax=ax, label="Congestion weight")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("Parking Violation Spatial Density — Bengaluru")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/chart_spatial.png", dpi=150)
print("Saved chart_spatial.png")

# ── Print sample station brief ────────────────────────────────────────────────
sample_station = list(briefs.keys())[0]
print("\n" + brief_to_text(sample_station, briefs[sample_station]))

# ── Forecast example ──────────────────────────────────────────────────────────
top_cluster = int(scores.iloc[0]["cluster_id"])
print(f"\n6-hour surge forecast for top cluster #{top_cluster}:")
forecast = simple_hourly_forecast(df, cluster_id=top_cluster, hours=6)
print(forecast.to_string(index=False))
