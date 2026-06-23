"""
Export — saves all pipeline outputs to the output directory.

Files created:
  hotspot_clusters_ranked.csv   — all clusters with scores, sortable by priority
  station_briefs.csv            — long-format per-station zone table
  station_briefs_text/          — one .txt file per police station
  pipeline_summary.txt          — high-level KPIs
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List

from src.enforcement import brief_to_text


def export_all(
    cluster_scores: pd.DataFrame,
    station_briefs: Dict[str, List[dict]],
    df_raw: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir = Path(output_dir)

    # ── 1. Ranked hotspot CSV ──────────────────────────────────────────────────
    keep_cols = [
        "enforcement_priority", "cluster_id", "police_station", "junction_name",
        "centroid_lat", "centroid_lon", "violation_count", "severity_score",
        "risk_tier", "mean_cw", "main_road_pct", "peak_pct", "weekend_pct",
        "best_hour_window", "best_day", "peak_window_count",
        "pct_wrong_park", "pct_no_park", "pct_arterial",
        "pct_signal", "pct_transit", "pct_double",
        "top_vehicle", "officers_needed", "city_risk_share",
"deployment_teams",
"expected_reduction_pct",
"recommended_action","critical_count", "high_count",
    ]
    avail = [c for c in keep_cols if c in cluster_scores.columns]
    cluster_scores[avail].to_csv(
        output_dir / "hotspot_clusters_ranked.csv", index=False
    )

    # ── 2. Station briefs CSV ──────────────────────────────────────────────────
    rows = []
    for station, zones in station_briefs.items():
        for z in zones:
            rows.append({"police_station": station, **z})
    pd.DataFrame(rows).to_csv(output_dir / "station_briefs.csv", index=False)

    # ── 3. Per-station text briefs ─────────────────────────────────────────────
    txt_dir = output_dir / "station_briefs_text"
    txt_dir.mkdir(exist_ok=True)
    for station, zones in station_briefs.items():
        fname = station.replace(" ", "_").replace("/", "-") + ".txt"
        (txt_dir / fname).write_text(brief_to_text(station, zones))

    # ── 4. Summary report ─────────────────────────────────────────────────────
    n_critical = (cluster_scores["risk_tier"] == "CRITICAL").sum()
    n_high     = (cluster_scores["risk_tier"] == "HIGH").sum()
    top5       = cluster_scores.head(5)

    summary = [
        "PARKING CONGESTION INTELLIGENCE — PIPELINE SUMMARY",
        "=" * 52,
        f"Total violations analysed  : {len(df_raw):,}",
        f"Hotspot clusters found     : {len(cluster_scores):,}",
        f"  CRITICAL tier            : {n_critical}",
        f"  HIGH tier                : {n_high}",
        f"Police stations covered    : {cluster_scores['police_station'].nunique()}",
        "",
        "TOP 5 HIGHEST-PRIORITY HOTSPOTS",
        "-" * 36,
    ]
    for _, r in top5.iterrows():
        summary.append(
            f"  #{int(r['enforcement_priority'])}  {r['junction_name']}  "
            f"[{r['police_station']}]  score={r['severity_score']:,.0f}  "
            f"tier={r['risk_tier']}"
        )
    summary += [
        "",
        "Outputs",
        "  hotspot_clusters_ranked.csv",
        "  station_briefs.csv",
        "  station_briefs_text/<station>.txt",
    ]
    (output_dir / "pipeline_summary.txt").write_text("\n".join(summary))

    print("      hotspot_clusters_ranked.csv")
    print("      station_briefs.csv")
    print(f"      station_briefs_text/  ({len(station_briefs)} files)")
    print("      pipeline_summary.txt")
