"""
Stage 6 — Per-Station Enforcement Brief Generator

Produces a human-readable daily enforcement brief for every police station:

  • Top-N hotspot zones ranked by congestion impact
  • Recommended deployment window per zone
  • Dominant violation type and vehicle profile
  • Risk tier and action recommendation

Output: dict mapping police_station → list of zone dicts
"""

import pandas as pd
import numpy as np
from typing import Dict, List


ACTION_MAP = {
    "CRITICAL": "⛔ Deploy tow + challan team immediately. Do NOT leave unattended.",
    "HIGH":     "🚨 Priority challan deployment. Schedule 2× daily sweeps.",
    "MEDIUM":   "⚠️  Include in regular patrol route. Flag repeat offenders.",
    "LOW":      "ℹ️  Monitor. Add to monthly review.",
}


def generate_station_briefs(
    cluster_scores: pd.DataFrame,
    top_n: int = 5,
) -> Dict[str, List[dict]]:
    """
    Parameters
    ----------
    cluster_scores : enriched cluster DataFrame from scoring + timeslots stages
    top_n          : hotspots per station brief

    Returns
    -------
    dict { police_station: [ {zone_dict}, ... ] }
    """
    briefs: Dict[str, List[dict]] = {}

    for station, grp in cluster_scores.groupby("police_station"):
        top = grp.nsmallest(top_n, "enforcement_priority")
        zones = []
        for _, row in top.iterrows():
            # Build dominant violation string
            pcts = {
                "wrong/no parking": row.get("pct_wrong_park", 0) + row.get("pct_no_park", 0),
                "main road block":  row.get("pct_arterial", 0),
                "signal zone":      row.get("pct_signal", 0),
                "transit zone":     row.get("pct_transit", 0),
                "double parking":   row.get("pct_double", 0),
            }
            top_viol = max(pcts, key=pcts.get)

            zones.append({
                "priority":           int(row["enforcement_priority"]),
                "cluster_id":         int(row["cluster_id"]),
                "junction":           row.get("junction_name", "No Junction"),
                "lat":                round(float(row["centroid_lat"]), 5),
                "lon":                round(float(row["centroid_lon"]), 5),
                "violation_count":    int(row["violation_count"]),
                "severity_score":     round(float(row["severity_score"]), 0),
                "risk_tier":          str(row["risk_tier"]),
                "best_deploy_window": row.get("best_hour_window", "N/A"),
                "best_day":           row.get("best_day", "N/A"),
                "peak_pct":           round(float(row.get("peak_pct", 0)), 1),
                "main_road_pct":      round(float(row.get("main_road_pct", 0)), 1),
                "top_violation":      top_viol,
                "top_vehicle":        row.get("top_vehicle", "UNKNOWN"),
                "critical_count":     int(row.get("critical_count", 0)),
                "action":             ACTION_MAP.get(str(row["risk_tier"]), "Monitor."),
            })
        briefs[station] = zones

    return briefs


def brief_to_text(station: str, zones: List[dict]) -> str:
    """Convert a station brief to a printable text summary."""
    lines = [
        f"{'='*60}",
        f"  DAILY ENFORCEMENT BRIEF  |  {station.upper()}",
        f"{'='*60}",
        f"  Top {len(zones)} hotspots by congestion impact\n",
    ]
    for z in zones:
        lines += [
            f"  #{z['priority']}  {z['junction']}",
            f"     Coords       : {z['lat']}, {z['lon']}",
            f"     Violations   : {z['violation_count']:,}  |  Score: {z['severity_score']:,.0f}",
            f"     Risk tier    : {z['risk_tier']}",
            f"     Top offence  : {z['top_violation']}  ({z['main_road_pct']}% main road)",
            f"     Deploy window: {z['best_deploy_window']}  (peak: {z['peak_pct']}%)",
            f"     Best day     : {z['best_day']}  |  Top vehicle: {z['top_vehicle']}",
            f"     ACTION       : {z['action']}",
            "",
        ]
    return "\n".join(lines)
