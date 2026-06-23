"""
Stage 4 — Congestion Impact Scoring

The core model.  For every hotspot cluster we compute a multi-factor
Congestion Impact Score (CIS):

  CIS = V × W̄ × (1 + R_main) × (1 + R_peak) × V_risk

Where:
  V        = total violation count in the cluster
  W̄        = mean congestion weight across violations
  R_main   = fraction of violations tagged as main-road blockage  (0–1)
  R_peak   = fraction of violations during peak hours             (0–1)
  V_risk   = vehicle risk multiplier (heavy vehicles score higher)

Additionally each cluster receives:
  risk_tier      — CRITICAL / HIGH / MEDIUM / LOW (quartile-based)
  enforcement_priority — 1 (highest) … N rank
"""

import pandas as pd
import numpy as np


# Vehicle-risk multiplier per group
VEHICLE_RISK_MULT = {"heavy": 1.25, "medium": 1.10, "light": 1.00}
TEAM_SIZE = 4

def compute_congestion_scores(
    df: pd.DataFrame,
    cluster_meta: pd.DataFrame,
    available_officers: int = 50,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    df           : full violation DataFrame (must have cluster, congestion_weight,
                   is_peak_hour, vehicle_risk, violation_type columns)
    cluster_meta : output of build_hotspot_clusters()

    Returns
    -------
    cluster_scores DataFrame enriched with all scoring columns
    """
    clustered = df[df["cluster"] != -1].copy()

    agg = (
        clustered
        .groupby("cluster")
        .agg(
            mean_cw        =("congestion_weight", "mean"),
            sum_cw         =("congestion_weight", "sum"),
            main_road_frac =("violation_type",
                             lambda x: x.str.contains("MAIN ROAD", na=False).mean()),
            peak_frac      =("is_peak_hour", "mean"),
            weekend_frac   =("is_weekend",   "mean"),
            vehicle_risk_mult=("vehicle_risk",
                               lambda x: x.map(VEHICLE_RISK_MULT).mean()),
            # Violation type breakdown (%)
            pct_wrong_park =("primary_violation",
                             lambda x: (x == "wrong_park").mean() * 100),
            pct_no_park    =("primary_violation",
                             lambda x: (x == "no_park").mean() * 100),
            pct_arterial   =("primary_violation",
                             lambda x: (x == "arterial").mean() * 100),
            pct_signal     =("primary_violation",
                             lambda x: (x == "signal_zone").mean() * 100),
            pct_transit    =("primary_violation",
                             lambda x: (x == "transit_zone").mean() * 100),
            pct_double     =("primary_violation",
                             lambda x: (x == "double_park").mean() * 100),
            # Dominant vehicle type
            top_vehicle    =("vehicle_type",
                             lambda x: x.value_counts().index[0]),
            # Severity breakdown
            critical_count =("violation_severity",
                             lambda x: (x == "CRITICAL").sum()),
            high_count     =("violation_severity",
                             lambda x: (x == "HIGH").sum()),
        )
        .reset_index()
        .rename(columns={"cluster": "cluster_id"})
    )

    # ── Merge with cluster metadata ────────────────────────────────────────────
    scores = cluster_meta.merge(agg, on="cluster_id", how="left")

    # ── Core Congestion Impact Score ───────────────────────────────────────────
    scores["severity_score"] = (
        scores["violation_count"]
        * scores["mean_cw"]
        * (1 + scores["main_road_frac"])
        * (1 + scores["peak_frac"] * 0.5)        # peak boosts score by up to 50%
        * scores["vehicle_risk_mult"].fillna(1.0)
    ).round(1)
    
    p50 = scores["severity_score"].quantile(0.50)
    p75 = scores["severity_score"].quantile(0.75)
    p90 = scores["severity_score"].quantile(0.90)
    p99 = scores["severity_score"].quantile(0.99)
    # ── Risk tier (quartile cut on severity_score) ─────────────────────────────
    def assign_risk_tier(score):
        if score >= p99:
            return "CRITICAL"
        elif score >= p90:
            return "HIGH"
        elif score >= p75:
            return "MEDIUM"
        else:
            return "LOW"

    scores["risk_tier"] = scores["severity_score"].apply(assign_risk_tier)
    # ── Enforcement priority rank ──────────────────────────────────────────────
    scores = scores.sort_values("severity_score", ascending=False).reset_index(drop=True)
    scores["enforcement_priority"] = scores.index + 1
    total_severity = scores["severity_score"].sum()
    scores["city_risk_share"] = (
        scores["severity_score"]
        / scores["severity_score"].sum()
        * 100
    ).round(2)
    scores["officers_needed"] = (
        scores["severity_score"]
        / total_severity
        * available_officers
    ).round().astype(int)

    scores["officers_needed"] = (
        scores["officers_needed"]
        .clip(lower=1)
    )
    scores["expected_reduction_pct"] = (
        scores["officers_needed"]
        / scores["officers_needed"].max()
        * 30
    ).round(1)

    scores["deployment_teams"] = (
        scores["officers_needed"] // TEAM_SIZE
    )
    scores["deployment_teams"] = scores["deployment_teams"].clip(lower=1)
    # ── Recommended action ───────────────────────────────────────────────────
    ACTION_MAP = {
        "CRITICAL": "Deploy tow + challan team immediately",
        "HIGH":     "Priority challan deployment — 2× daily sweeps",
        "MEDIUM":   "Add to regular patrol route",
        "LOW":      "Monitor — monthly review",
    }
    scores["recommended_action"] = scores["risk_tier"].map(ACTION_MAP)

    # ── Readable percentages ───────────────────────────────────────────────────
    for col in ["main_road_frac", "peak_frac", "weekend_frac"]:
        scores[col.replace("_frac", "_pct")] = (scores[col] * 100).round(1)

    return scores
