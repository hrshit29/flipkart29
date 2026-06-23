"""
Stage 3 — Spatial Hotspot Clustering (DBSCAN)

Uses DBSCAN with haversine distance so cluster radius is in real-world metres,
not Euclidean degrees.  Returns:
  - df with a new `cluster` column (-1 = noise)
  - cluster_meta DataFrame (one row per cluster) with centroid & police station
"""

import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN


def build_hotspot_clusters(
    df: pd.DataFrame,
    radius_m: float = 75,
    min_samples: int = 10,
    earth_radius_km: float = 6371.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parameters
    ----------
    df          : cleaned violation DataFrame (must have latitude, longitude)
    radius_m    : neighbourhood radius in metres
    min_samples : minimum violations to seed a cluster
    earth_radius_km : mean Earth radius used for haversine

    Returns
    -------
    (df_with_cluster_col, cluster_meta_df)
    """
    df = df.copy()

    coords_rad = np.radians(df[["latitude", "longitude"]].values)
    eps_rad    = (radius_m / 1000.0) / earth_radius_km   # metres → km → radians

    db = DBSCAN(
        eps=eps_rad,
        min_samples=min_samples,
        algorithm="ball_tree",
        metric="haversine",
        n_jobs=-1,
    ).fit(coords_rad)

    df["cluster"] = db.labels_

    # ── Cluster metadata ───────────────────────────────────────────────────────
    clustered = df[df["cluster"] != -1]

    meta = (
        clustered
        .groupby("cluster")
        .agg(
            centroid_lat=("latitude",  "mean"),
            centroid_lon=("longitude", "mean"),
            violation_count=("id",     "count"),
            # Most common police station in this cluster
            police_station=("police_station", lambda x: x.value_counts().index[0]),
            # Most common junction name
            junction_name=("junction_name",
                           lambda x: x[x != "No Junction"].value_counts().index[0]
                           if (x != "No Junction").any() else "No Junction"),
        )
        .reset_index()
        .rename(columns={"cluster": "cluster_id"})
    )

    return df, meta
