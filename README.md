# Parking Congestion Intelligence
### Flipkart Hackathon — AI-driven Illegal Parking Hotspot Detection

> **Problem:** On-street illegal parking near commercial areas, metro stations and events
> choke carriageways with no data-driven enforcement targeting.
>
> **Solution:** AI pipeline that detects hotspots, scores their congestion impact, and
> produces daily enforcement briefs for each of the 54 police stations in Bengaluru.

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place raw CSV in data/
cp your_violations.csv data/jan_to_may_police_violation_anonymized791b166.csv

# 3. Run the full pipeline
python pipeline.py

# 4. (Optional) Generate charts and sample forecast
python demo.py
```

Outputs land in `outputs/`.

---

## Dataset

| Field | Value |
|-------|-------|
| Source | Bengaluru Traffic Police challan system |
| Period | Nov 2023 – Apr 2024 |
| Records | 298,445 parking violations |
| Columns | 24 (id, lat/lon, vehicle type, violation type, datetime, police station, …) |

---

## Pipeline architecture

```
Raw CSV
  │
  ▼
[1] Ingestion & Cleaning       src/ingestion.py
    • Parse datetimes (UTC)
    • Drop nulls & out-of-bbox coords
    • Normalise strings
  │
  ▼
[2] Feature Engineering        src/features.py
    • congestion_weight   (1–24, rule-based)
    • is_peak_hour        (8-11am, 5-9pm)
    • vehicle_risk        (light / medium / heavy)
    • primary_violation   (simplified category)
  │
  ▼
[3] DBSCAN Spatial Clustering  src/clustering.py
    • radius  = 50 m (haversine)
    • min pts = 10 violations
    • Result  = 908 hotspot clusters
  │
  ▼
[4] Congestion Impact Scoring  src/scoring.py
    • CIS = V × W̄ × (1 + R_main) × (1 + R_peak×0.5) × V_risk
    • Risk tiers: CRITICAL / HIGH / MEDIUM / LOW (quartile)
    • Global priority rank 1…908
  │
  ▼
[5] Enforcement Windows        src/timeslots.py
    • Best 2-hour deploy window per cluster
    • Best day-of-week
    • Hourly profile (JSON)
  │
  ▼
[6] Station Briefs             src/enforcement.py
    • Top-5 hotspots per police station
    • Human-readable action recommendation
  │
  ▼
[OUT] Export                   src/export.py
    • hotspot_clusters_ranked.csv
    • station_briefs.csv
    • station_briefs_text/<station>.txt  (54 files)
    • pipeline_summary.txt
```

---

## Congestion Impact Score formula

```
CIS = V × W̄ × (1 + R_main) × (1 + R_peak × 0.5) × V_risk

V        Total violation count in cluster
W̄        Mean congestion weight (see table below)
R_main   Fraction of violations on main roads          (0–1)
R_peak   Fraction during peak hours (8-11am, 5-9pm)   (0–1)
V_risk   Vehicle risk multiplier (heavy=1.25, medium=1.10, light=1.00)
```

### Congestion weight table

| Violation type | Weight |
|----------------|--------|
| Traffic light / zebra crossing | +3 |
| Parking on main road | +3 |
| Near bus stop / school / hospital | +2 |
| Double parking | +2 |
| Parking on footpath | +1 |
| Wrong parking | +1 |
| No parking | +1 |

---

## Key findings

| Metric | Value |
|--------|-------|
| Total violations | 298,445 |
| Hotspot clusters (50 m) | 908 |
| CRITICAL-tier clusters | 227 |
| Highest-priority zone | KR Market Junction (score 79,547) |
| Main-road blockage violations | 23,943 (8%) |
| Peak-hour violations | 57,895 (19.4%) |
| Top police station | Upparpet (34,468 violations) |
| Top vehicle type | Scooter (32%) |

---

## Extension: surge forecasting  (`src/forecasting.py`)

```python
from src.forecasting import simple_hourly_forecast

# Predict next 6 hours for the top cluster
forecast = simple_hourly_forecast(df, cluster_id=2, hours=6)
print(forecast)
# timestamp | predicted_violations | lower_95 | upper_95 | risk_flag
```

A SARIMA(1,0,1)(1,0,1,24) model is also available when `statsmodels` is installed
(`fit_cluster_forecast` + `predict_next_hours`). This enables proactive patrol
deployment 6 hours before predicted surge windows.

---

## Output files

### `hotspot_clusters_ranked.csv`
One row per cluster, sorted by `enforcement_priority`.  
Key columns: `enforcement_priority`, `cluster_id`, `police_station`, `junction_name`,
`centroid_lat`, `centroid_lon`, `violation_count`, `severity_score`, `risk_tier`,
`best_hour_window`, `best_day`.

### `station_briefs.csv`
Long-format table: one row per (station, hotspot) pair. Easy to feed into a
dashboard or push notification system.

### `station_briefs_text/<station>.txt`
Print-ready daily brief per police station. Can be SMS/WhatsApp-dispatched each morning.

---

## Tech stack

| Component | Library |
|-----------|---------|
| Data processing | pandas, numpy |
| Spatial clustering | scikit-learn (DBSCAN, haversine) |
| Time-series forecast | statsmodels SARIMA + fallback heuristic |
| Visualisation | matplotlib |
| Interactive maps | folium (optional) |

---

## Project structure

```
parking_intelligence/
├── pipeline.py          # Main orchestrator — run this
├── demo.py              # Chart generation + sample brief
├── requirements.txt
├── README.md
├── data/
│   └── violations.csv
├── outputs/
│   ├── hotspot_clusters_ranked.csv
│   ├── station_briefs.csv
│   ├── pipeline_summary.txt
│   └── station_briefs_text/
│       ├── Upparpet.txt
│       ├── Shivajinagar.txt
│       └── ...
└── src/
    ├── ingestion.py
    ├── features.py
    ├── clustering.py
    ├── scoring.py
    ├── timeslots.py
    ├── enforcement.py
    ├── forecasting.py
    └── export.py
```
