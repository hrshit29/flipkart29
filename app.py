import os
import ast
from flask import Flask, jsonify, send_file
from src.ingestion import load_and_clean

app = Flask(__name__)

DATA_PATH = os.getenv("DATA_PATH", "data/jan_to_may_police_violation_anonymized791b166.csv")

@app.route("/")
def index():
    return send_file("traffiz.html")

@app.route("/api/data")
def api_data():
    # Load and clean data
    df = load_and_clean(DATA_PATH)
    
    # Sample 500 rows to avoid crashing the browser rendering
    df = df.sample(min(500, len(df)), random_state=42)
    
    # Format: [lat, lng, vehicleType, violationTypes|separated, policeStation, datetime, validationStatus]
    records = []
    for _, row in df.iterrows():
        vt_raw = str(row["violation_type"])
        vtype_str = vt_raw
        if vt_raw.startswith("["):
            try:
                # Some are double-quoted inside string like '["WRONG PARKING"]'
                # Safe eval
                vtypes = ast.literal_eval(vt_raw)
                if isinstance(vtypes, list):
                    vtype_str = "|".join(vtypes)
            except Exception:
                pass
        
        date_str = str(row["created_datetime"])[:16]
        if ' ' in date_str:
            date_str = date_str.replace(' ', 'T')

        record = [
            row["latitude"],
            row["longitude"],
            row["vehicle_type"],
            vtype_str,
            row["police_station"],
            date_str,
            "approved" if row.get("validation_status", "") == "approved" else ("rejected" if row.get("validation_status", "") == "rejected" else "pending")
        ]
        records.append(record)
        
    return jsonify(records)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
