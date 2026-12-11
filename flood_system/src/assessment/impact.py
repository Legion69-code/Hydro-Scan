"""
Phase 5 — Impact Assessment Engine
Takes overlay results and generates:
- Severity scoring per land cover category
- Risk level classification (Low / Medium / High / Critical)
- Summary statistics for reports and alerts
- JSON event record for database storage
"""

import os
import json
import yaml
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import logging

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Severity weights per land cover class (higher = more critical impact)
SEVERITY_WEIGHTS = {
    "Urban":       5,   # Highest — human life and infrastructure
    "Agriculture": 4,   # Food security
    "Forest":      3,   # Environment / carbon
    "Water":       1,   # Already water, low additional impact
    "Barren":      1,
    "Unknown":     0,
}

# Flood percentage thresholds for risk classification
RISK_THRESHOLDS = {
    "Critical": 50,
    "High":     25,
    "Medium":   10,
    "Low":       0,
}


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


# ─── Severity scoring ──────────────────────────────────────────────────────────

def compute_severity_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add severity_score and risk_level columns to the overlay DataFrame.
    severity_score = flood_pct × weight (normalised 0–100)
    """
    df = df.copy()
    df["weight"] = df["class_name"].map(SEVERITY_WEIGHTS).fillna(0)
    df["severity_score"] = (df["flood_pct"] * df["weight"]).round(2)

    # Normalise score to 0–100
    max_score = df["severity_score"].max()
    df["severity_score_norm"] = (
        (df["severity_score"] / max_score * 100).round(1)
        if max_score > 0 else 0
    )

    # Risk level
    def classify_risk(pct):
        for level, threshold in RISK_THRESHOLDS.items():
            if pct >= threshold:
                return level
        return "Low"

    df["risk_level"] = df["flood_pct"].apply(classify_risk)
    return df


# ─── Overall event assessment ──────────────────────────────────────────────────

def assess_event(df: pd.DataFrame, event_id: str, event_date: str = None,
                  land_cover_source: str = None) -> dict:
    """
    Produce a structured event assessment dict from overlay stats.

    land_cover_source: "real_local" | "real_cached" | "real_stream" |
    "synthetic_estimate" | None. Passed through from run_overlay_pipeline()
    so downstream consumers (PDF report, dashboard, alerts) can flag results
    that used a fabricated land cover fallback instead of real ESA
    WorldCover data.
    """
    df = compute_severity_score(df)

    # Exclude permanent water bodies from flooded-land totals, risk %, and most-affected class
    land_df = df[df["class_name"] != "Water"]
    water_df = df[df["class_name"] == "Water"]
    permanent_water_km2 = round(float(water_df["total_km2"].sum()), 2) if not water_df.empty else 0.0

    if land_df.empty:
        land_df = df

    total_flood_km2 = round(float(land_df["flooded_km2"].sum()), 2)
    total_area_km2  = round(float(land_df["total_km2"].sum()), 2)
    overall_pct     = round(total_flood_km2 / total_area_km2 * 100, 2) if total_area_km2 else 0

    # Most affected land category (never permanent Water)
    most_affected = land_df[land_df["flooded_km2"] == land_df["flooded_km2"].max()].iloc[0]

    # Overall risk level
    if overall_pct >= 50:
        overall_risk = "Critical"
    elif overall_pct >= 25:
        overall_risk = "High"
    elif overall_pct >= 10:
        overall_risk = "Medium"
    else:
        overall_risk = "Low"

    assessment = {
        "event_id":            event_id,
        "event_date":          event_date or datetime.now().strftime("%Y-%m-%d"),
        "assessment_time":     datetime.now().isoformat(),
        "overall_risk":        overall_risk,
        "total_flood_km2":     total_flood_km2,
        "total_area_km2":      total_area_km2,
        "permanent_water_km2": permanent_water_km2,
        "permanent_water_excluded": True,
        "overall_flood_pct":   overall_pct,
        "most_affected_class": most_affected["class_name"],
        "most_affected_km2":   float(most_affected["flooded_km2"]),
        "category_breakdown":  df[[
            "class_name", "total_km2", "flooded_km2",
            "flood_pct", "risk_level", "severity_score_norm"
        ]].to_dict(orient="records"),
        "alert_required":      overall_risk in ("High", "Critical"),
        "land_cover_source":   land_cover_source,
        "land_cover_is_synthetic": land_cover_source == "synthetic_estimate",
    }

    log.info(f"\n{'='*50}")
    log.info(f"Event: {event_id}  |  Risk: {overall_risk}")
    log.info(f"Total flooded: {total_flood_km2} km² ({overall_pct}% of AOI)")
    log.info(f"Most affected: {most_affected['class_name']} ({most_affected['flooded_km2']} km²)")
    log.info(f"Alert required: {assessment['alert_required']}")
    if assessment["land_cover_is_synthetic"]:
        log.warning("⚠️  This assessment used a SYNTHETIC land cover estimate, not real ESA WorldCover data.")
    log.info(f"{'='*50}")

    return assessment


# ─── Save assessment ───────────────────────────────────────────────────────────

def save_assessment(assessment: dict, output_dir: str) -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    event_id  = assessment["event_id"]
    json_path = os.path.join(output_dir, f"{event_id}_assessment.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(assessment, f, indent=2)
    log.info(f"Assessment saved → {json_path}")
    return json_path


# ─── Database storage helper ───────────────────────────────────────────────────

def store_to_database(assessment: dict, config_path: str = "config.yaml") -> bool:
    """
    Insert flood event assessment into PostgreSQL (PostGIS) database.
    Table: flood_events (event_id, event_date, risk_level, flood_km2, geom, details)
    """
    try:
        import psycopg2
        import json

        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        db = cfg["database"]

        conn = psycopg2.connect(
            host=db["host"], port=db["port"],
            dbname=db["name"], user=db["user"], password=db["password"]
        )
        cur = conn.cursor()

        # Create table if not exists
        cur.execute("""
            CREATE TABLE IF NOT EXISTS flood_events (
                id              SERIAL PRIMARY KEY,
                event_id        VARCHAR(64) UNIQUE,
                event_date      DATE,
                assessment_time TIMESTAMP,
                overall_risk    VARCHAR(16),
                total_flood_km2 FLOAT,
                total_area_km2  FLOAT,
                flood_pct       FLOAT,
                most_affected   VARCHAR(64),
                alert_required  BOOLEAN,
                details         JSONB
            );
        """)

        cur.execute("""
            INSERT INTO flood_events
              (event_id, event_date, assessment_time, overall_risk,
               total_flood_km2, total_area_km2, flood_pct,
               most_affected, alert_required, details)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (event_id) DO UPDATE SET
              assessment_time = EXCLUDED.assessment_time,
              overall_risk    = EXCLUDED.overall_risk,
              total_flood_km2 = EXCLUDED.total_flood_km2,
              flood_pct       = EXCLUDED.flood_pct,
              alert_required  = EXCLUDED.alert_required,
              details         = EXCLUDED.details;
        """, (
            assessment["event_id"],
            assessment["event_date"],
            assessment["assessment_time"],
            assessment["overall_risk"],
            assessment["total_flood_km2"],
            assessment["total_area_km2"],
            assessment["overall_flood_pct"],
            assessment["most_affected_class"],
            assessment["alert_required"],
            json.dumps(assessment),
        ))

        conn.commit()
        cur.close()
        conn.close()
        log.info("Assessment stored in PostgreSQL database.")
        return True

    except Exception as e:
        log.warning(f"Database storage skipped: {e}")
        return False


# ─── Alert trigger ─────────────────────────────────────────────────────────────

def trigger_alert(assessment: dict) -> str:
    """
    Build an alert message string.
    (SMS/email sending is handled by Phase 7 report generator.)
    """
    risk  = assessment["overall_risk"]
    flood = assessment["total_flood_km2"]
    pct   = assessment["overall_flood_pct"]
    most  = assessment["most_affected_class"]
    date  = assessment["event_date"]

    emoji = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}.get(risk, "⚪")

    message = (
        f"{emoji} FLOOD ALERT [{risk.upper()}] — {date}\n"
        f"Flooded area: {flood} km² ({pct}% of region)\n"
        f"Most affected: {most}\n"
        f"Event ID: {assessment['event_id']}\n"
        f"Immediate response required: {'YES' if assessment['alert_required'] else 'NO'}"
    )
    if assessment.get("land_cover_is_synthetic"):
        message += (
            "\n⚠️  NOTE: land cover for this event is a SYNTHETIC ESTIMATE "
            "(real ESA WorldCover data was unavailable) — treat category "
            "breakdown as indicative only, not verified."
        )
    log.info(f"\n{message}")
    return message


# ─── Main pipeline ─────────────────────────────────────────────────────────────

def run_assessment_pipeline(
    impact_csv_path: str,
    output_dir: str,
    event_id: str = "event_001",
    event_date: str = None,
    config_path: str = "config.yaml",
    store_db: bool = False,
    land_cover_source: str = None,
) -> dict:
    df         = pd.read_csv(impact_csv_path)
    assessment = assess_event(df, event_id, event_date, land_cover_source=land_cover_source)
    save_assessment(assessment, output_dir)

    if assessment["alert_required"]:
        alert_msg = trigger_alert(assessment)
        alert_path = os.path.join(output_dir, f"{event_id}_alert.txt")
        with open(alert_path, "w", encoding="utf-8") as f:
            f.write(alert_msg)
        log.info(f"Alert saved → {alert_path}")

    if store_db:
        store_to_database(assessment, config_path)

    return assessment


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",        required=True, help="Impact stats CSV from overlay")
    parser.add_argument("--output",     default="outputs/assessment")
    parser.add_argument("--event_id",   default="event_001")
    parser.add_argument("--event_date", default=None)
    parser.add_argument("--store_db",   action="store_true")
    parser.add_argument("--config",     default="config.yaml")
    args = parser.parse_args()

    result = run_assessment_pipeline(
        args.csv, args.output,
        args.event_id, args.event_date,
        args.config, args.store_db
    )
    print(f"\nRisk Level: {result['overall_risk']}")
    print(f"Alert Required: {result['alert_required']}")
