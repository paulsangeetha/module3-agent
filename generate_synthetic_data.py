from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from typing import Any

from storage import SurveillanceStore
from surveillance import DiseaseSurveillanceEngine


DISTRICTS = {
    "Tamil Nadu": [
        "Ariyalur",
        "Chengalpattu",
        "Chennai",
        "Coimbatore",
        "Dharmapuri",
        "Dindigul",
        "Erode",
        "Krishnagiri",
        "Madurai",
        "Nilgiris",
        "Salem",
        "Thanjavur",
        "Tirunelveli",
        "Tiruvallur",
        "Vellore",
    ],
    "Karnataka": [
        "Bagalkot",
        "Bengaluru Rural",
        "Bengaluru Urban",
        "Chamarajanagar",
        "Chikkamagaluru",
        "Dakshina Kannada",
        "Kodagu",
        "Mysuru",
        "Shivamogga",
        "Tumakuru",
        "Udupi",
        "Uttara Kannada",
    ],
}

NOTE_TEMPLATES = {
    "normal": [
        "Routine ASHA field visit completed; no unusual cluster reported.",
        "PHC staff report expected seasonal symptoms only.",
        "No unusual increase reported by village health volunteers.",
    ],
    "dengue": [
        "ASHA workers report fever cluster and platelet drop in two villages.",
        "Fever cluster near stagnant water areas with platelet drop mentioned.",
    ],
    "diarrhoea": [
        "Village notes mention drinking water contamination near a pipeline and many cases of vomiting.",
        "Multiple households report diarrhoea and vomiting after suspected water contamination.",
    ],
    "malaria": [
        "Field notes mention fever with chills in forest-adjacent hamlets.",
        "ASHA reports fever and shivering among workers returning from forest belt villages.",
    ],
    "respiratory": [
        "PHC notes mention cough cluster after local flooding.",
        "Respiratory complaints increased with cough reported in several streets.",
    ],
}


def generate_record(index: int, rng: random.Random) -> dict[str, Any]:
    state = rng.choice(list(DISTRICTS))
    district = rng.choice(DISTRICTS[state])
    week_number = 1 + (index % 52)
    week = f"2026-{week_number:02d}"
    outbreak_type = rng.choices(
        ["normal", "dengue", "diarrhoea", "malaria", "respiratory"],
        weights=[58, 14, 12, 8, 8],
        k=1,
    )[0]

    baseline = {
        "fever": rng.randint(80, 280),
        "diarrhoea": rng.randint(25, 120),
        "respiratory": rng.randint(35, 170),
    }
    symptoms = {
        "fever": scaled_count(baseline["fever"], rng, 0.82, 1.18),
        "diarrhoea": scaled_count(baseline["diarrhoea"], rng, 0.80, 1.16),
        "respiratory": scaled_count(baseline["respiratory"], rng, 0.78, 1.20),
        "rash": rng.randint(0, 25),
        "jaundice": rng.randint(0, 12),
        "vomiting": rng.randint(0, 40),
    }
    labs = {"dengue": 0, "malaria": 0, "cholera": 0, "typhoid": 0, "covid": 0}

    if outbreak_type == "dengue":
        symptoms["fever"] = scaled_count(baseline["fever"], rng, 1.45, 2.25)
        symptoms["vomiting"] = rng.randint(15, 65)
        labs["dengue"] = rng.randint(1, 8)
    elif outbreak_type == "diarrhoea":
        symptoms["diarrhoea"] = scaled_count(baseline["diarrhoea"], rng, 1.45, 2.60)
        symptoms["vomiting"] = rng.randint(40, 190)
        labs["cholera"] = rng.choice([0, 0, 1, 2, 3])
    elif outbreak_type == "malaria":
        symptoms["fever"] = scaled_count(baseline["fever"], rng, 1.25, 2.10)
        labs["malaria"] = rng.randint(1, 6)
    elif outbreak_type == "respiratory":
        symptoms["respiratory"] = scaled_count(baseline["respiratory"], rng, 1.35, 2.20)
        labs["covid"] = rng.choice([0, 0, 1, 2])

    total_opd_visits = rng.randint(1800, 9200)
    return {
        "week": week,
        "district": district,
        "state": state,
        "total_opd_visits": total_opd_visits,
        "symptom_clusters": symptoms,
        "lab_confirmed": labs,
        "asha_field_notes": rng.choice(NOTE_TEMPLATES[outbreak_type]),
        "baseline_same_week_avg_3yr": baseline,
        "synthetic": True,
        "synthetic_case_type": outbreak_type,
    }


def scaled_count(base: int, rng: random.Random, low: float, high: float) -> int:
    return max(0, int(round(base * rng.uniform(low, high))))


def chunks(records: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [records[index : index + size] for index in range(0, len(records), size)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic Aarogya surveillance data")
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260514)
    parser.add_argument("--session-prefix", default="synthetic")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    records = [generate_record(index, rng) for index in range(args.count)]
    engine = DiseaseSurveillanceEngine(store=SurveillanceStore())
    generated_at = datetime.now(timezone.utc)

    total_alerts = 0
    total_critical = 0
    run_ids: list[int] = []
    for batch_number, batch in enumerate(chunks(records, args.batch_size), start=1):
        output = engine.process_weekly_data(
            batch,
            current_week=None,
            dho_language="english",
            session_id=f"{args.session_prefix}-{batch_number:03d}",
            generated_at=generated_at,
            use_sarvam=False,
        )
        run_ids.append(output["database"]["run_id"])
        alerts = [item for item in output["results"] if item.get("alert")]
        total_alerts += len(alerts)
        total_critical += sum(
            1 for item in alerts if item["alert"]["alert_level"] == "CRITICAL"
        )

    counts = engine.store.counts() if engine.store else {}
    print(f"Generated synthetic records: {len(records)}")
    print(f"Stored runs created: {len(run_ids)}")
    print(f"New alerts generated: {total_alerts}")
    print(f"New critical alerts: {total_critical}")
    print(f"Database counts: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
