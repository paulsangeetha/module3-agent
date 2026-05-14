from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ml_classifier import MODEL_PATH
from ml_classifier import OutbreakMLClassifier
from ml_classifier import evaluate
from storage import SurveillanceStore


def load_synthetic_records(store: SurveillanceStore) -> list[dict]:
    with store.connect() as connection:
        rows = connection.execute(
            """
            SELECT raw_json
            FROM weekly_health_records
            WHERE raw_json LIKE '%"synthetic": true%'
              AND raw_json LIKE '%"synthetic_case_type"%'
            """
        ).fetchall()
    return [json.loads(row["raw_json"]) for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the Aarogya outbreak ML classifier")
    parser.add_argument("--db", default="aarogya_surveillance.db")
    parser.add_argument("--output", default=str(MODEL_PATH))
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260514)
    args = parser.parse_args()

    records = load_synthetic_records(SurveillanceStore(args.db))
    if len(records) < 50:
        raise SystemExit("Need at least 50 synthetic records in SQLite before training.")

    rng = random.Random(args.seed)
    rng.shuffle(records)
    split_index = max(1, int(len(records) * (1 - args.test_ratio)))
    train_records = records[:split_index]
    test_records = records[split_index:]

    classifier = OutbreakMLClassifier.train(train_records)
    metrics = evaluate(test_records, classifier)
    classifier.model["evaluation"] = metrics
    classifier.save(Path(args.output))

    print(f"Training records: {len(train_records)}")
    print(f"Test records: {len(test_records)}")
    print(f"Accuracy: {metrics['accuracy']}")
    print(f"Model saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
