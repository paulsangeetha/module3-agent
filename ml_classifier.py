from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MODEL_PATH = Path("outbreak_classifier.json")
ML_CONFIDENCE_THRESHOLD = 0.55

LABEL_MAP = {
    "dengue": "DENGUE",
    "diarrhoea": "CHOLERA / DIARRHOEA",
    "malaria": "MALARIA",
    "respiratory": "RESPIRATORY OUTBREAK",
    "normal": "UNKNOWN CLUSTER",
    "unknown": "UNKNOWN CLUSTER",
}

FEATURE_NAMES = [
    "week_sin",
    "week_cos",
    "is_monsoon",
    "is_dengue_season",
    "is_post_winter",
    "is_forest_belt",
    "fever_dev",
    "diarrhoea_dev",
    "respiratory_dev",
    "rash_rate",
    "jaundice_rate",
    "vomiting_rate",
    "fever_count_rate",
    "diarrhoea_count_rate",
    "respiratory_count_rate",
    "dengue_lab",
    "malaria_lab",
    "cholera_lab",
    "typhoid_lab",
    "covid_lab",
    "note_platelet",
    "note_water",
    "note_chills",
    "note_cough",
    "note_flood",
    "note_cluster",
]

TRIBAL_FOREST_DISTRICTS = {
    "chamarajanagar",
    "chikkamagaluru",
    "coorg",
    "kodagu",
    "dharmapuri",
    "dindigul",
    "erode",
    "krishnagiri",
    "nilgiris",
    "shivamogga",
    "uttara kannada",
    "wayanad",
}


@dataclass(frozen=True)
class ClassificationPrediction:
    label: str
    confidence: float
    method: str
    probabilities: dict[str, float]
    fallback_reason: str | None = None


class OutbreakMLClassifier:
    def __init__(self, model: dict[str, Any]):
        self.model = model
        self.labels = list(model["labels"])
        self.feature_names = list(model["feature_names"])

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> "OutbreakMLClassifier | None":
        model_path = Path(path)
        if not model_path.exists():
            return None
        return cls(json.loads(model_path.read_text(encoding="utf-8")))

    @classmethod
    def train(cls, records: list[dict[str, Any]]) -> "OutbreakMLClassifier":
        grouped: dict[str, list[list[float]]] = {}
        for record in records:
            label = normalize_label(record.get("synthetic_case_type") or record.get("label"))
            grouped.setdefault(label, []).append(extract_features(record))

        labels = sorted(grouped)
        total = sum(len(rows) for rows in grouped.values())
        model = {
            "model_type": "gaussian_naive_bayes",
            "feature_names": FEATURE_NAMES,
            "labels": labels,
            "class_stats": {},
            "training_examples": total,
        }

        for label in labels:
            rows = grouped[label]
            means = []
            variances = []
            for index in range(len(FEATURE_NAMES)):
                values = [row[index] for row in rows]
                mean = sum(values) / len(values)
                variance = sum((value - mean) ** 2 for value in values) / max(len(values) - 1, 1)
                means.append(mean)
                variances.append(max(variance, 1e-6))

            model["class_stats"][label] = {
                "prior": len(rows) / total,
                "mean": means,
                "variance": variances,
                "count": len(rows),
            }

        return cls(model)

    def save(self, path: Path | str = MODEL_PATH) -> None:
        Path(path).write_text(json.dumps(self.model, indent=2, ensure_ascii=False), encoding="utf-8")

    def predict(self, record: dict[str, Any]) -> ClassificationPrediction:
        features = extract_features(record)
        log_scores: dict[str, float] = {}
        for label in self.labels:
            stats = self.model["class_stats"][label]
            score = math.log(float(stats["prior"]))
            means = stats["mean"]
            variances = stats["variance"]
            for value, mean, variance in zip(features, means, variances):
                score += gaussian_log_pdf(value, mean, variance)
            log_scores[label] = score

        probabilities = softmax(log_scores)
        label, confidence = max(probabilities.items(), key=lambda item: item[1])
        return ClassificationPrediction(
            label=label,
            confidence=round(confidence, 4),
            method="ml_gaussian_naive_bayes",
            probabilities={key: round(value, 4) for key, value in probabilities.items()},
        )


def normalize_label(value: Any) -> str:
    key = str(value or "unknown").strip().lower()
    return LABEL_MAP.get(key, str(value or "UNKNOWN CLUSTER").upper())


def extract_features(record: dict[str, Any]) -> list[float]:
    symptoms = record.get("symptom_clusters") or {}
    baseline = record.get("baseline_same_week_avg_3yr") or {}
    labs = record.get("lab_confirmed") or {}
    notes = str(record.get("asha_field_notes") or "").lower()
    total_opd = float(record.get("total_opd_visits") or 1)
    week_number = week_number_from_value(str(record.get("week") or ""))
    week_angle = (2 * math.pi * week_number) / 52
    district = str(record.get("district") or "").strip().lower()

    return [
        math.sin(week_angle),
        math.cos(week_angle),
        float(22 <= week_number <= 48),
        float(22 <= week_number <= 44),
        float(1 <= week_number <= 9),
        float(district in TRIBAL_FOREST_DISTRICTS),
        percent_change(symptoms.get("fever"), baseline.get("fever")),
        percent_change(symptoms.get("diarrhoea"), baseline.get("diarrhoea")),
        percent_change(symptoms.get("respiratory"), baseline.get("respiratory")),
        per_1000(symptoms.get("rash"), total_opd),
        per_1000(symptoms.get("jaundice"), total_opd),
        per_1000(symptoms.get("vomiting"), total_opd),
        per_1000(symptoms.get("fever"), total_opd),
        per_1000(symptoms.get("diarrhoea"), total_opd),
        per_1000(symptoms.get("respiratory"), total_opd),
        float(labs.get("dengue", 0) or 0),
        float(labs.get("malaria", 0) or 0),
        float(labs.get("cholera", 0) or 0),
        float(labs.get("typhoid", 0) or 0),
        float(labs.get("covid", 0) or 0),
        float("platelet" in notes),
        float("water" in notes or "contamination" in notes or "pipeline" in notes),
        float("chills" in notes or "shivering" in notes),
        float("cough" in notes),
        float("flood" in notes or "waterlogging" in notes),
        float("cluster" in notes or "many cases" in notes or "unusual" in notes),
    ]


def evaluate(records: list[dict[str, Any]], classifier: OutbreakMLClassifier) -> dict[str, Any]:
    confusion: dict[str, Counter[str]] = {}
    correct = 0
    for record in records:
        actual = normalize_label(record.get("synthetic_case_type") or record.get("label"))
        predicted = classifier.predict(record).label
        confusion.setdefault(actual, Counter())[predicted] += 1
        if actual == predicted:
            correct += 1

    total = len(records)
    return {
        "accuracy": round(correct / total, 4) if total else 0.0,
        "total": total,
        "correct": correct,
        "confusion_matrix": {
            label: dict(counter)
            for label, counter in sorted(confusion.items())
        },
    }


def gaussian_log_pdf(value: float, mean: float, variance: float) -> float:
    return -0.5 * (math.log(2 * math.pi * variance) + ((value - mean) ** 2 / variance))


def softmax(log_scores: dict[str, float]) -> dict[str, float]:
    max_score = max(log_scores.values())
    exps = {label: math.exp(score - max_score) for label, score in log_scores.items()}
    total = sum(exps.values())
    return {label: value / total for label, value in exps.items()}


def percent_change(current: Any, baseline: Any) -> float:
    current_value = float(current or 0)
    baseline_value = float(baseline or 0)
    if baseline_value <= 0:
        return 0.0
    return ((current_value - baseline_value) / baseline_value) * 100


def per_1000(value: Any, total: float) -> float:
    if total <= 0:
        return 0.0
    return (float(value or 0) / total) * 1000


def week_number_from_value(value: str) -> int:
    try:
        number = int(value.split("-")[-1])
    except ValueError:
        return 1
    return min(max(number, 1), 52)
