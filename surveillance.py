from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from grounding import GroundingProvider
from ml_classifier import ML_CONFIDENCE_THRESHOLD
from ml_classifier import OutbreakMLClassifier
from sarvam_gateway import SarvamGateway
from storage import SurveillanceStore


SYMPTOM_FIELDS = ("fever", "diarrhoea", "respiratory", "rash", "jaundice", "vomiting")
LAB_FIELDS = ("dengue", "malaria", "cholera", "typhoid", "covid")
BASELINE_STDDEV_RATIO = 0.18
EWMA_ALPHA = 0.35
EWMA_SPIKE_THRESHOLD = 25.0
OPD_RATE_SPIKE_THRESHOLD = 35.0
OUTBREAK_NOTE_TERMS = ("outbreak", "cluster", "many cases", "sudden increase", "unusual fever")
WATER_NOTE_TERMS = ("water", "contamination", "contaminated", "well", "drinking water", "pipeline")
PLATELET_TERMS = ("platelet", "platelets", "low platelet", "platelet drop")
CHILLS_TERMS = ("chills", "shivering", "rigor", "rigors")
FLOOD_TERMS = ("flood", "flooding", "waterlogging", "stagnant water")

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

DISEASE_LABELS = {
    "english": {
        "DENGUE": "dengue",
        "CHOLERA / DIARRHOEA": "cholera or diarrhoea",
        "MALARIA": "malaria",
        "RESPIRATORY OUTBREAK": "respiratory outbreak",
        "UNKNOWN CLUSTER": "unknown cluster",
    },
    "tamil": {
        "DENGUE": "டெங்கு",
        "CHOLERA / DIARRHOEA": "காலரா அல்லது வயிற்றுப்போக்கு",
        "MALARIA": "மலேரியா",
        "RESPIRATORY OUTBREAK": "சுவாச நோய் பரவல்",
        "UNKNOWN CLUSTER": "அறியப்படாத நோய் தொகுப்பு",
    },
    "kannada": {
        "DENGUE": "ಡೆಂಗ್ಯೂ",
        "CHOLERA / DIARRHOEA": "ಕಾಲರಾ ಅಥವಾ ಅತಿಸಾರ",
        "MALARIA": "ಮಲೇರಿಯಾ",
        "RESPIRATORY OUTBREAK": "ಉಸಿರಾಟ ಸಂಬಂಧಿತ ರೋಗ ಹರಡುವಿಕೆ",
        "UNKNOWN CLUSTER": "ಗುರುತಿಸದ ರೋಗ ಗುಂಪು",
    },
}

ACTION_LABELS = {
    "english": {
        "WATCH": "Monitor PHC reports closely and verify affected villages through ASHA supervisors.",
        "WARNING": "Deploy a rapid response team and start field verification in affected PHC areas.",
        "CRITICAL": "Escalate immediately to the State Health Department and activate district response teams.",
    },
    "tamil": {
        "WATCH": "PHC அறிக்கைகளை நெருக்கமாக கண்காணித்து, ASHA மேற்பார்வையாளர்கள் மூலம் பாதிக்கப்பட்ட கிராமங்களை சரிபார்க்கவும்.",
        "WARNING": "விரைவு நடவடிக்கை குழுவை அனுப்பி, பாதிக்கப்பட்ட PHC பகுதிகளில் கள சரிபார்ப்பை தொடங்கவும்.",
        "CRITICAL": "உடனடியாக மாநில சுகாதாரத் துறைக்கு உயர்த்தி, மாவட்ட நடவடிக்கை குழுக்களை செயல்படுத்தவும்.",
    },
    "kannada": {
        "WATCH": "PHC ವರದಿಗಳನ್ನು ನಿಕಟವಾಗಿ ಗಮನಿಸಿ ಮತ್ತು ASHA ಮೇಲ್ವಿಚಾರಕರ ಮೂಲಕ ಬಾಧಿತ ಗ್ರಾಮಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.",
        "WARNING": "ವೇಗದ ಪ್ರತಿಕ್ರಿಯಾ ತಂಡವನ್ನು ನಿಯೋಜಿಸಿ ಮತ್ತು ಬಾಧಿತ PHC ಪ್ರದೇಶಗಳಲ್ಲಿ ಕ್ಷೇತ್ರ ಪರಿಶೀಲನೆ ಪ್ರಾರಂಭಿಸಿ.",
        "CRITICAL": "ತಕ್ಷಣ ರಾಜ್ಯ ಆರೋಗ್ಯ ಇಲಾಖೆಗೆ ಮೇಲ್ದರ್ಜೆಗೆ ಕಳುಹಿಸಿ ಮತ್ತು ಜಿಲ್ಲಾ ಪ್ರತಿಕ್ರಿಯಾ ತಂಡಗಳನ್ನು ಸಕ್ರಿಯಗೊಳಿಸಿ.",
    },
}

ALERT_LEVEL_LABELS = {
    "english": {"WATCH": "WATCH", "WARNING": "WARNING", "CRITICAL": "CRITICAL"},
    "tamil": {"WATCH": "கவனிப்பு", "WARNING": "எச்சரிக்கை", "CRITICAL": "மிகக் கடுமையான"},
    "kannada": {"WATCH": "ನಿಗಾ", "WARNING": "ಎಚ್ಚರಿಕೆ", "CRITICAL": "ತೀವ್ರ"},
}


@dataclass(frozen=True)
class SurveillanceResult:
    district: str
    anomaly: dict[str, Any] | None = None
    classification: str | None = None
    alert: dict[str, Any] | None = None
    tts_text: str | None = None
    tts_variants: dict[str, str] = field(default_factory=dict)
    sarvam_ai: dict[str, Any] = field(default_factory=dict)
    classification_details: dict[str, Any] = field(default_factory=dict)
    insufficient_data_message: str | None = None
    status: str = "processed"


@dataclass
class DiseaseSurveillanceEngine:
    log_path: Path = Path("surveillance.log")
    sarvam_gateway: SarvamGateway = field(default_factory=SarvamGateway)
    store: SurveillanceStore | None = field(default_factory=SurveillanceStore)
    ml_classifier: OutbreakMLClassifier | None = field(default_factory=OutbreakMLClassifier.load)
    grounding_provider: GroundingProvider = field(default_factory=GroundingProvider)

    def process_weekly_data(
        self,
        weekly_health_data: list[dict[str, Any]] | dict[str, Any],
        *,
        current_week: str | None = None,
        dho_language: str = "english",
        session_id: str | None = None,
        generated_at: datetime | None = None,
        use_sarvam: bool = False,
        generate_audio: bool = False,
        audio_dir: str | Path = "audio_alerts",
        historical_outbreak_rag: str | None = None,
        use_grounding: bool = True,
        alert_languages: list[str] | str | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        records = weekly_health_data if isinstance(weekly_health_data, list) else [weekly_health_data]
        session_id = session_id or str(uuid.uuid4())
        generated_at = generated_at or datetime.now(timezone.utc)
        language = self._normalize_language(dho_language)
        languages = self._normalize_alert_languages(alert_languages, language)

        results = [
            self.process_district(
                record,
                current_week=current_week,
                language=language,
                generated_at=generated_at,
                use_sarvam=use_sarvam,
                generate_audio=generate_audio,
                audio_dir=Path(audio_dir),
                historical_outbreak_rag=historical_outbreak_rag,
                use_grounding=use_grounding,
                alert_languages=languages,
            )
            for record in records
        ]

        output = {
            "session_id": session_id,
            "module": "module_3",
            "user_type": "dho",
            "generated_at": generated_at.isoformat(),
            "sarvam_ai": self.sarvam_gateway.manifest(),
            "results": [self._result_to_dict(result) for result in results],
        }
        if persist and self.store:
            output["database"] = {
                "path": str(self.store.db_path),
                "run_id": self.store.save_run(
                    output=output,
                    input_records=records,
                    dho_language=language,
                    use_sarvam=use_sarvam,
                ),
            }
        self._log_interaction(output)
        return output

    def process_district(
        self,
        record: dict[str, Any],
        *,
        current_week: str | None,
        language: str,
        generated_at: datetime,
        use_sarvam: bool = False,
        generate_audio: bool = False,
        audio_dir: Path = Path("audio_alerts"),
        historical_outbreak_rag: str | None = None,
        use_grounding: bool = True,
        alert_languages: list[str] | str | None = None,
    ) -> SurveillanceResult:
        district = str(record.get("district") or "Unknown district")
        if self._has_insufficient_symptom_data(record):
            return SurveillanceResult(
                district=district,
                insufficient_data_message=(
                    f"Insufficient data for {district} — request field verification "
                    "from ASHA supervisor before alert."
                ),
                status="insufficient_data",
            )

        anomaly = self.detect_anomaly(record)
        classification = None
        classification_details: dict[str, Any] = {}
        alert = None
        tts_text = None
        tts_variants: dict[str, str] = {}
        sarvam_ai: dict[str, Any] = {"enabled": use_sarvam}
        languages = self._normalize_alert_languages(alert_languages, language)

        if anomaly["risk_score"] > 4:
            classification, classification_details = self.classify_pattern(record, anomaly)

        if anomaly["risk_score"] >= 6:
            if not classification:
                classification, classification_details = self.classify_pattern(record, anomaly)
            alert = self.generate_alert(
                record,
                anomaly,
                classification,
                current_week=current_week,
                language=language,
                generated_at=generated_at,
            )
            grounding_context = None
            if use_grounding:
                grounding_context = self.grounding_provider.build_context(
                    record=record,
                    alert=alert,
                    anomaly=anomaly,
                    historical_outbreak_rag=historical_outbreak_rag,
                    store=self.store,
                )
                sarvam_ai["grounding"] = grounding_context

            tts_variants, tts_audio_variants = self.generate_tts_variants(
                alert,
                languages,
                use_sarvam=use_sarvam,
                generate_audio=generate_audio,
                audio_dir=audio_dir,
            )
            tts_text = tts_variants.get(language) or next(iter(tts_variants.values()), None)
            if tts_audio_variants:
                sarvam_ai["tts_audio_variants"] = tts_audio_variants
                if language in tts_audio_variants:
                    sarvam_ai["tts_audio"] = tts_audio_variants[language]

            if use_sarvam:
                sarvam_ai["configured"] = self.sarvam_gateway.is_configured
                try:
                    sarvam_ai["briefing"] = self.sarvam_gateway.dho_briefing(
                        alert,
                        anomaly,
                        (
                            grounding_context.get("context_text")
                            if grounding_context
                            else historical_outbreak_rag
                        ),
                        language,
                    )
                except RuntimeError as exc:
                    sarvam_ai["briefing_error"] = str(exc)
                    sarvam_ai["briefing"] = None

                if sarvam_ai["briefing"]:
                    alert["ai_briefing"] = sarvam_ai["briefing"]

        return SurveillanceResult(
            district=district,
            anomaly=anomaly,
            classification=classification,
            alert=alert,
            tts_text=tts_text,
            tts_variants=tts_variants,
            sarvam_ai=sarvam_ai,
            classification_details=classification_details,
            status="alert_generated" if alert else "monitor",
        )

    def generate_tts_variants(
        self,
        alert: dict[str, Any],
        languages: list[str],
        *,
        use_sarvam: bool,
        generate_audio: bool,
        audio_dir: Path,
    ) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        variants: dict[str, str] = {}
        audio_variants: dict[str, dict[str, Any]] = {}
        for language in languages:
            localized_alert = self._localized_alert(alert, language)
            try:
                text = self.generate_tts(localized_alert, language, use_sarvam=use_sarvam)
            except RuntimeError as exc:
                text = self.generate_tts(localized_alert, language, use_sarvam=False)
                audio_variants[language] = {"status": "translation_fallback", "reason": str(exc)}

            variants[language] = text

            if use_sarvam and generate_audio:
                file_name = f"{alert['alert_id'].lower()}-{language}.wav"
                try:
                    audio_variants[language] = self.sarvam_gateway.synthesize_alert_audio(
                        text,
                        language,
                        audio_dir / file_name,
                    )
                except RuntimeError as exc:
                    audio_variants[language] = {"status": "error", "reason": str(exc)}

        return variants, audio_variants

    def detect_anomaly(self, record: dict[str, Any]) -> dict[str, Any]:
        district = str(record.get("district") or "Unknown district")
        symptoms = record.get("symptom_clusters") or {}
        baseline = record.get("baseline_same_week_avg_3yr") or {}
        lab_confirmed = record.get("lab_confirmed") or {}
        notes = self._clean_text(record.get("asha_field_notes"))
        total_opd_visits = record.get("total_opd_visits")

        risk_score = 0
        triggered_symptoms: list[str] = []
        deviations: dict[str, float | None] = {}
        z_scores: dict[str, float | None] = {}
        ewma_deviation: dict[str, float | None] = {}
        opd_rate_deviation: dict[str, float | None] = {}
        signal_points = {
            "baseline_deviation": 0,
            "z_score": 0,
            "ewma_trend": 0,
            "opd_rate": 0,
            "lab_confirmation": 0,
            "field_notes": 0,
        }

        for symptom, current in symptoms.items():
            if symptom not in SYMPTOM_FIELDS or not self._is_number(current):
                continue

            base = baseline.get(symptom)
            if not self._is_number(base) or float(base) <= 0:
                deviations[symptom] = None
                z_scores[symptom] = None
                ewma_deviation[symptom] = None
                opd_rate_deviation[symptom] = None
                continue

            current_value = float(current)
            base_value = float(base)
            deviation = self._percent_change(current_value, base_value)
            deviations[symptom] = round(deviation, 2)

            if deviation > 70:
                risk_score += 6
                signal_points["baseline_deviation"] += 6
                triggered_symptoms.append(symptom)
            elif deviation > 40:
                risk_score += 4
                signal_points["baseline_deviation"] += 4
                triggered_symptoms.append(symptom)
            elif deviation > 20:
                risk_score += 2
                signal_points["baseline_deviation"] += 2
                triggered_symptoms.append(symptom)

            stddev = max(base_value * BASELINE_STDDEV_RATIO, 1.0)
            z_score = (current_value - base_value) / stddev
            z_scores[symptom] = round(z_score, 2)
            if z_score >= 3:
                risk_score += 2
                signal_points["z_score"] += 2
                triggered_symptoms.append(symptom)

            ewma_expected = (EWMA_ALPHA * current_value) + ((1 - EWMA_ALPHA) * base_value)
            ewma_delta = self._percent_change(current_value, ewma_expected)
            ewma_deviation[symptom] = round(ewma_delta, 2)
            if ewma_delta >= EWMA_SPIKE_THRESHOLD:
                risk_score += 1
                signal_points["ewma_trend"] += 1
                triggered_symptoms.append(symptom)

            if self._is_number(total_opd_visits) and float(total_opd_visits) > 0:
                current_rate = (current_value / float(total_opd_visits)) * 1000
                baseline_total = self._estimated_baseline_opd(record, symptoms, baseline)
                baseline_rate = (base_value / baseline_total) * 1000 if baseline_total > 0 else 0
                rate_delta = self._percent_change(current_rate, baseline_rate)
                opd_rate_deviation[symptom] = round(rate_delta, 2)
                if rate_delta >= OPD_RATE_SPIKE_THRESHOLD:
                    risk_score += 1
                    signal_points["opd_rate"] += 1
                    triggered_symptoms.append(symptom)
            else:
                opd_rate_deviation[symptom] = None

        if any(float(lab_confirmed.get(field, 0) or 0) > 0 for field in LAB_FIELDS):
            risk_score += 2
            signal_points["lab_confirmation"] += 2

        if self._contains_any(notes, OUTBREAK_NOTE_TERMS):
            risk_score += 2
            signal_points["field_notes"] += 2

        return {
            "district": district,
            "risk_score": min(risk_score, 10),
            "triggered_symptoms": sorted(set(triggered_symptoms)),
            "baseline_deviation_%": deviations,
            "z_scores": z_scores,
            "ewma_deviation_%": ewma_deviation,
            "opd_rate_deviation_%": opd_rate_deviation,
            "signal_points": signal_points,
            "method": "ensemble_baseline_zscore_ewma_opd_rate",
        }

    def classify_pattern(self, record: dict[str, Any], anomaly: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        rule_label = self.classify_pattern_rules(record, anomaly)
        if self.ml_classifier:
            prediction = self.ml_classifier.predict(record)
            details = {
                "method": prediction.method,
                "confidence": prediction.confidence,
                "probabilities": prediction.probabilities,
                "rule_fallback_label": rule_label,
                "model_training_examples": self.ml_classifier.model.get("training_examples"),
                "model_accuracy": (self.ml_classifier.model.get("evaluation") or {}).get("accuracy"),
            }
            if prediction.confidence >= ML_CONFIDENCE_THRESHOLD:
                return prediction.label, details

            details["method"] = "rule_fallback_after_low_ml_confidence"
            details["fallback_reason"] = (
                f"ML confidence {prediction.confidence} below threshold "
                f"{ML_CONFIDENCE_THRESHOLD}"
            )
            details["ml_suggested_label"] = prediction.label
            return rule_label, details

        return rule_label, {
            "method": "rule_based_fallback",
            "fallback_reason": "No trained ML model found.",
        }

    def classify_pattern_rules(self, record: dict[str, Any], anomaly: dict[str, Any]) -> str:
        week = str(record.get("week") or "")
        week_number = self._week_number(week)
        district = self._clean_text(record.get("district"))
        notes = self._clean_text(record.get("asha_field_notes"))
        symptoms = record.get("symptom_clusters") or {}
        labs = record.get("lab_confirmed") or {}
        triggered = set(anomaly.get("triggered_symptoms") or [])

        fever_signal = "fever" in triggered or float(symptoms.get("fever", 0) or 0) > 0
        diarrhoea_signal = "diarrhoea" in triggered or float(symptoms.get("diarrhoea", 0) or 0) > 0
        respiratory_signal = "respiratory" in triggered or float(symptoms.get("respiratory", 0) or 0) > 0
        vomiting_signal = float(symptoms.get("vomiting", 0) or 0) > 0

        if (
            fever_signal
            and (self._contains_any(notes, PLATELET_TERMS) or float(labs.get("dengue", 0) or 0) > 0)
            and self._is_dengue_season(week_number)
        ):
            return "DENGUE"

        if diarrhoea_signal and vomiting_signal and (
            self._contains_any(notes, WATER_NOTE_TERMS) or float(labs.get("cholera", 0) or 0) > 0
        ):
            return "CHOLERA / DIARRHOEA"

        if fever_signal and (
            self._contains_any(notes, CHILLS_TERMS)
            or float(labs.get("malaria", 0) or 0) > 0
        ) and (district in TRIBAL_FOREST_DISTRICTS or self._is_monsoon_or_post_monsoon(week_number)):
            return "MALARIA"

        if respiratory_signal and (
            self._is_post_winter(week_number)
            or self._contains_any(notes, FLOOD_TERMS)
            or "cough" in notes
        ):
            return "RESPIRATORY OUTBREAK"

        return "UNKNOWN CLUSTER"

    def generate_alert(
        self,
        record: dict[str, Any],
        anomaly: dict[str, Any],
        likely_disease: str,
        *,
        current_week: str | None,
        language: str,
        generated_at: datetime,
    ) -> dict[str, Any]:
        risk_score = int(anomaly["risk_score"])
        alert_level = self._alert_level(risk_score)
        action = ACTION_LABELS[language][alert_level]

        return {
            "alert_id": f"ALERT-{generated_at.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8].upper()}",
            "district": record.get("district", ""),
            "state": record.get("state", ""),
            "week": current_week or record.get("week", ""),
            "risk_score": risk_score,
            "alert_level": alert_level,
            "likely_disease": likely_disease,
            "anomaly_summary": self._anomaly_summary(record, anomaly),
            "key_signals": anomaly.get("triggered_symptoms", []),
            "recommended_action": action,
            "escalate_to": (
                "State Health Dept"
                if alert_level == "CRITICAL"
                else "District Health Officer"
            ),
            "generated_at": generated_at.isoformat(),
        }

    def generate_tts(
        self,
        alert: dict[str, Any],
        language: str,
        *,
        use_sarvam: bool = False,
    ) -> str:
        english_text = self._english_tts(self._localized_alert(alert, "english"))
        if use_sarvam and language != "english":
            translated = self.sarvam_gateway.translate_text(english_text, language)
            if translated != english_text:
                return translated

        disease = DISEASE_LABELS[language].get(alert["likely_disease"], alert["likely_disease"])
        action = alert["recommended_action"]
        level = ALERT_LEVEL_LABELS[language][alert["alert_level"]]

        if language == "tamil":
            return (
                f"{alert['district']} மாவட்டத்தில் இந்த வாரம் {disease} அபாயம் "
                f"{level} நிலையில் உள்ளது; அபாய மதிப்பெண் {alert['risk_score']}. "
                f"பரிந்துரைக்கப்பட்ட நடவடிக்கை: {action}"
            )

        if language == "kannada":
            return (
                f"{alert['district']} ಜಿಲ್ಲೆಯಲ್ಲಿ ಈ ವಾರ {disease} ಅಪಾಯವು "
                f"{level} ಮಟ್ಟದಲ್ಲಿದೆ; ಅಪಾಯ ಅಂಕ {alert['risk_score']}. "
                f"ಶಿಫಾರಸು ಮಾಡಿದ ಕ್ರಮ: {action}"
            )

        return english_text

    @staticmethod
    def _localized_alert(alert: dict[str, Any], language: str) -> dict[str, Any]:
        localized = dict(alert)
        localized["recommended_action"] = ACTION_LABELS[language][alert["alert_level"]]
        return localized

    @staticmethod
    def _english_tts(alert: dict[str, Any]) -> str:
        disease = DISEASE_LABELS["english"].get(alert["likely_disease"], alert["likely_disease"])
        return (
            f"{alert['district']} shows a {alert['alert_level']} risk of {disease} "
            f"this week with a risk score of {alert['risk_score']}. "
            f"Recommended action: {alert['recommended_action']}"
        )

    def _anomaly_summary(self, record: dict[str, Any], anomaly: dict[str, Any]) -> str:
        triggered = anomaly.get("triggered_symptoms") or []
        if not triggered:
            return "Risk score increased due to lab confirmation or ASHA field notes."
        symptom_text = ", ".join(triggered)
        method = anomaly.get("method", "baseline comparison")
        return f"{symptom_text} triggered anomaly signals using {method}."

    def _has_insufficient_symptom_data(self, record: dict[str, Any]) -> bool:
        symptoms = record.get("symptom_clusters") or {}
        available = [
            key
            for key in SYMPTOM_FIELDS
            if key in symptoms and self._is_number(symptoms.get(key))
        ]
        return len(available) < 3

    def _log_interaction(self, output: dict[str, Any]) -> None:
        event = {
            "timestamp": output["generated_at"],
            "session_id": output["session_id"],
            "user_type": output["user_type"],
            "module": output["module"],
            "district_count": len(output["results"]),
        }
        log_path = Path(self.log_path)
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(event, ensure_ascii=False) + "\n")

    @staticmethod
    def _result_to_dict(result: SurveillanceResult) -> dict[str, Any]:
        return {
            "district": result.district,
            "status": result.status,
            "anomaly": result.anomaly,
            "classification": result.classification,
            "alert": result.alert,
            "tts_text": result.tts_text,
            "tts_variants": result.tts_variants,
            "sarvam_ai": result.sarvam_ai,
            "classification_details": result.classification_details,
            "insufficient_data_message": result.insufficient_data_message,
        }

    @staticmethod
    def _alert_level(risk_score: int) -> str:
        if risk_score >= 9:
            return "CRITICAL"
        if risk_score == 8:
            return "WARNING"
        return "WATCH"

    @staticmethod
    def _normalize_language(language: str) -> str:
        value = (language or "english").strip().lower()
        return value if value in {"tamil", "kannada", "english"} else "english"

    @classmethod
    def _normalize_alert_languages(
        cls,
        languages: list[str] | str | None,
        fallback_language: str,
    ) -> list[str]:
        if isinstance(languages, str):
            languages = [item.strip() for item in languages.split(",") if item.strip()]
        normalized: list[str] = []
        for language in languages or [fallback_language]:
            value = cls._normalize_language(language)
            if value not in normalized:
                normalized.append(value)
        fallback = cls._normalize_language(fallback_language)
        if fallback not in normalized:
            normalized.insert(0, fallback)
        return normalized

    @staticmethod
    def _clean_text(value: Any) -> str:
        return str(value or "").strip().lower()

    @staticmethod
    def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
        return any(term in text for term in terms)

    @staticmethod
    def _is_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @staticmethod
    def _percent_change(current: float, baseline: float) -> float:
        if baseline <= 0:
            return 0.0
        return ((current - baseline) / baseline) * 100

    @staticmethod
    def _estimated_baseline_opd(
        record: dict[str, Any],
        symptoms: dict[str, Any],
        baseline: dict[str, Any],
    ) -> float:
        total_opd_visits = record.get("total_opd_visits")
        if not DiseaseSurveillanceEngine._is_number(total_opd_visits) or float(total_opd_visits) <= 0:
            return 0.0

        current_known = sum(
            float(symptoms.get(symptom, 0) or 0)
            for symptom in baseline
            if DiseaseSurveillanceEngine._is_number(symptoms.get(symptom, 0))
        )
        baseline_known = sum(
            float(value)
            for value in baseline.values()
            if DiseaseSurveillanceEngine._is_number(value)
        )
        adjustment = baseline_known - current_known
        return max(float(total_opd_visits) + adjustment, 1.0)

    @staticmethod
    def _week_number(week: str) -> int | None:
        match = re.search(r"(?:^|\D)(\d{4})-(\d{1,2})(?:$|\D)", week)
        if not match:
            return None
        number = int(match.group(2))
        return number if 1 <= number <= 53 else None

    @staticmethod
    def _is_dengue_season(week_number: int | None) -> bool:
        return week_number is not None and 22 <= week_number <= 44

    @staticmethod
    def _is_monsoon_or_post_monsoon(week_number: int | None) -> bool:
        return week_number is not None and 22 <= week_number <= 48

    @staticmethod
    def _is_post_winter(week_number: int | None) -> bool:
        return week_number is not None and 1 <= week_number <= 9
