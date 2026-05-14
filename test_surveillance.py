import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from storage import SurveillanceStore
from ml_classifier import OutbreakMLClassifier
from sms_gateway import mask_phone_number
from sms_gateway import simulate_sms
from streamlit_app import state_alert_language
from surveillance import DiseaseSurveillanceEngine


class DiseaseSurveillanceEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = DiseaseSurveillanceEngine(
            log_path="/tmp/aarogya-test-surveillance.log",
            store=None,
            ml_classifier=None,
        )
        self.generated_at = datetime(2026, 5, 14, tzinfo=timezone.utc)

    def test_generates_dengue_alert(self):
        record = {
            "week": "2026-32",
            "district": "Dharmapuri",
            "state": "Tamil Nadu",
            "symptom_clusters": {
                "fever": 420,
                "diarrhoea": 52,
                "respiratory": 80,
                "rash": 12,
                "jaundice": 4,
                "vomiting": 30,
            },
            "lab_confirmed": {"dengue": 2, "malaria": 0, "cholera": 0, "typhoid": 0, "covid": 0},
            "asha_field_notes": "Fever cluster with platelet drop.",
            "baseline_same_week_avg_3yr": {"fever": 230, "diarrhoea": 45, "respiratory": 72},
        }

        result = self.engine.process_district(
            record,
            current_week="2026-32",
            language="english",
            generated_at=self.generated_at,
        )

        self.assertEqual(result.status, "alert_generated")
        self.assertEqual(result.classification, "DENGUE")
        self.assertEqual(result.alert["alert_level"], "CRITICAL")
        self.assertEqual(result.anomaly["method"], "ensemble_baseline_zscore_ewma_opd_rate")
        self.assertIn("z_scores", result.anomaly)
        self.assertIn("signal_points", result.anomaly)
        self.assertIn("risk score", result.tts_text)

    def test_generates_tamil_and_kannada_tts_variants(self):
        record = {
            "week": "2026-32",
            "district": "Dharmapuri",
            "state": "Tamil Nadu",
            "total_opd_visits": 6800,
            "symptom_clusters": {
                "fever": 420,
                "diarrhoea": 52,
                "respiratory": 80,
                "rash": 12,
                "jaundice": 4,
                "vomiting": 30,
            },
            "lab_confirmed": {"dengue": 2, "malaria": 0, "cholera": 0, "typhoid": 0, "covid": 0},
            "asha_field_notes": "Fever cluster with platelet drop.",
            "baseline_same_week_avg_3yr": {"fever": 230, "diarrhoea": 45, "respiratory": 72},
        }

        output = self.engine.process_weekly_data(
            [record],
            current_week="2026-32",
            dho_language="tamil",
            alert_languages=["tamil", "kannada"],
            generated_at=self.generated_at,
            persist=False,
        )
        variants = output["results"][0]["tts_variants"]

        self.assertIn("tamil", variants)
        self.assertIn("kannada", variants)
        self.assertIn("டெங்கு", variants["tamil"])
        self.assertIn("ಡೆಂಗ್ಯೂ", variants["kannada"])

    def test_alert_includes_local_grounding_context(self):
        record = {
            "week": "2026-32",
            "district": "Dharmapuri",
            "state": "Tamil Nadu",
            "total_opd_visits": 6800,
            "symptom_clusters": {
                "fever": 420,
                "diarrhoea": 52,
                "respiratory": 80,
                "rash": 12,
                "jaundice": 4,
                "vomiting": 30,
            },
            "lab_confirmed": {"dengue": 2, "malaria": 0, "cholera": 0, "typhoid": 0, "covid": 0},
            "asha_field_notes": "Fever cluster with platelet drop.",
            "baseline_same_week_avg_3yr": {"fever": 230, "diarrhoea": 45, "respiratory": 72},
        }

        output = self.engine.process_weekly_data(
            [record],
            current_week="2026-32",
            generated_at=self.generated_at,
            historical_outbreak_rag="Past dengue cluster peaked after monsoon.",
            persist=False,
        )
        grounding = output["results"][0]["sarvam_ai"]["grounding"]

        self.assertEqual(grounding["strategy"], "local_rag_trusted_guidance_and_sqlite_history")
        self.assertEqual(grounding["source_count"], 2)
        self.assertIn("Past dengue cluster", grounding["context_text"])
        self.assertIn("Dengue response focus", grounding["context_text"])

    def test_grounding_can_be_disabled(self):
        record = {
            "week": "2026-32",
            "district": "Dharmapuri",
            "state": "Tamil Nadu",
            "total_opd_visits": 6800,
            "symptom_clusters": {
                "fever": 420,
                "diarrhoea": 52,
                "respiratory": 80,
                "rash": 12,
                "jaundice": 4,
                "vomiting": 30,
            },
            "lab_confirmed": {"dengue": 2, "malaria": 0, "cholera": 0, "typhoid": 0, "covid": 0},
            "asha_field_notes": "Fever cluster with platelet drop.",
            "baseline_same_week_avg_3yr": {"fever": 230, "diarrhoea": 45, "respiratory": 72},
        }

        output = self.engine.process_weekly_data(
            [record],
            current_week="2026-32",
            generated_at=self.generated_at,
            historical_outbreak_rag="Past dengue cluster peaked after monsoon.",
            use_grounding=False,
            persist=False,
        )

        self.assertNotIn("grounding", output["results"][0]["sarvam_ai"])

    def test_opd_rate_signal_is_reported(self):
        record = {
            "week": "2026-12",
            "district": "Test District",
            "state": "Tamil Nadu",
            "total_opd_visits": 1000,
            "symptom_clusters": {
                "fever": 145,
                "diarrhoea": 20,
                "respiratory": 30,
                "rash": 0,
                "jaundice": 0,
                "vomiting": 0,
            },
            "lab_confirmed": {"dengue": 0, "malaria": 0, "cholera": 0, "typhoid": 0, "covid": 0},
            "asha_field_notes": "Routine field visit.",
            "baseline_same_week_avg_3yr": {"fever": 100, "diarrhoea": 20, "respiratory": 30},
        }

        anomaly = self.engine.detect_anomaly(record)

        self.assertGreaterEqual(anomaly["signal_points"]["opd_rate"], 1)
        self.assertIn("fever", anomaly["triggered_symptoms"])

    def test_insufficient_data_short_circuits(self):
        record = {
            "district": "Test District",
            "symptom_clusters": {"fever": 10, "diarrhoea": 2},
            "baseline_same_week_avg_3yr": {"fever": 9, "diarrhoea": 2},
        }

        result = self.engine.process_district(
            record,
            current_week="2026-20",
            language="english",
            generated_at=self.generated_at,
        )

        self.assertEqual(result.status, "insufficient_data")
        self.assertIsNone(result.alert)
        self.assertIn("Insufficient data for Test District", result.insufficient_data_message)

    def test_cholera_classification(self):
        record = {
            "week": "2026-30",
            "district": "Mysuru",
            "state": "Karnataka",
            "symptom_clusters": {
                "fever": 100,
                "diarrhoea": 210,
                "respiratory": 40,
                "rash": 0,
                "jaundice": 0,
                "vomiting": 180,
            },
            "lab_confirmed": {"dengue": 0, "malaria": 0, "cholera": 1, "typhoid": 0, "covid": 0},
            "asha_field_notes": "Possible drinking water contamination.",
            "baseline_same_week_avg_3yr": {"fever": 95, "diarrhoea": 90, "respiratory": 42},
        }

        anomaly = self.engine.detect_anomaly(record)
        classification, details = self.engine.classify_pattern(record, anomaly)

        self.assertEqual(classification, "CHOLERA / DIARRHOEA")
        self.assertEqual(details["method"], "rule_based_fallback")
        self.assertGreaterEqual(anomaly["risk_score"], 6)

    def test_persists_run_records_and_alerts(self):
        with TemporaryDirectory() as directory:
            store = SurveillanceStore(Path(directory) / "test.db")
            engine = DiseaseSurveillanceEngine(
                log_path=Path(directory) / "surveillance.log",
                store=store,
            )
            record = {
                "week": "2026-32",
                "district": "Dharmapuri",
                "state": "Tamil Nadu",
                "total_opd_visits": 6800,
                "symptom_clusters": {
                    "fever": 420,
                    "diarrhoea": 52,
                    "respiratory": 80,
                    "rash": 12,
                    "jaundice": 4,
                    "vomiting": 30,
                },
                "lab_confirmed": {
                    "dengue": 2,
                    "malaria": 0,
                    "cholera": 0,
                    "typhoid": 0,
                    "covid": 0,
                },
                "asha_field_notes": "Fever cluster with platelet drop.",
                "baseline_same_week_avg_3yr": {
                    "fever": 230,
                    "diarrhoea": 45,
                    "respiratory": 72,
                },
            }

            output = engine.process_weekly_data(
                [record],
                current_week="2026-32",
                session_id="test-db-session",
                generated_at=self.generated_at,
            )

            self.assertIn("database", output)
            self.assertEqual(store.counts()["runs"], 1)
            self.assertEqual(store.counts()["records"], 1)
            self.assertEqual(store.counts()["alerts"], 1)

    def test_grounding_uses_stored_district_history(self):
        with TemporaryDirectory() as directory:
            store = SurveillanceStore(Path(directory) / "test.db")
            engine = DiseaseSurveillanceEngine(
                log_path=Path(directory) / "surveillance.log",
                store=store,
                ml_classifier=None,
            )
            record = {
                "week": "2026-32",
                "district": "Dharmapuri",
                "state": "Tamil Nadu",
                "total_opd_visits": 6800,
                "symptom_clusters": {
                    "fever": 420,
                    "diarrhoea": 52,
                    "respiratory": 80,
                    "rash": 12,
                    "jaundice": 4,
                    "vomiting": 30,
                },
                "lab_confirmed": {
                    "dengue": 2,
                    "malaria": 0,
                    "cholera": 0,
                    "typhoid": 0,
                    "covid": 0,
                },
                "asha_field_notes": "Fever cluster with platelet drop.",
                "baseline_same_week_avg_3yr": {
                    "fever": 230,
                    "diarrhoea": 45,
                    "respiratory": 72,
                },
            }

            engine.process_weekly_data(
                [record],
                current_week="2026-32",
                generated_at=self.generated_at,
            )
            output = engine.process_weekly_data(
                [record],
                current_week="2026-33",
                generated_at=self.generated_at,
            )
            sources = output["results"][0]["sarvam_ai"]["grounding"]["sources"]

            self.assertTrue(
                any(source["source"] == "sqlite_surveillance_history" for source in sources)
            )

    def test_saves_notification_outbox_event(self):
        with TemporaryDirectory() as directory:
            store = SurveillanceStore(Path(directory) / "test.db")
            notification_id = store.save_notification(
                alert_id="ALERT-TEST",
                district="Dharmapuri",
                audience="dho",
                channel="sms_or_whatsapp",
                language="tamil",
                status="simulated_sent",
                message="Test alert",
                metadata={"prototype": True},
            )

            self.assertGreater(notification_id, 0)
            self.assertEqual(store.counts()["notifications"], 1)
            self.assertEqual(store.recent_notifications(limit=1)[0]["audience"], "dho")

    def test_simulated_sms_masks_recipient(self):
        result = simulate_sms("+919876543210", "Test message")

        self.assertEqual(result.status, "simulated_sent")
        self.assertEqual(result.provider, "simulation")
        self.assertEqual(result.recipient_masked, "***3210")
        self.assertEqual(mask_phone_number("+919876543210"), "***3210")

    def test_auto_dashboard_language_uses_state(self):
        self.assertEqual(
            state_alert_language({"alert": {"state": "Tamil Nadu"}}, "auto"),
            "tamil",
        )
        self.assertEqual(
            state_alert_language({"alert": {"state": "Karnataka"}}, "auto"),
            "kannada",
        )

    def test_ml_classifier_predicts_dengue_from_trained_examples(self):
        dengue = {
            "week": "2026-32",
            "district": "Dharmapuri",
            "state": "Tamil Nadu",
            "total_opd_visits": 6000,
            "symptom_clusters": {
                "fever": 420,
                "diarrhoea": 40,
                "respiratory": 50,
                "rash": 5,
                "jaundice": 1,
                "vomiting": 30,
            },
            "lab_confirmed": {"dengue": 3, "malaria": 0, "cholera": 0, "typhoid": 0, "covid": 0},
            "asha_field_notes": "Fever cluster with platelet drop.",
            "baseline_same_week_avg_3yr": {"fever": 220, "diarrhoea": 42, "respiratory": 48},
            "synthetic_case_type": "dengue",
        }
        diarrhoea = {
            "week": "2026-30",
            "district": "Mysuru",
            "state": "Karnataka",
            "total_opd_visits": 6200,
            "symptom_clusters": {
                "fever": 120,
                "diarrhoea": 260,
                "respiratory": 55,
                "rash": 4,
                "jaundice": 2,
                "vomiting": 160,
            },
            "lab_confirmed": {"dengue": 0, "malaria": 0, "cholera": 1, "typhoid": 0, "covid": 0},
            "asha_field_notes": "Drinking water contamination and vomiting.",
            "baseline_same_week_avg_3yr": {"fever": 115, "diarrhoea": 90, "respiratory": 52},
            "synthetic_case_type": "diarrhoea",
        }

        classifier = OutbreakMLClassifier.train([dengue, diarrhoea])
        prediction = classifier.predict(dengue)

        self.assertEqual(prediction.label, "DENGUE")
        self.assertEqual(prediction.method, "ml_gaussian_naive_bayes")


if __name__ == "__main__":
    unittest.main()
