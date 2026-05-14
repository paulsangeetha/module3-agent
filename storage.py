from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SurveillanceStore:
    db_path: Path | str = Path("aarogya_surveillance.db")

    def __post_init__(self) -> None:
        self.db_path = Path(self.db_path)
        self.init_db()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def init_db(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS surveillance_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    module TEXT NOT NULL,
                    user_type TEXT NOT NULL,
                    generated_at TEXT NOT NULL,
                    dho_language TEXT NOT NULL,
                    use_sarvam INTEGER NOT NULL DEFAULT 0,
                    sarvam_configured INTEGER NOT NULL DEFAULT 0,
                    district_count INTEGER NOT NULL DEFAULT 0,
                    alert_count INTEGER NOT NULL DEFAULT 0,
                    critical_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS weekly_health_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    week TEXT,
                    district TEXT NOT NULL,
                    state TEXT,
                    total_opd_visits INTEGER,
                    raw_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES surveillance_runs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS district_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    district TEXT NOT NULL,
                    status TEXT NOT NULL,
                    risk_score INTEGER,
                    classification TEXT,
                    anomaly_json TEXT,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES surveillance_runs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    alert_id TEXT NOT NULL UNIQUE,
                    district TEXT NOT NULL,
                    state TEXT,
                    week TEXT,
                    risk_score INTEGER NOT NULL,
                    alert_level TEXT NOT NULL,
                    likely_disease TEXT,
                    recommended_action TEXT,
                    tts_text TEXT,
                    audio_path TEXT,
                    alert_json TEXT NOT NULL,
                    generated_at TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES surveillance_runs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES surveillance_runs(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS notification_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT NOT NULL,
                    district TEXT NOT NULL,
                    audience TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    language TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_runs_generated_at
                    ON surveillance_runs(generated_at);
                CREATE INDEX IF NOT EXISTS idx_records_district_week
                    ON weekly_health_records(district, week);
                CREATE INDEX IF NOT EXISTS idx_results_run_id
                    ON district_results(run_id);
                CREATE INDEX IF NOT EXISTS idx_alerts_level
                    ON alerts(alert_level, generated_at);
                CREATE INDEX IF NOT EXISTS idx_alerts_district
                    ON alerts(district, week);
                CREATE INDEX IF NOT EXISTS idx_notification_outbox_alert
                    ON notification_outbox(alert_id, audience, status);
                """
            )

    def save_run(
        self,
        *,
        output: dict[str, Any],
        input_records: list[dict[str, Any]],
        dho_language: str,
        use_sarvam: bool,
    ) -> int:
        results = output.get("results") or []
        alerts = [result for result in results if result.get("alert")]
        critical_count = sum(
            1
            for result in alerts
            if (result.get("alert") or {}).get("alert_level") == "CRITICAL"
        )
        sarvam_configured = bool((output.get("sarvam_ai") or {}).get("configured"))

        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO surveillance_runs (
                    session_id, module, user_type, generated_at, dho_language,
                    use_sarvam, sarvam_configured, district_count, alert_count, critical_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    output["session_id"],
                    output["module"],
                    output["user_type"],
                    output["generated_at"],
                    dho_language,
                    int(use_sarvam),
                    int(sarvam_configured),
                    len(results),
                    len(alerts),
                    critical_count,
                ),
            )
            run_id = int(cursor.lastrowid)

            for record in input_records:
                connection.execute(
                    """
                    INSERT INTO weekly_health_records (
                        run_id, week, district, state, total_opd_visits, raw_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        record.get("week"),
                        record.get("district") or "Unknown district",
                        record.get("state"),
                        record.get("total_opd_visits"),
                        self._to_json(record),
                    ),
                )

            for result in results:
                anomaly = result.get("anomaly") or {}
                connection.execute(
                    """
                    INSERT INTO district_results (
                        run_id, district, status, risk_score, classification,
                        anomaly_json, result_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        result.get("district") or "Unknown district",
                        result.get("status") or "processed",
                        anomaly.get("risk_score"),
                        result.get("classification"),
                        self._to_json(anomaly),
                        self._to_json(result),
                    ),
                )

                alert = result.get("alert")
                if alert:
                    audio_path = (
                        (result.get("sarvam_ai") or {})
                        .get("tts_audio", {})
                        .get("path")
                    )
                    connection.execute(
                        """
                        INSERT OR REPLACE INTO alerts (
                            run_id, alert_id, district, state, week, risk_score,
                            alert_level, likely_disease, recommended_action,
                            tts_text, audio_path, alert_json, generated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_id,
                            alert["alert_id"],
                            alert.get("district"),
                            alert.get("state"),
                            alert.get("week"),
                            alert.get("risk_score"),
                            alert.get("alert_level"),
                            alert.get("likely_disease"),
                            alert.get("recommended_action"),
                            result.get("tts_text"),
                            audio_path,
                            self._to_json(alert),
                            alert.get("generated_at") or output["generated_at"],
                        ),
                    )

            connection.execute(
                """
                INSERT INTO audit_logs (run_id, session_id, event_type, event_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    run_id,
                    output["session_id"],
                    "surveillance_run_completed",
                    self._to_json(
                        {
                            "district_count": len(results),
                            "alert_count": len(alerts),
                            "critical_count": critical_count,
                            "use_sarvam": use_sarvam,
                        }
                    ),
                ),
            )

        return run_id

    def recent_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, session_id, generated_at, dho_language, use_sarvam,
                       district_count, alert_count, critical_count
                FROM surveillance_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_alerts(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT alert_id, district, state, week, risk_score, alert_level,
                       likely_disease, generated_at
                FROM alerts
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_alerts_for_district(
        self,
        *,
        district: str,
        limit: int = 3,
        exclude_alert_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT alert_id, district, state, week, risk_score, alert_level,
                       likely_disease, generated_at
                FROM alerts
                WHERE lower(district) = lower(?)
                  AND (? IS NULL OR alert_id != ?)
                ORDER BY id DESC
                LIMIT ?
                """,
                (district, exclude_alert_id, exclude_alert_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_notification(
        self,
        *,
        alert_id: str,
        district: str,
        audience: str,
        channel: str,
        language: str,
        status: str,
        message: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO notification_outbox (
                    alert_id, district, audience, channel, language,
                    status, message, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert_id,
                    district,
                    audience,
                    channel,
                    language,
                    status,
                    message,
                    self._to_json(metadata or {}),
                ),
            )
        return int(cursor.lastrowid)

    def recent_notifications(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, alert_id, district, audience, channel, language,
                       status, created_at
                FROM notification_outbox
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def counts(self) -> dict[str, int]:
        with self.connect() as connection:
            run_count = connection.execute("SELECT COUNT(*) FROM surveillance_runs").fetchone()[0]
            record_count = connection.execute("SELECT COUNT(*) FROM weekly_health_records").fetchone()[0]
            alert_count = connection.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
            notification_count = connection.execute(
                "SELECT COUNT(*) FROM notification_outbox"
            ).fetchone()[0]
            critical_count = connection.execute(
                "SELECT COUNT(*) FROM alerts WHERE alert_level = 'CRITICAL'"
            ).fetchone()[0]
        return {
            "runs": int(run_count),
            "records": int(record_count),
            "alerts": int(alert_count),
            "critical_alerts": int(critical_count),
            "notifications": int(notification_count),
        }

    @staticmethod
    def _to_json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
