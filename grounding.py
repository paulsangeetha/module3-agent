from __future__ import annotations

from dataclasses import dataclass
from typing import Any


DISEASE_GROUNDING = {
    "DENGUE": [
        {
            "source": "trusted_public_health_guidance",
            "title": "Dengue response focus",
            "text": (
                "Dengue alerts should prioritize field verification, fever surveillance, "
                "lab confirmation review, source reduction for stagnant water, and mosquito "
                "control in affected localities."
            ),
        }
    ],
    "CHOLERA / DIARRHOEA": [
        {
            "source": "trusted_public_health_guidance",
            "title": "Diarrhoeal disease response focus",
            "text": (
                "Diarrhoeal disease alerts should prioritize water-source inspection, "
                "safe drinking water messaging, ORS availability, hand hygiene, and urgent "
                "PHC referral for severe dehydration symptoms."
            ),
        }
    ],
    "MALARIA": [
        {
            "source": "trusted_public_health_guidance",
            "title": "Malaria response focus",
            "text": (
                "Malaria alerts should prioritize fever-with-chills surveillance, lab "
                "confirmation review, vector-control follow-up, and focused outreach in "
                "forest or high-risk hamlets."
            ),
        }
    ],
    "RESPIRATORY OUTBREAK": [
        {
            "source": "trusted_public_health_guidance",
            "title": "Respiratory response focus",
            "text": (
                "Respiratory outbreak alerts should prioritize PHC verification, cough and "
                "breathing-difficulty surveillance, masking advice in crowded areas, hand "
                "hygiene, and escalation for severe respiratory symptoms."
            ),
        }
    ],
    "UNKNOWN CLUSTER": [
        {
            "source": "trusted_public_health_guidance",
            "title": "Unknown cluster response focus",
            "text": (
                "Unknown health clusters should be treated as verification-first events: "
                "confirm the case definition, check affected villages, review lab signals, "
                "and avoid disease-specific claims until evidence improves."
            ),
        }
    ],
}


@dataclass(frozen=True)
class GroundingProvider:
    max_history_items: int = 3

    def build_context(
        self,
        *,
        record: dict[str, Any],
        alert: dict[str, Any],
        anomaly: dict[str, Any],
        historical_outbreak_rag: str | None = None,
        store: Any | None = None,
    ) -> dict[str, Any]:
        sources: list[dict[str, Any]] = []

        if historical_outbreak_rag and historical_outbreak_rag.strip():
            sources.append(
                {
                    "source": "user_supplied_historical_rag",
                    "title": "Historical outbreak context",
                    "text": historical_outbreak_rag.strip(),
                }
            )

        sources.extend(DISEASE_GROUNDING.get(alert.get("likely_disease"), DISEASE_GROUNDING["UNKNOWN CLUSTER"]))
        sources.extend(self._district_history(record, alert, store))

        return {
            "enabled": True,
            "strategy": "local_rag_trusted_guidance_and_sqlite_history",
            "source_count": len(sources),
            "sources": sources,
            "context_text": self._format_context(sources, anomaly),
        }

    def _district_history(
        self,
        record: dict[str, Any],
        alert: dict[str, Any],
        store: Any | None,
    ) -> list[dict[str, Any]]:
        if not store or not hasattr(store, "recent_alerts_for_district"):
            return []

        district = str(alert.get("district") or record.get("district") or "").strip()
        if not district:
            return []

        try:
            rows = store.recent_alerts_for_district(
                district=district,
                limit=self.max_history_items,
                exclude_alert_id=alert.get("alert_id"),
            )
        except Exception:
            return []

        history = []
        for row in rows:
            history.append(
                {
                    "source": "sqlite_surveillance_history",
                    "title": f"Previous {row.get('alert_level')} alert",
                    "text": (
                        f"{row.get('district')} had {row.get('alert_level')} risk "
                        f"for {row.get('likely_disease')} in week {row.get('week')} "
                        f"with score {row.get('risk_score')}."
                    ),
                    "alert_id": row.get("alert_id"),
                    "generated_at": row.get("generated_at"),
                }
            )
        return history

    @staticmethod
    def _format_context(sources: list[dict[str, Any]], anomaly: dict[str, Any]) -> str:
        if not sources:
            return "No grounding sources were available."

        triggered = ", ".join(anomaly.get("triggered_symptoms") or []) or "none"
        lines = [
            "Grounding context for DHO briefing:",
            f"Triggered symptoms: {triggered}.",
        ]
        for index, source in enumerate(sources, start=1):
            lines.append(
                f"{index}. [{source['source']}] {source['title']}: {source['text']}"
            )
        return "\n".join(lines)
