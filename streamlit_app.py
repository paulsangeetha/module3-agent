from __future__ import annotations

import hmac
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

MODULE1_ROOT = Path(__file__).resolve().parents[1] / "ArogyaModule1"
MODULE2_ROOT = Path(__file__).resolve().parents[1] / "ArogyaModule2"
for module_root in (MODULE1_ROOT, MODULE2_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from aarogya_module1 import Session as CitizenSession
from aarogya_module1 import handle_input as handle_citizen_input
from health_worker_ai import HealthWorkerAI
from notification import DHO_ACTIONS
from notification import DISEASE_TEXT
from notification import generate_citizen_advisory
from notification import generate_dho_mobile_message
from sarvam_gateway import SARVAM_MODEL_SELECTION
from sarvam_gateway import SarvamConfig
from sarvam_gateway import SarvamGateway
from storage import SurveillanceStore
from surveillance import DiseaseSurveillanceEngine


SAMPLE_DATA_PATH = Path("sample_weekly_data.json")


def load_sample_data() -> list[dict[str, Any]]:
    return json.loads(SAMPLE_DATA_PATH.read_text(encoding="utf-8"))


def parse_uploaded_json(uploaded_file: Any) -> list[dict[str, Any]] | dict[str, Any]:
    return json.loads(uploaded_file.getvalue().decode("utf-8"))


def normalize_payload(payload: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if "weekly_health_data" in payload:
        data = payload["weekly_health_data"]
        return data if isinstance(data, list) else [data]
    return [payload]


def risk_tone(score: int) -> str:
    if score >= 9:
        return "Critical"
    if score == 8:
        return "Warning"
    if score >= 6:
        return "Watch"
    if score > 4:
        return "Monitor"
    return "Normal"


def max_metric(metrics: dict[str, Any], suffix: str = "") -> str:
    numeric = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    if not numeric:
        return "-"
    key, value = max(numeric.items(), key=lambda item: item[1])
    return f"{key}: {value:.2f}{suffix}"


def signal_rows(signal_points: dict[str, Any]) -> list[dict[str, Any]]:
    labels = {
        "baseline_deviation": "Baseline deviation",
        "z_score": "Z-score",
        "ewma_trend": "EWMA trend",
        "opd_rate": "OPD-normalized rate",
        "lab_confirmation": "Lab confirmation",
        "field_notes": "ASHA field notes",
    }
    return [
        {"Signal": labels.get(key, key), "Points": value}
        for key, value in signal_points.items()
        if value
    ]


def result_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in results:
        anomaly = item.get("anomaly") or {}
        alert = item.get("alert") or {}
        classification_details = item.get("classification_details") or {}
        triggered = anomaly.get("triggered_symptoms") or []
        rows.append(
            {
                "District": item.get("district"),
                "Status": item.get("status"),
                "Risk Score": anomaly.get("risk_score", 0),
                "Tone": risk_tone(int(anomaly.get("risk_score", 0) or 0)),
                "Likely Disease": item.get("classification") or "-",
                "Classification Method": classification_details.get("method", "-"),
                "ML Confidence": classification_details.get("confidence", "-"),
                "Alert Level": alert.get("alert_level", "-"),
                "Triggered Symptoms": ", ".join(triggered) if triggered else "-",
                "Top Baseline Spike": max_metric(anomaly.get("baseline_deviation_%") or {}, "%"),
                "Top Z-score": max_metric(anomaly.get("z_scores") or {}),
                "Top EWMA Spike": max_metric(anomaly.get("ewma_deviation_%") or {}, "%"),
                "Top OPD Rate Spike": max_metric(anomaly.get("opd_rate_deviation_%") or {}, "%"),
            }
        )
    return rows


LANGUAGE_LABELS = {
    "english": "English",
    "tamil": "Tamil",
    "kannada": "Kannada",
    "auto": "Auto by state",
}


def load_module1_facilities() -> list[dict[str, Any]]:
    facilities_path = MODULE1_ROOT / "facilities.json"
    if not facilities_path.exists():
        return []
    return json.loads(facilities_path.read_text(encoding="utf-8"))


def module1_facility_rows(location: str, limit: int = 6) -> list[dict[str, Any]]:
    location = location.strip().lower()
    facilities = load_module1_facilities()
    matched = []
    for facility in facilities:
        searchable = " ".join(
            str(facility.get(key) or "")
            for key in ("name", "district", "taluk", "village", "address", "pincode")
        ).lower()
        if not location or location in searchable:
            matched.append(facility)
    if not matched:
        matched = facilities[:limit]
    return [
        {
            "Facility": facility.get("name", ""),
            "Type": facility.get("type", ""),
            "District": facility.get("district", ""),
            "Village/Taluk": facility.get("village") or facility.get("taluk") or "",
            "Phone": facility.get("phone") or "Not available",
            "Address": facility.get("address") or "",
        }
        for facility in matched[:limit]
    ]


def run_module1_request(
    *,
    user_input: str,
    language: str,
    location: str,
) -> None:
    session = CitizenSession(
        session_id=st.session_state.module1_session_id,
        user_type="citizen",
        active_module="module_1",
        detected_language=language,
        location=location,
    )
    response = handle_citizen_input(session, user_input)
    st.session_state.module1_messages.append(
        {
            "input": user_input,
            "response": response,
            "language": session.detected_language,
            "location": session.location,
        }
    )


def render_general_tab(*, use_sarvam: bool) -> None:
    st.subheader("How to Use Aarogya AI")
    st.caption("Choose the tab that matches the user. The preferred language and Sarvam API key are set from the sidebar.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### Citizen Health AI")
        st.write("Use this for hospital navigation, scheme eligibility, OPD appointment help, and maternal health reminders.")
    with col2:
        st.markdown("#### Health Worker AI")
        st.write("Use this for NHM protocol lookup, HMIS-ready patient record JSON, and referral level guidance.")
    with col3:
        st.markdown("#### Disease Surveillance AI")
        st.write("Use this for district weekly health data analysis, outbreak pattern detection, and DHO alerts.")

    st.markdown("#### Supported Languages")
    st.write("Aarogya AI supports English, Tamil, and Kannada. For Module 3 alerts, Tamil Nadu districts use Tamil and Karnataka districts use Kannada automatically.")

    st.markdown("#### Sarvam API")
    if use_sarvam:
        st.success("Sarvam API is configured from the sidebar.")
    else:
        st.info("Enter the Sarvam API key in the sidebar to enable live LLM, STT, TTS, and translation calls.")


def render_module1_tab(default_language: str) -> None:
    st.subheader("Citizen Health AI")
    st.caption("Module 1 handles hospitals, schemes, OPD appointments, and maternal health.")

    if "module1_session_id" not in st.session_state:
        st.session_state.module1_session_id = f"streamlit-citizen-{uuid.uuid4()}"
    if "module1_messages" not in st.session_state:
        st.session_state.module1_messages = []

    language = st.selectbox(
        "Detected language",
        ["english", "tamil", "kannada"],
        format_func=lambda item: LANGUAGE_LABELS[item],
        index=["english", "tamil", "kannada"].index(default_language),
        key="module1_language",
    )
    location = st.text_input("Village / taluk", value="sample village", key="module1_location")

    hospital_tab, scheme_tab, appointment_tab, maternal_tab = st.tabs(
        [
            "Hospital Navigation",
            "Scheme Eligibility",
            "OPD Appointment",
            "Maternal Health",
        ]
    )

    with hospital_tab:
        left, right = st.columns([1, 1])
        with left:
            user_input = st.text_area(
                "Citizen request",
                value=f"Where is the nearest PHC from {location}?",
                height=120,
                key="module1_input_hospital",
            )
            if st.button("Find Nearest Facility", type="primary", use_container_width=True):
                run_module1_request(
                    user_input=user_input,
                    language=language,
                    location=location,
                )
        with right:
            st.markdown("#### Facility Phone Numbers")
            rows = module1_facility_rows(location)
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.info("No local facility phone list is available.")
            st.info("For general health help, call 104.")

    with scheme_tab:
        left, right = st.columns([1, 1])
        with left:
            scheme = st.selectbox("Scheme", ["AB-PMJAY", "CMCHIS"], key="module1_scheme_name")
            state = st.selectbox("State", ["Tamil Nadu", "Karnataka"], key="module1_scheme_state")
            card = st.selectbox("Ration card", ["Priority", "Non-priority", "Unknown"], key="module1_scheme_card")
            income = st.number_input("Annual family income", min_value=0, value=200000, step=10000)
            secc = st.checkbox("SECC listed family", value=True)
            user_input = (
                f"Am I eligible for {scheme}? ration card {card}, annual income {income}, "
                f"state {state}, SECC listed {'yes' if secc else 'no'}."
            )
            if st.button("Check Eligibility", type="primary", use_container_width=True):
                run_module1_request(
                    user_input=user_input,
                    language=language,
                    location=location,
                )
        with right:
            st.markdown("#### Useful Phone Numbers")
            st.write("Health helpline: 104")
            st.write("Emergency ambulance: 108")
            st.caption("Scheme eligibility responses follow Module 1 rules and do not invent eligibility details.")

    with appointment_tab:
        left, right = st.columns([1, 1])
        with left:
            facility = st.text_input("Preferred facility", value="PHC", key="module1_appointment_facility")
            department = st.selectbox(
                "Department",
                ["General medicine", "Obstetrics", "Pediatrics", "Fever clinic"],
                key="module1_appointment_department",
            )
            date = st.date_input("Preferred date", key="module1_appointment_date")
            user_input = f"I want to book OPD appointment at {facility} for {department} on {date}."
            if st.button("Prepare OPD Request", type="primary", use_container_width=True):
                run_module1_request(
                    user_input=user_input,
                    language=language,
                    location=location,
                )
        with right:
            st.markdown("#### Facility Phone Numbers")
            rows = module1_facility_rows(location, limit=4)
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            st.info("For appointment guidance or urgent help, call 104 or visit the nearest PHC.")

    with maternal_tab:
        left, right = st.columns([1, 1])
        with left:
            topic = st.selectbox(
                "Topic",
                ["ANC checkup", "Child immunization", "JSY benefit", "PMMVY instalment"],
                key="module1_maternal_topic",
            )
            weeks = st.number_input("Weeks until next visit", min_value=1, max_value=40, value=4)
            user_input = f"I need help with {topic}. My next visit is due in {weeks} weeks."
            if st.button("Create Reminder Response", type="primary", use_container_width=True):
                run_module1_request(
                    user_input=user_input,
                    language=language,
                    location=location,
                )
        with right:
            st.markdown("#### Useful Phone Numbers")
            st.write("Health helpline: 104")
            st.write("Emergency ambulance: 108")
            st.info("For pregnancy danger signs or urgent child health concerns, contact the nearest PHC immediately.")

    st.markdown("#### Module 1 Output")
    status_left, status_right = st.columns(2)
    status_left.metric("Session", st.session_state.module1_session_id[:18])
    status_right.metric("Interactions", len(st.session_state.module1_messages))
    if not st.session_state.module1_messages:
        st.info("Run any Module 1 task to see the response here.")
    for message in reversed(st.session_state.module1_messages[-6:]):
        with st.container(border=True):
            st.caption(f"{LANGUAGE_LABELS.get(message['language'], message['language'])} | {message['location']}")
            st.write("Citizen:", message["input"])
            st.write("Aarogya AI:", message["response"])


def render_module2_tab(*, sarvam_api_key: str, default_session_id: str, default_language: str) -> None:
    st.subheader("Health Worker AI")
    st.caption("Module 2 supports ASHA workers, ANMs, and PHC nurses with protocols, records, and referrals.")

    module2 = HealthWorkerAI(sarvam_api_key=sarvam_api_key or None)
    if module2.sarvam_configured:
        st.success("Module 2 is using the shared Sarvam API key.")
    else:
        st.info("Module 2 will show deterministic local fallbacks until the shared Sarvam API key is entered.")

    protocol_tab, record_tab, referral_tab = st.tabs(
        ["Protocol Lookup", "Patient Record Update", "Referral Guidance"]
    )
    worker_roles = ["ASHA", "ANM", "Staff Nurse", "PHC Doctor"]
    language_options = ["english", "tamil", "kannada", "auto", "ta-IN", "kn-IN", "en-IN"]
    language_index = language_options.index(default_language)

    with protocol_tab:
        left, right = st.columns([1, 1])
        with left:
            worker_role = st.selectbox("Worker role", worker_roles, key="m2_protocol_role")
            language = st.selectbox("Language", language_options, index=language_index, key="m2_protocol_language")
            session_id = st.text_input("Session ID", value=default_session_id, key="m2_protocol_session")
            question = st.text_area(
                "Protocol question",
                value="What are the steps for antenatal danger sign counselling?",
                height=130,
                key="m2_protocol_question",
            )
            run_protocol = st.button("Search NHM Protocol", type="primary", key="m2_protocol_run")
        with right:
            if run_protocol:
                result = module2.protocol_lookup(
                    question=question,
                    worker_role=worker_role,
                    session_id=session_id,
                    language=language,
                )
                st.markdown(result.response)
                if result.payload.get("citations"):
                    st.caption("Citations")
                    st.dataframe(result.payload["citations"], use_container_width=True, hide_index=True)

    with record_tab:
        left, right = st.columns([1, 1])
        with left:
            worker_role = st.selectbox("Worker role", worker_roles, key="m2_record_role")
            language = st.selectbox("Audio / transcript language", language_options, index=language_index, key="m2_record_language")
            session_id = st.text_input("Session ID", value=default_session_id, key="m2_record_session")
            uploaded_audio = st.file_uploader(
                "Upload patient visit audio for Sarvam-2 STT",
                type=["wav", "mp3", "m4a", "webm"],
                key="m2_record_audio",
            )
            transcript = st.text_area(
                "Or paste transcribed input",
                value="Patient name Meena, age 32, female, village Hunsur, fever for two days, temperature 100 F, follow up tomorrow.",
                height=140,
                key="m2_record_transcript",
            )
            run_record = st.button("Generate HMIS JSON", type="primary", key="m2_record_run")
        with right:
            if run_record:
                audio_bytes = uploaded_audio.getvalue() if uploaded_audio else None
                audio_name = uploaded_audio.name if uploaded_audio else "patient_recording.wav"
                result = module2.voice_record_update(
                    transcribed_input=transcript,
                    worker_role=worker_role,
                    session_id=session_id,
                    language=language,
                    audio_bytes=audio_bytes,
                    audio_name=audio_name,
                )
                payload = result.payload
                st.caption("Transcript")
                st.write(payload.get("transcript", ""))
                if payload.get("follow_up_question"):
                    st.warning(payload["follow_up_question"])
                st.json(payload.get("patient_record", {}))

    with referral_tab:
        left, right = st.columns([1, 1])
        with left:
            worker_role = st.selectbox("Worker role", worker_roles, key="m2_referral_role")
            language = st.selectbox("Language", language_options, index=language_index, key="m2_referral_language")
            session_id = st.text_input("Session ID", value=default_session_id, key="m2_referral_session")
            symptoms = st.text_area(
                "Patient condition",
                value="Pregnant woman with severe headache and blurred vision.",
                height=130,
                key="m2_referral_symptoms",
            )
            run_referral = st.button("Get Referral Guidance", type="primary", key="m2_referral_run")
        with right:
            if run_referral:
                result = module2.referral_guidance(
                    symptoms=symptoms,
                    worker_role=worker_role,
                    session_id=session_id,
                    language=language,
                    patient_context={},
                )
                st.metric("Decision", result.payload["decision"])
                st.write(f"Reason: {result.payload['reason']}")
                if result.payload.get("action"):
                    st.info(f"Action: {result.payload['action']}")


def alert_language_choice(value: str) -> tuple[str, list[str]]:
    choices = {
        "Auto by state": ("tamil", ["tamil", "kannada"]),
        "Tamil": ("tamil", ["tamil"]),
        "Kannada": ("kannada", ["kannada"]),
        "English": ("english", ["english"]),
    }
    return choices[value]


def module3_alert_languages(records: list[dict[str, Any]], fallback_language: str) -> tuple[str, list[str]]:
    languages: list[str] = []
    for record in records:
        state = str(record.get("state") or "").strip().lower()
        if state == "tamil nadu":
            language = "tamil"
        elif state == "karnataka":
            language = "kannada"
        else:
            language = fallback_language
        if language not in languages:
            languages.append(language)
    if not languages:
        languages.append(fallback_language)
    return languages[0], languages


def apply_state_language_filter(result: dict[str, Any], fallback_language: str) -> dict[str, Any]:
    for item in result.get("results", []):
        preferred = state_alert_language(item, f"auto:{fallback_language}")

        variants = item.get("tts_variants") or {}
        if preferred in variants:
            item["tts_text"] = variants[preferred]
            item["tts_variants"] = {preferred: variants[preferred]}

        sarvam_ai = item.get("sarvam_ai") or {}
        audio_variants = sarvam_ai.get("tts_audio_variants") or {}
        if preferred in audio_variants:
            sarvam_ai["tts_audio_variants"] = {preferred: audio_variants[preferred]}
            sarvam_ai["tts_audio"] = audio_variants[preferred]
    return result


def state_alert_language(item_or_alert: dict[str, Any], selected_language: str) -> str:
    fallback_language = "english"
    if selected_language.startswith("auto:"):
        fallback_language = selected_language.split(":", 1)[1] or "english"
        selected_language = "auto"

    if selected_language != "auto":
        return selected_language

    alert = item_or_alert.get("alert") or item_or_alert
    state = str(alert.get("state") or "").strip().lower()
    if state == "karnataka":
        return "kannada"
    if state == "tamil nadu":
        return "tamil"
    return fallback_language


def render_result_card(
    item: dict[str, Any],
    *,
    selected_language: str,
    autoplay_audio: bool = False,
) -> None:
    anomaly = item.get("anomaly") or {}
    alert = item.get("alert")
    display_language = state_alert_language(item, selected_language)
    tts_variants = item.get("tts_variants") or {}
    tts_text = tts_variants.get(display_language) or item.get("tts_text")
    insufficient = item.get("insufficient_data_message")
    score = int(anomaly.get("risk_score", 0) or 0)

    with st.container(border=True):
        left, middle, right = st.columns([2, 1, 1])
        left.subheader(str(item.get("district", "Unknown district")))
        middle.metric("Risk", score)
        right.metric("Level", (alert or {}).get("alert_level", risk_tone(score)))

        if insufficient:
            st.warning(insufficient)
            return

        classification_details = item.get("classification_details") or {}
        method = classification_details.get("method", "unknown")
        confidence = classification_details.get("confidence")
        confidence_text = f" | ML confidence: {confidence}" if confidence is not None else ""
        st.caption(
            f"Classification: {item.get('classification') or 'No outbreak pattern'} "
            f"| Method: {method}{confidence_text}"
        )

        triggered = anomaly.get("triggered_symptoms") or []
        if triggered:
            st.write("Key signals:", ", ".join(triggered))

        evidence_columns = st.columns(4)
        evidence_columns[0].metric(
            "Baseline Spike",
            max_metric(anomaly.get("baseline_deviation_%") or {}, "%"),
        )
        evidence_columns[1].metric("Z-score", max_metric(anomaly.get("z_scores") or {}))
        evidence_columns[2].metric(
            "EWMA Spike",
            max_metric(anomaly.get("ewma_deviation_%") or {}, "%"),
        )
        evidence_columns[3].metric(
            "OPD Rate Spike",
            max_metric(anomaly.get("opd_rate_deviation_%") or {}, "%"),
        )

        signal_points = anomaly.get("signal_points") or {}
        if signal_points:
            signal_data = signal_rows(signal_points)
            if signal_data:
                st.caption("Risk score evidence")
                st.bar_chart(signal_data, x="Signal", y="Points")

        probabilities = classification_details.get("probabilities") or {}
        if probabilities:
            probability_rows = [
                {"Disease": disease, "Probability": probability}
                for disease, probability in sorted(
                    probabilities.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ]
            st.caption("ML disease probabilities")
            st.bar_chart(probability_rows, x="Disease", y="Probability")

        if alert:
            st.write(alert["anomaly_summary"])
            localized_action = DHO_ACTIONS[display_language].get(
                alert["alert_level"],
                alert["recommended_action"],
            )
            st.write(localized_action)
            if alert.get("ai_briefing"):
                st.info(alert["ai_briefing"])

            with st.expander("Alert JSON"):
                st.json(alert)

        if tts_text:
            with st.expander(f"DHO TTS Text ({LANGUAGE_LABELS.get(display_language, display_language)})"):
                st.write(tts_text)

        sarvam_ai = item.get("sarvam_ai") or {}
        grounding = sarvam_ai.get("grounding") or {}
        if grounding:
            with st.expander("Grounding"):
                st.caption(
                    f"{grounding.get('strategy')} | {grounding.get('source_count', 0)} sources"
                )
                st.write(grounding.get("context_text"))

        audio_variants = sarvam_ai.get("tts_audio_variants") or {}
        selected_audio = audio_variants.get(display_language) or sarvam_ai.get("tts_audio", {})
        if selected_audio.get("path"):
            st.audio(selected_audio["path"], autoplay=autoplay_audio)

        if sarvam_ai.get("briefing_error") or sarvam_ai.get("translation_error"):
            with st.expander("Sarvam Diagnostics"):
                st.json(sarvam_ai)


def compact_surveillance_context(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    context = []
    for item in results:
        anomaly = item.get("anomaly") or {}
        alert = item.get("alert") or {}
        context.append(
            {
                "district": item.get("district"),
                "state": alert.get("state") or "",
                "status": item.get("status"),
                "risk_score": anomaly.get("risk_score", 0),
                "alert_level": alert.get("alert_level", "NO ALERT"),
                "likely_disease": item.get("classification") or "-",
                "triggered_symptoms": anomaly.get("triggered_symptoms") or [],
                "recommended_action": alert.get("recommended_action", ""),
            }
        )
    return context


def local_surveillance_answer(
    question: str,
    results: list[dict[str, Any]],
    language: str,
) -> str:
    alerts = [item for item in results if item.get("alert")]
    critical = [
        item for item in alerts if (item.get("alert") or {}).get("alert_level") == "CRITICAL"
    ]

    def disease_name(item: dict[str, Any]) -> str:
        classification = item.get("classification") or "UNKNOWN CLUSTER"
        return DISEASE_TEXT[language].get(classification, classification)

    status_lines = []
    for item in results:
        anomaly = item.get("anomaly") or {}
        alert = item.get("alert") or {}
        level = alert.get("alert_level", "NO ALERT")
        disease = disease_name(item) if alert else "-"
        status_lines.append(
            f"{item.get('district')}: {level}, score {anomaly.get('risk_score', 0)}, {disease}"
        )

    lowered = question.lower()
    wants_status = any(term in lowered for term in ["status", "each district", "all district", "district"])

    if language == "tamil":
        if not alerts:
            return "இந்த வாரம் ஆதாரபூர்வமான நோய் பரவல் எச்சரிக்கை இல்லை."
        header = (
            f"இந்த வாரம் {len(alerts)} மாவட்டங்களில் எச்சரிக்கை உள்ளது; "
            f"{len(critical)} மாவட்டங்கள் CRITICAL நிலையில் உள்ளன."
        )
        details = "\n".join(status_lines if wants_status else status_lines[:5])
        return f"{header}\n{details}"

    if language == "kannada":
        if not alerts:
            return "ಈ ವಾರ ಸಾಕ್ಷ್ಯಾಧಾರಿತ ರೋಗ ಹರಡುವಿಕೆ ಎಚ್ಚರಿಕೆ ಇಲ್ಲ."
        header = (
            f"ಈ ವಾರ {len(alerts)} ಜಿಲ್ಲೆಗಳಲ್ಲಿ ಎಚ್ಚರಿಕೆ ಇದೆ; "
            f"{len(critical)} ಜಿಲ್ಲೆಗಳು CRITICAL ಮಟ್ಟದಲ್ಲಿವೆ."
        )
        details = "\n".join(status_lines if wants_status else status_lines[:5])
        return f"{header}\n{details}"

    if not alerts:
        return "No evidence-based outbreak alert was generated this week."
    header = (
        f"There are {len(alerts)} alert district(s) this week; "
        f"{len(critical)} are CRITICAL."
    )
    details = "\n".join(status_lines if wants_status else status_lines[:5])
    return f"{header}\n{details}"


def surveillance_assistant_answer(
    *,
    question: str,
    results: list[dict[str, Any]],
    language: str,
    sarvam_gateway: SarvamGateway,
    use_sarvam: bool,
) -> str:
    if use_sarvam and sarvam_gateway.is_configured:
        try:
            response = sarvam_gateway.surveillance_query(
                question=question,
                district_context=compact_surveillance_context(results),
                language=language,
            )
            if response:
                return response
        except RuntimeError as exc:
            return (
                local_surveillance_answer(question, results, language)
                + f"\n\nSarvam query fallback: {exc}"
            )
    return local_surveillance_answer(question, results, language)


def render_district_details_tab(
    results: list[dict[str, Any]],
    *,
    sarvam_gateway: SarvamGateway,
    use_sarvam: bool,
) -> None:
    st.subheader("District Details and Proactive Response")
    st.caption("Ask about outbreaks, risk districts, or the status of each district using text or voice.")

    if "module3_query" not in st.session_state:
        st.session_state.module3_query = "Are there any outbreaks? Tell me the status of each district."
    if "module3_answer" not in st.session_state:
        st.session_state.module3_answer = ""
    if "module3_transcript" not in st.session_state:
        st.session_state.module3_transcript = ""

    left, right = st.columns([1, 1])
    with left:
        response_language = st.selectbox(
            "Response language",
            ["english", "tamil", "kannada"],
            format_func=lambda item: LANGUAGE_LABELS[item],
            key="module3_response_language",
        )
        voice_file = st.file_uploader(
            "Voice question for Sarvam STT",
            type=["wav", "mp3", "m4a", "webm"],
            key="module3_voice_question",
        )
        if st.button("Transcribe Voice Question", disabled=not use_sarvam or voice_file is None):
            try:
                transcript = sarvam_gateway.transcribe_audio_bytes(
                    voice_file.getvalue(),
                    voice_file.name,
                    response_language,
                )
                st.session_state.module3_transcript = transcript
                st.session_state.module3_query = transcript or st.session_state.module3_query
            except RuntimeError as exc:
                st.error(str(exc))

        question = st.text_area(
            "Ask Module 3",
            value=st.session_state.module3_query,
            height=120,
            key="module3_question_input",
        )
        speak_response = st.checkbox(
            "Generate voice reply with Sarvam TTS",
            value=False,
            disabled=not use_sarvam,
        )
        if st.button("Get Proactive Response", type="primary"):
            st.session_state.module3_query = question
            st.session_state.module3_answer = surveillance_assistant_answer(
                question=question,
                results=results,
                language=response_language,
                sarvam_gateway=sarvam_gateway,
                use_sarvam=use_sarvam,
            )
            st.session_state.module3_answer_audio = None
            if speak_response and sarvam_gateway.is_configured:
                audio_path = Path("audio_alerts") / f"module3-query-{response_language}.wav"
                st.session_state.module3_answer_audio = sarvam_gateway.synthesize_alert_audio(
                    st.session_state.module3_answer,
                    response_language,
                    audio_path,
                )

    with right:
        if st.session_state.module3_transcript:
            st.caption("Transcribed voice question")
            st.info(st.session_state.module3_transcript)
        if st.session_state.module3_answer:
            st.markdown("#### Response")
            st.write(st.session_state.module3_answer)
            audio_info = st.session_state.get("module3_answer_audio") or {}
            if audio_info.get("path"):
                st.audio(audio_info["path"])
        else:
            st.info("Ask a question such as: Are there any outbreaks? Which districts are critical? Tell me the status of each district.")

    st.markdown("#### District Status")
    st.dataframe(compact_surveillance_context(results), use_container_width=True, hide_index=True)


def render_notification_workflow(
    alert: dict[str, Any],
    *,
    store: SurveillanceStore,
    selected_language: str,
) -> None:
    display_language = state_alert_language(alert, selected_language)
    dho_message = generate_dho_mobile_message(alert, display_language)
    citizen_message = generate_citizen_advisory(alert, display_language)

    st.caption("DHO mobile alert")
    st.write(dho_message)
    dho_key = f"dho-console-{alert['alert_id']}-{display_language}"
    if st.button("Log DHO Alert", key=dho_key):
        notification_id = store.save_notification(
            alert_id=alert["alert_id"],
            district=alert["district"],
            audience="dho",
            channel="dashboard",
            language=display_language,
            status="dho_alert_logged",
            message=dho_message,
            metadata={"approved_by_dho_code": True, "real_send": False},
        )
        st.success(f"DHO alert logged in notification outbox #{notification_id}.")

    st.caption("Citizen advisory")
    st.write(citizen_message)
    citizen_key = f"citizen-console-{alert['alert_id']}-{display_language}"
    approve_disabled = alert.get("alert_level") != "CRITICAL"
    if st.button("Approve Citizen Alert", key=citizen_key, disabled=approve_disabled):
        notification_id = store.save_notification(
            alert_id=alert["alert_id"],
            district=alert["district"],
            audience="citizens",
            channel="citizen_advisory_queue",
            language=display_language,
            status="approved_for_citizen_alert",
            message=citizen_message,
            metadata={
                "approved_by_dho_code": True,
                "mass_send": False,
                "real_send": False,
                "requires_sms_gateway_before_real_broadcast": True,
            },
        )
        st.success(
            f"Citizen advisory approved in outbox #{notification_id}. "
            "No real citizen SMS was sent."
        )
    if alert.get("alert_level") != "CRITICAL":
        st.caption("Citizen alert approval is enabled only for CRITICAL alerts.")


def render_dho_console(
    results: list[dict[str, Any]],
    *,
    store: SurveillanceStore,
    selected_language: str,
) -> None:
    expected_code = os.getenv("DHO_ACCESS_CODE", "demo-dho-104")
    access_code = st.text_input("DHO access code", type="password")
    if not os.getenv("DHO_ACCESS_CODE"):
        st.caption("Prototype access code: demo-dho-104")

    if not access_code:
        st.info("Enter DHO access code to enable SMS controls.")
        return
    if not hmac.compare_digest(access_code, expected_code):
        st.error("Invalid DHO access code.")
        return

    st.success("DHO console unlocked.")
    st.info("This prototype logs DHO and citizen alert approvals. No real SMS is sent.")
    critical_alerts = [
        item for item in results if (item.get("alert") or {}).get("alert_level") == "CRITICAL"
    ]
    st.metric("Critical Alerts Requiring Review", len(critical_alerts))

    if not critical_alerts:
        st.info("No CRITICAL alerts available for citizen SMS approval.")
        return

    for item in critical_alerts:
        alert = item["alert"]
        with st.container(border=True):
            st.subheader(f"{alert['district']} - {alert['likely_disease']}")
            st.caption(f"Alert ID: {alert['alert_id']} | Risk score: {alert['risk_score']}")
            render_notification_workflow(
                alert,
                store=store,
                selected_language=selected_language,
            )


def render_database_tab(store: SurveillanceStore) -> None:
    counts = store.counts()
    stats = st.columns(5)
    stats[0].metric("Stored Runs", counts["runs"])
    stats[1].metric("Stored Records", counts["records"])
    stats[2].metric("Stored Alerts", counts["alerts"])
    stats[3].metric("Critical Alerts", counts["critical_alerts"])
    stats[4].metric("Notifications", counts["notifications"])

    st.subheader("Recent Runs")
    runs = store.recent_runs(limit=10)
    if runs:
        st.dataframe(runs, use_container_width=True, hide_index=True)
    else:
        st.info("No stored runs yet.")

    st.subheader("Recent Alerts")
    alerts = store.recent_alerts(limit=20)
    if alerts:
        st.dataframe(alerts, use_container_width=True, hide_index=True)
    else:
        st.info("No stored alerts yet.")

    st.subheader("Notification Outbox")
    notifications = store.recent_notifications(limit=20)
    if notifications:
        st.dataframe(notifications, use_container_width=True, hide_index=True)
    else:
        st.info("No notification events yet.")


def main() -> None:
    st.set_page_config(page_title="Aarogya AI Module 3", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(135deg, #f4fbf7, #eef7ff); color: #21352c; }
        .block-container { padding-top: 1.4rem; }
        h1, h2, h3, h4, h5, h6, p, label, span, div { color: #21352c; }
        h1, h2, h3 { color: #174f3f; }
        section[data-testid="stSidebar"] { background: linear-gradient(180deg, #dff3eb, #f7fbf7); border-right: 1px solid #c9e6da; }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span { color: #234238; }
        div[data-testid="stMetric"] {
            border: 1px solid #c9e6da;
            border-radius: 8px;
            padding: 0.7rem 0.9rem;
            background: #ffffff;
            box-shadow: 0 8px 22px rgba(39, 84, 69, 0.08);
        }
        div[data-testid="stMetric"] label { color: #3d7f6a; }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #174f3f; }
        .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
        .stTabs [data-baseweb="tab"],
        .stTabs button[role="tab"] {
            border-radius: 8px;
            background: #ffffff !important;
            color: #245244 !important;
            border: 1px solid #c9e6da;
        }
        .stTabs [data-baseweb="tab"] p,
        .stTabs button[role="tab"] p,
        .stTabs [data-baseweb="tab"] span,
        .stTabs button[role="tab"] span {
            color: #245244 !important;
        }
        .stTabs [aria-selected="true"],
        .stTabs button[role="tab"][aria-selected="true"] {
            background: #2e8b73 !important;
            color: #ffffff !important;
            border: 1px solid #2e8b73;
        }
        .stTabs [aria-selected="true"] p,
        .stTabs button[role="tab"][aria-selected="true"] p,
        .stTabs [aria-selected="true"] span,
        .stTabs button[role="tab"][aria-selected="true"] span {
            color: #ffffff !important;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea {
            background: #ffffff;
            color: #21352c;
            border: 1px solid #b8d8cd;
        }
        div[data-testid="stTextInput"] input::placeholder,
        div[data-testid="stTextArea"] textarea::placeholder {
            color: #74877f;
        }
        div[data-testid="stFileUploader"] section {
            background: #ffffff;
            border-color: #b8d8cd;
        }
        div[data-testid="stDataFrame"] div,
        div[data-testid="stTable"] div {
            color: #21352c;
        }
        div[data-baseweb="select"] > div {
            background: #ffffff;
            border: 1px solid #b8d8cd;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] svg {
            color: #21352c;
            fill: #2e8b73;
        }
        div[role="listbox"],
        ul[role="listbox"] {
            background: #ffffff;
            border: 1px solid #b8d8cd;
        }
        div[role="option"],
        li[role="option"] {
            background: #ffffff;
            color: #21352c;
        }
        div[role="option"]:hover,
        li[role="option"]:hover,
        div[aria-selected="true"][role="option"],
        li[aria-selected="true"][role="option"] {
            background: #e3f4ee;
            color: #174f3f;
        }
        div[data-testid="stAlert"] {
            background: #fff8df;
            color: #3d3420;
            border: 1px solid #f1df9a;
        }
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] span,
        div[data-testid="stAlert"] div {
            color: #3d3420;
        }
        .stButton button {
            background: #2e8b73;
            color: #ffffff;
            border: 1px solid #2e8b73;
            border-radius: 8px;
        }
        .stButton button:hover {
            background: #246f5c;
            color: #ffffff;
            border-color: #246f5c;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Aarogya AI")
    general_tab, module1_tab, module2_tab, module3_tab = st.tabs(
        [
            "General",
            "Citizen Health AI",
            "Health Worker AI",
            "Disease Surveillance AI",
        ]
    )
    base_config = SarvamConfig.from_env()

    with st.sidebar:
        st.header("Sarvam API")
        sarvam_api_key = st.text_input(
            "Sarvam API key",
            type="password",
            value="",
            placeholder="Enter Sarvam API key",
            help="All live LLM, translation, and TTS calls in this dashboard use Sarvam AI only.",
        )
        effective_sarvam_key = sarvam_api_key.strip() or (base_config.api_key or "")
        use_sarvam = bool(effective_sarvam_key)
        if use_sarvam:
            st.success("Sarvam AI enabled for briefing, translation, and TTS.")
        else:
            st.info("Enter a Sarvam API key to enable live Sarvam briefing, translation, and TTS.")

        st.header("Language")
        preferred_language = st.selectbox(
            "Preferred language",
            ["english", "tamil", "kannada"],
            format_func=lambda item: LANGUAGE_LABELS[item],
            help="Used as the default language for Module 1 and Module 2. Module 3 still uses Tamil for Tamil Nadu and Kannada for Karnataka.",
        )

        fallback_language = preferred_language
        display_language = f"auto:{fallback_language}"
        st.caption("Tamil Nadu alerts use Tamil. Karnataka alerts use Kannada. Other states use the preferred language above.")

        with st.expander("Sarvam models used"):
            for capability, details in SARVAM_MODEL_SELECTION.items():
                st.write(f"**{capability}**: `{details['model']}`")
                st.caption(details["why"])

    session_id = "streamlit-demo-session"
    use_grounding = True
    generate_audio = False
    autoplay_audio = False
    historical_rag = ""

    sarvam_gateway = SarvamGateway(base_config)
    if effective_sarvam_key:
        sarvam_gateway = SarvamGateway(
            SarvamConfig(
                api_key=effective_sarvam_key,
                base_url=base_config.base_url,
                chat_model=base_config.chat_model,
                translate_model=base_config.translate_model,
                tts_model=base_config.tts_model,
                tts_speaker=base_config.tts_speaker,
            )
        )

    store = SurveillanceStore()
    engine = DiseaseSurveillanceEngine(sarvam_gateway=sarvam_gateway, store=store)

    if use_sarvam and not sarvam_gateway.is_configured:
        st.warning("Sarvam AI is enabled, but no API key is configured.")

    with general_tab:
        render_general_tab(
            use_sarvam=use_sarvam,
        )

    with module1_tab:
        render_module1_tab(preferred_language)

    with module2_tab:
        render_module2_tab(
            sarvam_api_key=effective_sarvam_key,
            default_session_id=session_id.strip() or "streamlit-demo-session",
            default_language=preferred_language,
        )

    with module3_tab:
        st.subheader("Disease Surveillance AI")
        try:
            payload = load_sample_data()
            records = normalize_payload(payload)
        except Exception as exc:
            st.error(f"Unable to load JSON: {exc}")
            return

        st.caption(f"Source: built-in sample weekly data for {len(records)} districts")
        analyze = st.button("Analyze District Data", type="primary", use_container_width=True)
        language, alert_languages = module3_alert_languages(records, fallback_language)
        cached_result = st.session_state.get("module3_last_result")
        cached_count = len((cached_result or {}).get("results", []))

        if analyze or "module3_last_result" not in st.session_state or cached_count != len(records):
            st.session_state.module3_last_result = engine.process_weekly_data(
                records,
                current_week=None,
                dho_language=language,
                alert_languages=alert_languages,
                session_id=session_id,
                use_sarvam=use_sarvam,
                generate_audio=generate_audio,
                historical_outbreak_rag=historical_rag or None,
                use_grounding=use_grounding,
            )
            st.session_state.module3_last_result = apply_state_language_filter(
                st.session_state.module3_last_result,
                fallback_language,
            )

        st.session_state.module3_last_result = apply_state_language_filter(
            st.session_state.module3_last_result,
            fallback_language,
        )
        result = st.session_state.module3_last_result
        results = result["results"]
        alerts = [item for item in results if item.get("alert")]
        critical = [
            item
            for item in results
            if (item.get("alert") or {}).get("alert_level") == "CRITICAL"
        ]

        top = st.columns(5)
        top[0].metric("Districts", len(results))
        top[1].metric("Alerts", len(alerts))
        top[2].metric("Critical", len(critical))
        top[3].metric("Session", result["session_id"][:8])
        top[4].metric("Alert Lang", "State auto")

        details_tab, alerts_tab, dho_tab, database_tab, raw_tab = st.tabs(
            ["District Details", "Alerts", "DHO Console", "Database", "Raw Output"]
        )

        with details_tab:
            render_district_details_tab(
                results,
                sarvam_gateway=sarvam_gateway,
                use_sarvam=use_sarvam,
            )

            st.markdown("#### Risk Overview")
            rows = result_rows(results)
            st.dataframe(rows, use_container_width=True, hide_index=True)

            chart_rows = [
                {
                    "district": row["District"],
                    "risk_score": row["Risk Score"],
                }
                for row in rows
            ]
            if chart_rows:
                st.bar_chart(chart_rows, x="district", y="risk_score")

            signal_totals: dict[str, int | float] = {}
            for item in results:
                signal_points = (item.get("anomaly") or {}).get("signal_points") or {}
                for key, value in signal_points.items():
                    signal_totals[key] = signal_totals.get(key, 0) + value
            total_rows = signal_rows(signal_totals)
            if total_rows:
                st.subheader("Signal Contribution Across Districts")
                st.bar_chart(total_rows, x="Signal", y="Points")

        with alerts_tab:
            for index, item in enumerate(results):
                render_result_card(
                    item,
                    selected_language=display_language,
                    autoplay_audio=autoplay_audio and index == 0,
                )

        with dho_tab:
            render_dho_console(results, store=store, selected_language=display_language)

        with database_tab:
            render_database_tab(store)

        with raw_tab:
            st.json(result)


if __name__ == "__main__":
    main()
