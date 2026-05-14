from __future__ import annotations

import base64
import json
import os
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SARVAM_MODEL_SELECTION = {
    "dho_briefing_llm": {
        "model": "sarvam-105b",
        "why": "Flagship chat model for high-quality multilingual reasoning and officer-facing summaries.",
    },
    "cost_optimized_llm": {
        "model": "sarvam-30b",
        "why": "Balanced cost and performance for later high-volume Q&A or routine summaries.",
    },
    "translation": {
        "model": "sarvam-translate:v1",
        "why": "Formal translation across all 22 scheduled Indian languages, suitable for official health alerts.",
    },
    "text_to_speech": {
        "model": "bulbul:v3",
        "why": "Latest Sarvam TTS model with Indian language support and natural DHO alert voices.",
    },
    "speech_to_text_future": {
        "model": "saaras:v3",
        "why": "Future ASHA/DHO voice-note ingestion with transcription, translation, and code-mixed modes.",
    },
}

LANGUAGE_CODES = {
    "english": "en-IN",
    "tamil": "ta-IN",
    "kannada": "kn-IN",
}


@dataclass(frozen=True)
class SarvamConfig:
    api_key: str | None = None
    base_url: str = "https://api.sarvam.ai"
    chat_model: str = "sarvam-105b"
    translate_model: str = "sarvam-translate:v1"
    tts_model: str = "bulbul:v3"
    tts_speaker: str = "shubh"

    @classmethod
    def from_env(cls) -> "SarvamConfig":
        return cls(
            api_key=os.getenv("SARVAM_API_KEY") or os.getenv("SARVAM_API_SUBSCRIPTION_KEY"),
            base_url=os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai").rstrip("/"),
            chat_model=os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b"),
            translate_model=os.getenv("SARVAM_TRANSLATE_MODEL", "sarvam-translate:v1"),
            tts_model=os.getenv("SARVAM_TTS_MODEL", "bulbul:v3"),
            tts_speaker=os.getenv("SARVAM_TTS_SPEAKER", "shubh"),
        )


class SarvamGateway:
    def __init__(self, config: SarvamConfig | None = None):
        self.config = config or SarvamConfig.from_env()

    @property
    def is_configured(self) -> bool:
        return bool(self.config.api_key)

    def manifest(self) -> dict[str, Any]:
        return {
            "provider": "Sarvam AI",
            "configured": self.is_configured,
            "models": SARVAM_MODEL_SELECTION,
        }

    def translate_text(self, text: str, target_language: str, source_language: str = "english") -> str:
        if target_language == source_language or not text.strip():
            return text
        if not self.is_configured:
            return text

        payload = {
            "input": text,
            "source_language_code": LANGUAGE_CODES[source_language],
            "target_language_code": LANGUAGE_CODES[target_language],
            "model": self.config.translate_model,
            "mode": "formal",
            "enable_preprocessing": True,
        }
        response = self._post_json("/translate", payload, auth_mode="subscription")
        return str(response.get("translated_text") or response.get("output") or text)

    def dho_briefing(
        self,
        alert: dict[str, Any],
        anomaly: dict[str, Any],
        historical_context: str | None,
        language: str,
    ) -> str | None:
        if not self.is_configured:
            return None

        prompt = {
            "task": "Create a concise DHO surveillance briefing.",
            "hard_rules": [
                "Do not diagnose individual patients.",
                "Do not invent diseases, drugs, dosages, field facts, or eligibility rules.",
                "Use only the provided alert, anomaly, and historical context.",
                "Mention field verification when uncertainty remains.",
                "Keep the response under 5 sentences.",
            ],
            "output_language": language,
            "alert": alert,
            "anomaly": anomaly,
            "historical_context": historical_context or "No historical outbreak context supplied.",
        }
        response = self._post_json(
            "/v1/chat/completions",
            {
                "model": self.config.chat_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are Aarogya AI Module 3 for District Health Officers.",
                    },
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
                "temperature": 0.2,
                "max_tokens": 350,
            },
            auth_mode="bearer",
        )
        choices = response.get("choices") or []
        if not choices:
            return None
        message = choices[0].get("message") or {}
        return message.get("content")

    def surveillance_query(
        self,
        question: str,
        district_context: list[dict[str, Any]],
        language: str,
    ) -> str | None:
        if not self.is_configured:
            return None

        prompt = {
            "task": "Answer a DHO question about current district surveillance status.",
            "hard_rules": [
                "Use only the provided district_context.",
                "Do not invent districts, diseases, case counts, drugs, or dosages.",
                "Do not diagnose individual patients.",
                "If asked about outbreaks, summarize alert districts and risk levels.",
                "If asked for district status, include every district in the context.",
                "Keep the answer concise and operational.",
            ],
            "output_language": language,
            "question": question,
            "district_context": district_context,
        }
        response = self._post_json(
            "/v1/chat/completions",
            {
                "model": self.config.chat_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are Aarogya AI Module 3 for proactive district surveillance.",
                    },
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
                "temperature": 0.1,
                "max_tokens": 450,
            },
            auth_mode="bearer",
        )
        choices = response.get("choices") or []
        if not choices:
            return None
        message = choices[0].get("message") or {}
        return message.get("content")

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        filename: str,
        language: str = "english",
    ) -> str:
        if not self.is_configured:
            return ""

        boundary = f"----AarogyaSarvam{uuid.uuid4().hex}"
        language_code = LANGUAGE_CODES.get(language, language)
        fields = {
            "model": os.getenv("SARVAM_STT_MODEL", "sarvam-2"),
            "language_code": language_code,
        }
        body = self._multipart_body(
            boundary=boundary,
            fields=fields,
            file_field="file",
            filename=filename or "voice_question.wav",
            file_content=audio_bytes,
        )
        request = urllib.request.Request(
            f"{self.config.base_url}/speech-to-text",
            data=body,
            headers={
                "api-subscription-key": str(self.config.api_key),
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Sarvam STT error {exc.code}: {body_text}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Sarvam STT request failed: {exc.reason}") from exc

        return str(
            payload.get("transcript")
            or payload.get("text")
            or payload.get("transcribed_text")
            or ""
        )

    def synthesize_alert_audio(
        self,
        text: str,
        language: str,
        output_path: Path,
    ) -> dict[str, Any]:
        if not self.is_configured:
            return {"status": "skipped", "reason": "SARVAM_API_KEY is not set"}

        payload = {
            "text": text,
            "target_language_code": LANGUAGE_CODES[language],
            "model": self.config.tts_model,
            "speaker": self.config.tts_speaker,
            "enable_preprocessing": True,
            "pace": 0.95,
            "audio_format": "wav",
        }
        response = self._post_json("/text-to-speech", payload, auth_mode="subscription")
        audio_text = self._first_audio_payload(response)
        if not audio_text:
            return {"status": "error", "reason": "Sarvam TTS response did not include audio"}

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(base64.b64decode(audio_text))
        return {
            "status": "created",
            "path": str(output_path),
            "model": self.config.tts_model,
            "speaker": self.config.tts_speaker,
        }

    def _post_json(self, endpoint: str, payload: dict[str, Any], *, auth_mode: str) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if auth_mode == "bearer":
            headers["Authorization"] = f"Bearer {self.config.api_key}"
            headers["api-subscription-key"] = str(self.config.api_key)
        else:
            headers["api-subscription-key"] = str(self.config.api_key)

        request = urllib.request.Request(
            f"{self.config.base_url}{endpoint}",
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Sarvam API error {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Sarvam API request failed: {exc.reason}") from exc

    @staticmethod
    def _multipart_body(
        *,
        boundary: str,
        fields: dict[str, str],
        file_field: str,
        filename: str,
        file_content: bytes,
    ) -> bytes:
        chunks: list[bytes] = []
        for name, value in fields.items():
            chunks.extend(
                [
                    f"--{boundary}\r\n".encode(),
                    f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                    str(value).encode(),
                    b"\r\n",
                ]
            )
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                (
                    f'Content-Disposition: form-data; name="{file_field}"; '
                    f'filename="{filename}"\r\n'
                ).encode(),
                b"Content-Type: audio/wav\r\n\r\n",
                file_content,
                b"\r\n",
                f"--{boundary}--\r\n".encode(),
            ]
        )
        return b"".join(chunks)

    @staticmethod
    def _first_audio_payload(response: dict[str, Any]) -> str | None:
        for key in ("audio", "audio_base64", "base64_audio"):
            value = response.get(key)
            if isinstance(value, str):
                return value

        audios = response.get("audios")
        if isinstance(audios, list) and audios:
            first = audios[0]
            if isinstance(first, str):
                return first
            if isinstance(first, dict):
                for key in ("audio", "audio_base64", "base64_audio"):
                    value = first.get(key)
                    if isinstance(value, str):
                        return value

        return None
