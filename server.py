from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from surveillance import DiseaseSurveillanceEngine


class SurveillanceRequestHandler(BaseHTTPRequestHandler):
    engine = DiseaseSurveillanceEngine()

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json({"status": "ok", "module": "module_3"})
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/surveillance/analyze":
            self._send_json({"error": "Not found"}, status=404)
            return

        try:
            payload = self._read_json()
            query = parse_qs(parsed.query)
            if isinstance(payload, dict):
                weekly_health_data = payload.get("weekly_health_data", payload)
                current_week = payload.get("current_week")
                dho_language = payload.get("dho_language")
                alert_languages = payload.get("alert_languages")
                session_id = payload.get("session_id")
                use_sarvam = bool(payload.get("use_sarvam"))
                generate_audio = bool(payload.get("generate_audio"))
                historical_outbreak_rag = payload.get("historical_outbreak_rag")
                use_grounding = payload.get("use_grounding", True) is not False
            else:
                weekly_health_data = payload
                current_week = None
                dho_language = None
                alert_languages = None
                session_id = None
                use_sarvam = False
                generate_audio = False
                historical_outbreak_rag = None
                use_grounding = True

            result = self.engine.process_weekly_data(
                weekly_health_data,
                current_week=current_week or self._first_query_value(query, "week"),
                dho_language=dho_language or self._first_query_value(query, "language") or "english",
                alert_languages=alert_languages
                or self._query_list(query, "alert_language")
                or self._query_list(query, "alert_languages"),
                session_id=session_id,
                use_sarvam=use_sarvam
                or self._first_query_value(query, "use_sarvam") == "true",
                generate_audio=generate_audio
                or self._first_query_value(query, "generate_audio") == "true",
                historical_outbreak_rag=historical_outbreak_rag,
                use_grounding=(
                    use_grounding
                    and self._first_query_value(query, "use_grounding") != "false"
                ),
            )
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)
            return

        self._send_json(result)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> Any:
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        if not body:
            return {}
        return json.loads(body.decode("utf-8"))

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _first_query_value(query: dict[str, list[str]], key: str) -> str | None:
        values = query.get(key)
        return values[0] if values else None

    @staticmethod
    def _query_list(query: dict[str, list[str]], key: str) -> list[str] | None:
        values = query.get(key)
        if not values:
            return None
        if len(values) == 1 and "," in values[0]:
            return [value.strip() for value in values[0].split(",") if value.strip()]
        return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Aarogya AI Module 3 HTTP API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), SurveillanceRequestHandler)
    print(f"Aarogya AI Module 3 API running at http://{args.host}:{args.port}")
    print("POST /surveillance/analyze or GET /health")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
