import argparse
import json
import sys
from pathlib import Path

from surveillance import DiseaseSurveillanceEngine


def load_payload(path: str | None) -> dict | list:
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return json.load(sys.stdin)


def main() -> int:
    parser = argparse.ArgumentParser(description="Aarogya AI Module 3 disease surveillance flow")
    parser.add_argument("--input", "-i", help="Path to weekly health data JSON. Reads stdin if omitted.")
    parser.add_argument("--week", help="Current week in YYYY-WW format. Defaults to each record's week.")
    parser.add_argument(
        "--language",
        choices=("english", "tamil", "kannada"),
        default="english",
        help="DHO alert language for TTS text.",
    )
    parser.add_argument(
        "--alert-languages",
        nargs="+",
        choices=("english", "tamil", "kannada"),
        help="Languages to generate TTS alert variants for. Example: --alert-languages tamil kannada",
    )
    parser.add_argument("--session-id", help="Session id from the main Aarogya AI runtime.")
    parser.add_argument(
        "--use-sarvam",
        action="store_true",
        help="Use Sarvam AI for translation and DHO briefing when SARVAM_API_KEY is set.",
    )
    parser.add_argument(
        "--generate-audio",
        action="store_true",
        help="Generate Sarvam TTS audio files for alerts. Requires --use-sarvam and SARVAM_API_KEY.",
    )
    parser.add_argument("--audio-dir", default="audio_alerts", help="Directory for generated alert audio.")
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Run without saving to SQLite.",
    )
    parser.add_argument(
        "--historical-rag",
        help="Optional historical outbreak context text to pass into the Sarvam briefing prompt.",
    )
    parser.add_argument(
        "--no-grounding",
        action="store_true",
        help="Disable local RAG grounding from trusted snippets and SQLite history.",
    )
    args = parser.parse_args()

    payload = load_payload(args.input)
    engine = DiseaseSurveillanceEngine()
    result = engine.process_weekly_data(
        payload,
        current_week=args.week,
        dho_language=args.language,
        alert_languages=args.alert_languages,
        session_id=args.session_id,
        use_sarvam=args.use_sarvam,
        generate_audio=args.generate_audio,
        audio_dir=args.audio_dir,
        historical_outbreak_rag=args.historical_rag,
        use_grounding=not args.no_grounding,
        persist=not args.no_persist,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
