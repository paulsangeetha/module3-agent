from __future__ import annotations

import base64
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SmsResult:
    status: str
    provider: str
    recipient_masked: str
    provider_message_id: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class TwilioConfig:
    account_sid: str
    auth_token: str
    from_number: str

    @classmethod
    def from_env(cls) -> "TwilioConfig | None":
        account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        from_number = os.getenv("TWILIO_FROM_NUMBER")
        if not account_sid or not auth_token or not from_number:
            return None
        return cls(account_sid=account_sid, auth_token=auth_token, from_number=from_number)


def mask_phone_number(phone_number: str) -> str:
    digits = "".join(character for character in phone_number if character.isdigit())
    if len(digits) <= 4:
        return "****"
    return f"***{digits[-4:]}"


def validate_phone_number(phone_number: str) -> str:
    cleaned = phone_number.strip().replace(" ", "")
    if not cleaned.startswith("+"):
        raise ValueError("Phone number must include country code, for example +91XXXXXXXXXX.")
    digits = cleaned[1:]
    if not digits.isdigit() or not 8 <= len(digits) <= 15:
        raise ValueError("Phone number must be in E.164 format, for example +91XXXXXXXXXX.")
    return cleaned


def simulate_sms(phone_number: str, message: str) -> SmsResult:
    recipient = validate_phone_number(phone_number)
    return SmsResult(
        status="simulated_sent",
        provider="simulation",
        recipient_masked=mask_phone_number(recipient),
        provider_message_id=f"SIM-{abs(hash((recipient, message))) % 1000000:06d}",
    )


def send_twilio_sms(
    phone_number: str,
    message: str,
    config: TwilioConfig,
) -> SmsResult:
    recipient = validate_phone_number(phone_number)
    url = f"https://api.twilio.com/2010-04-01/Accounts/{config.account_sid}/Messages.json"
    body = urllib.parse.urlencode(
        {
            "To": recipient,
            "From": config.from_number,
            "Body": message,
        }
    ).encode("utf-8")
    token = base64.b64encode(
        f"{config.account_sid}:{config.auth_token}".encode("utf-8")
    ).decode("ascii")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Basic {token}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error = exc.read().decode("utf-8", errors="replace")
        return SmsResult(
            status="send_failed",
            provider="twilio",
            recipient_masked=mask_phone_number(recipient),
            error=f"Twilio error {exc.code}: {error}",
        )
    except urllib.error.URLError as exc:
        return SmsResult(
            status="send_failed",
            provider="twilio",
            recipient_masked=mask_phone_number(recipient),
            error=f"Twilio request failed: {exc.reason}",
        )

    provider_message_id = None
    if '"sid"' in payload:
        try:
            import json

            provider_message_id = json.loads(payload).get("sid")
        except Exception:
            provider_message_id = None

    return SmsResult(
        status="sent",
        provider="twilio",
        recipient_masked=mask_phone_number(recipient),
        provider_message_id=provider_message_id,
    )


def send_sms(
    *,
    phone_number: str,
    message: str,
    provider: str,
    twilio_config: TwilioConfig | None = None,
) -> SmsResult:
    if provider == "simulation":
        return simulate_sms(phone_number, message)
    if provider == "twilio":
        if not twilio_config:
            raise ValueError("Twilio credentials are required for real SMS.")
        return send_twilio_sms(phone_number, message, twilio_config)
    raise ValueError(f"Unsupported SMS provider: {provider}")


def sms_result_metadata(result: SmsResult) -> dict[str, Any]:
    return {
        "provider": result.provider,
        "recipient_masked": result.recipient_masked,
        "provider_message_id": result.provider_message_id,
        "error": result.error,
        "real_send": result.provider != "simulation" and result.status == "sent",
    }
