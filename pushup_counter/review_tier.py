"""Explicit service tiers for Terra Responses requests. Enabled by the host."""
import io
import json
import logging
import time

LOG = logging.getLogger(__name__)
RESPONSES_URL = "https://api.openai.com/v1/responses"


class VisionFailure(ValueError):
    """Short diagnostic safe to include in a report."""


def _post(body, key, deadline):
    # libcurl's total transfer timeout includes DNS, upload and slow response bodies.
    try:
        import pycurl
    except ImportError:
        raise VisionFailure("missing_service_tier_dependency") from None

    with pycurl.Curl() as client, io.BytesIO() as response:
        client.setopt(pycurl.URL, RESPONSES_URL)
        client.setopt(pycurl.HTTPHEADER, ["Authorization: Bearer " + key, "Content-Type: application/json"])
        client.setopt(pycurl.POSTFIELDS, body)
        client.setopt(pycurl.WRITEDATA, response)
        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if remaining_ms <= 0:
            raise VisionFailure("openai_deadline_exceeded")
        client.setopt(pycurl.TIMEOUT_MS, remaining_ms)
        try:
            client.perform()
        except pycurl.error:
            raise VisionFailure("openai_connection_error") from None
        return client.getinfo(pycurl.RESPONSE_CODE), response.getvalue()


def _flex_rejection(status, raw):
    if status not in (400, 429) or len(raw) > 16384:
        return None
    try:
        body = json.loads(raw)
    except (UnicodeError, ValueError):
        return None
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return None
    code, kind = error.get("code"), error.get("type")
    message = error.get("message")
    if status == 429 and all(v in (None, "resource_unavailable", "server_error") for v in (code, kind)):
        if "resource_unavailable" in (code, kind) or (
            isinstance(message, str) and message.strip().lower().rstrip(".") == "resource unavailable"
        ):
            return "resource_unavailable"
    if status == 400 and error.get("param") == "service_tier" and kind in (None, "invalid_request_error"):
        if code in ("unsupported_value", "unsupported_service_tier"):
            return "tier_unsupported"
    return None


def request_with_tier(payload, timeout_s, key, tier):
    deadline = time.monotonic() + timeout_s
    fallback = "none"
    while True:
        # Reuse the exact same visual evidence and instructions on a rejected Flex attempt.
        body = json.dumps(dict(payload, service_tier=tier)).encode()
        try:
            status, raw = _post(body, key, deadline)
        except VisionFailure as exc:
            LOG.info("visual_review requested=%s fallback=%s outcome=%s", tier, fallback, exc)
            raise
        if not 200 <= status < 300:
            reason = _flex_rejection(status, raw) if tier == "flex" else None
            LOG.info("visual_review requested=%s fallback=%s http=%d", tier, reason or fallback, status)
            if reason:
                fallback, tier = reason, "default"
                continue
            raise VisionFailure(f"openai_http_{status}")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise VisionFailure("invalid_model_response")
        served = result.get("service_tier")
        usage = result.get("usage")
        def tokens(name):
            n = usage.get(name) if isinstance(usage, dict) else None
            return n if type(n) is int and n >= 0 else None
        LOG.info("visual_review requested=%s served=%s fallback=%s input_tokens=%s output_tokens=%s",
                 tier, served if served in ("flex", "default", "priority", "scale", "auto") else "unknown",
                 fallback, tokens("input_tokens"), tokens("output_tokens"))
        return result
