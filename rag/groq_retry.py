"""Quota-aware retry helper for Groq API calls."""
import email.utils
import os
import re
import time
from datetime import datetime, timezone

class QuotaWaitExceeded(RuntimeError):
    """Quota is still unavailable when this job's safe wait budget expires."""
    def __init__(self, message, retry_after_seconds=None):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds

_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)\s*h)?\s*(?:(\d+(?:\.\d+)?)\s*m)?\s*(?:(\d+(?:\.\d+)?)\s*s)?", re.I)

def _duration_seconds(value):
    if value is None:
        return None
    text = str(value).strip()
    match = _DURATION.fullmatch(text)
    if match and any(part is not None for part in match.groups()):
        h, m, s = (float(part or 0) for part in match.groups())
        return max(0.0, h * 3600 + m * 60 + s)
    try:
        return max(0.0, float(text))
    except ValueError:
        try:
            target = email.utils.parsedate_to_datetime(text)
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            return max(0.0, (target - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None

def _quota_details(exc):
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {}) or {}
    body = getattr(exc, "body", None)
    message = str(exc) + (" " + str(body) if body else "")
    lowered = message.casefold()
    terms = ("rate_limit_exceeded", "rate limit", "too many requests",
             "insufficient_quota", "quota exceeded", "daily limit",
             "monthly limit", "tokens per day", "requests per day",
             "usage limit", "billing hard limit")
    is_quota = status == 429 or any(term in lowered for term in terms)
    if not is_quota:
        return False, None, message
    reset = None
    for name in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        reset = _duration_seconds(headers.get(name) if hasattr(headers, "get") else None)
        if reset is not None:
            break
    if reset is None:
        match = re.search(
            r"(?:try again|reset|available again)[^\d]{0,40}(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)",
            message, re.I)
        if match:
            amount, unit = float(match.group(1)), match.group(2).casefold()
            reset = amount * (3600 if unit.startswith(("h", "hr")) else
                              60 if unit.startswith(("m", "min")) else 1)
    return True, reset, message

def groq_call_with_quota_retry(call, operation="Groq request"):
    max_wait = max(60, int(os.getenv("GROQ_MAX_WAIT_SECONDS", "14400")))
    interval = max(5, int(os.getenv("GROQ_QUOTA_POLL_SECONDS", "30")))
    waited = 0.0
    attempt = 0
    while True:
        attempt += 1
        try:
            return call()
        except Exception as exc:
            is_quota, reset_after, message = _quota_details(exc)
            if not is_quota:
                raise
            if reset_after is not None:
                wait_for = max(1.0, reset_after + 2.0)
                reason = f"server reset hint: {reset_after:.1f}s"
            else:
                wait_for = min(interval, 300)
                reason = f"reset time unavailable; polling in {wait_for:.0f}s"
            remaining = max_wait - waited
            if remaining <= 0 or wait_for > remaining:
                raise QuotaWaitExceeded(
                    f"{operation}: quota still unavailable after {waited:.0f}s; "
                    f"checkpoint is safe. Last error: {message[:500]}",\n                    retry_after_seconds=reset_after) from exc
            print(f"[quota] {operation}: rate limit/quota detected (attempt {attempt}); "
                  f"waiting {wait_for:.0f}s ({reason}); budget {max_wait}s, used {waited:.0f}s.",
                  flush=True)
            time.sleep(wait_for)
            waited += wait_for
            if reset_after is None:
                interval = min(interval * 2, 300)
