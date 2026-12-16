"""Quota-aware Groq client with ordered API-key rotation.

Set GROQ_API_KEY to one API key per line. Numbered GROQ_API_KEY_1 ...
GROQ_API_KEY_10 variables remain supported for backward compatibility.
"""
import email.utils
import os
import re
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace

from groq import Groq


class QuotaWaitExceeded(RuntimeError):
    """All configured keys were quota-limited for the current request."""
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


class _CompletionsProxy:
    def __init__(self, owner):
        self._owner = owner

    def create(self, *args, **kwargs):
        return self._owner._create_with_rotation(*args, **kwargs)


class RotatingGroqClient:
    """Drop-in proxy for the chat.completions.create surface used by this project.

    Each request tries keys in round-robin order. A quota response advances to
    the next key. Each key is tried at most once for one request; if every key
    is quota-limited, raise QuotaWaitExceeded so the benchmark checkpoints and
    stops instead of spinning indefinitely.
    """

    def __init__(self, api_keys, timeout=90.0):
        keys = [str(key).strip() for key in api_keys if str(key or "").strip()]
        if not keys:
            raise RuntimeError(
                "No Groq API keys configured. Put one API key per line in the GROQ_API_KEY secret."
            )
        # Preserve order while removing accidental duplicate secrets.
        keys = list(dict.fromkeys(keys))
        self._clients = [
            Groq(api_key=key, timeout=timeout, max_retries=0) for key in keys
        ]
        self._cursor = 0
        self._lock = threading.Lock()
        self.key_count = len(self._clients)
        self.chat = SimpleNamespace(
            completions=_CompletionsProxy(self)
        )

    @classmethod
    def from_env(cls, timeout=90.0):
        # Prefer explicitly numbered variables when supplied; otherwise parse
        # the repository's single multiline GROQ_API_KEY secret in line order.
        numbered_keys = [
            os.getenv(f"GROQ_API_KEY_{index}", "")
            for index in range(1, 11)
        ]
        if any(key.strip() for key in numbered_keys if key):
            keys = numbered_keys
        else:
            multiline_secret = os.getenv("GROQ_API_KEY", "")
            keys = [line.strip() for line in multiline_secret.splitlines() if line.strip()]
        return cls(keys, timeout=timeout)

    def _create_with_rotation(self, *args, **kwargs):
        with self._lock:
            start = self._cursor
        quota_errors = []
        for offset in range(self.key_count):
            index = (start + offset) % self.key_count
            try:
                response = self._clients[index].chat.completions.create(
                    *args, **kwargs
                )
                # Stay on this key until it is quota-limited. This preserves
                # the requested ordered policy instead of round-robin per call.
                with self._lock:
                    self._cursor = index
                print(
                    f"[quota] Groq request succeeded using configured key "
                    f"{index + 1}/{self.key_count}.",
                    flush=True,
                )
                return response
            except Exception as exc:
                is_quota, reset_after, message = _quota_details(exc)
                if not is_quota:
                    raise
                quota_errors.append((index, reset_after, message))
                # Advance immediately after a quota response; the next key in
                # the configured order handles this same request.
                with self._lock:
                    self._cursor = (index + 1) % self.key_count
                print(
                    f"[quota] Configured key {index + 1}/{self.key_count} "
                    "is quota-limited; trying the next key.",
                    flush=True,
                )

        # All configured keys are exhausted. Wait specifically for key 1,
        # then resume the pending request on key 1. Do not rotate to keys 2-10
        # during this waiting phase: key 1 is the designated restart key.
        key1_error = next(
            (item for item in quota_errors if item[0] == 0),
            quota_errors[0] if quota_errors else (0, None, "unknown quota error"),
        )
        while True:
            reset_after = key1_error[1]
            wait_seconds = max(60.0, float(reset_after or 3600.0) + 30.0)
            print(
                f"[quota] All {self.key_count} keys are exhausted. "
                f"Waiting {wait_seconds:.0f}s, then retrying key 1.",
                flush=True,
            )
            time.sleep(wait_seconds)
            try:
                response = self._clients[0].chat.completions.create(*args, **kwargs)
                with self._lock:
                    self._cursor = 0
                print(
                    "[quota] Key 1 is available again; resuming benchmark on key 1.",
                    flush=True,
                )
                return response
            except Exception as exc:
                is_quota, reset_after, message = _quota_details(exc)
                if not is_quota:
                    raise
                key1_error = (0, reset_after, message)
                print(
                    "[quota] Key 1 is still quota-limited; will check key 1 again.",
                    flush=True,
                )


def groq_call_with_quota_retry(call, operation="Groq request"):
    """Keep compatibility with existing call sites; key rotation happens in the client."""
    try:
        return call()
    except QuotaWaitExceeded as exc:
        raise QuotaWaitExceeded(f"{operation}: {exc}", exc.retry_after_seconds) from exc
