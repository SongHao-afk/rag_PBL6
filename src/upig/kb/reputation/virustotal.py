"""VirusTotal URL report lookup (API v3) - opt-in only.

Privacy: a lookup sends the queried URL to VirusTotal (a third party), where it may become visible
to other VirusTotal users. It is therefore disabled unless ``VIRUSTOTAL_ENABLED`` is true AND an
API key is configured, and every result that used it carries a note saying so.
This module only *reads* existing reports (GET /urls/{id}); it never submits URLs for scanning.
"""
from __future__ import annotations

import base64
import threading
import time
from datetime import datetime, timezone

import requests

from .schema import ReputationMatch

SOURCE = "virustotal"
API = "https://www.virustotal.com/api/v3/urls/{id}"
PRIVACY_NOTE = "VirusTotal lookup: the queried URL was sent to virustotal.com (third party)."


def url_id(url: str) -> str:
    return base64.urlsafe_b64encode(url.encode()).decode().strip("=")


class VirusTotalClient:
    def __init__(self, api_key: str, *, user_agent: str, min_interval_s: float = 15.0, timeout_s: float = 20.0,
                 session: requests.Session | None = None):
        if not api_key:
            raise ValueError("VirusTotal API key required")
        self._key = api_key
        self._ua = user_agent
        self._interval = min_interval_s            # public API: 4 requests/minute
        self._timeout = timeout_s
        self._session = session or requests.Session()
        self._lock = threading.Lock()
        self._last = 0.0

    def lookup(self, url: str) -> tuple[ReputationMatch | None, str]:
        """Return (match or None, human-readable note)."""
        with self._lock:
            wait = self._interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
        resp = self._session.get(API.format(id=url_id(url)), timeout=self._timeout,
                                 headers={"x-apikey": self._key, "User-Agent": self._ua, "Accept": "application/json"})
        if resp.status_code == 404:
            return None, "VirusTotal: no existing report for this URL"
        if resp.status_code in (401, 403, 429):
            return None, f"VirusTotal refused the request (HTTP {resp.status_code})"
        resp.raise_for_status()
        attrs = resp.json().get("data", {}).get("attributes", {})
        stats = attrs.get("last_analysis_stats", {}) or {}
        malicious, suspicious = int(stats.get("malicious", 0)), int(stats.get("suspicious", 0))
        engines = sum(int(v) for v in stats.values() if isinstance(v, int))
        when = attrs.get("last_analysis_date")
        last = datetime.fromtimestamp(when, timezone.utc).isoformat(timespec="seconds") if when else ""
        first = attrs.get("first_submission_date")
        first_s = datetime.fromtimestamp(first, timezone.utc).isoformat(timespec="seconds") if first else ""
        note = f"VirusTotal: {malicious} malicious / {suspicious} suspicious of {engines} engines (last analysis {last or 'n/a'})"
        if malicious + suspicious == 0:
            return None, note
        return ReputationMatch(source=SOURCE, match_level="url", label="malicious" if malicious else "suspicious",
                               first_seen=first_s, last_seen=last,
                               reference_url=f"https://www.virustotal.com/gui/url/{url_id(url)}"), note
