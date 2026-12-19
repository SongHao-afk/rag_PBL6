"""PhishTank verified-online database (requires a free PhishTank application key).

The download URL embeds the key, so this module does NOT use the generic cache (whose metadata
records the URL); the snapshot is stored as ``raw/phishtank/online-valid.json`` without the key.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import requests

from .schema import ReputationEntry
from .store import make_entry

log = logging.getLogger(__name__)
SOURCE = "phishtank"
DATA_URL = "https://data.phishtank.com/data/{key}/online-valid.json"


def parse_dump(records: list[dict]) -> tuple[list[ReputationEntry], int]:
    entries, invalid = [], 0
    for rec in records:
        url = rec.get("url", "")
        try:
            entries.append(make_entry(
                url, SOURCE, label="phishing", target=rec.get("target", "") or "",
                first_seen=rec.get("submission_time", "") or "", last_seen=rec.get("verification_time", "") or "",
                verified=str(rec.get("verified", "")).lower() == "yes",
                reference_url=rec.get("phish_detail_url", "") or ""))
        except ValueError:
            invalid += 1
    return entries, invalid


def fetch_entries(settings, *, raw_dir: Path, offline: bool = False, timeout_s: float = 120.0) -> tuple[list[ReputationEntry], dict]:
    target = raw_dir / SOURCE / "online-valid.json"
    if not offline:
        if not settings.phishtank_app_key:
            raise RuntimeError("PHISHTANK_APP_KEY not set")
        target.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(DATA_URL.format(key=settings.phishtank_app_key), timeout=timeout_s,
                            headers={"User-Agent": settings.user_agent})
        if resp.status_code in (401, 403, 429, 509):
            raise PermissionError(f"PhishTank refused the download (HTTP {resp.status_code})")
        resp.raise_for_status()
        target.write_bytes(resp.content)
    if not target.exists():
        raise FileNotFoundError(f"no cached PhishTank snapshot at {target}")
    entries, invalid = parse_dump(json.loads(target.read_text(encoding="utf-8")))
    retrieved = datetime.fromtimestamp(target.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    return entries, {"retrieved_at": retrieved, "invalid_records": invalid, "from_cache": offline}
