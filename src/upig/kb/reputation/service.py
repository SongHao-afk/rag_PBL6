"""Reputation service used by the explainer: local store first, optional VirusTotal live lookup."""
from __future__ import annotations

import logging

from .schema import ReputationResult
from .store import ReputationStore
from .virustotal import PRIVACY_NOTE, VirusTotalClient

log = logging.getLogger(__name__)


class ReputationService:
    def __init__(self, settings, *, store: ReputationStore | None = None, vt_client: VirusTotalClient | None = None):
        self.settings = settings
        self.store = store or ReputationStore(settings.reputation_db_path)
        self._vt = vt_client
        if self._vt is None and getattr(settings, "virustotal_enabled", False) and getattr(settings, "virustotal_api_key", ""):
            self._vt = VirusTotalClient(settings.virustotal_api_key, user_agent=settings.user_agent)

    @property
    def vt_enabled(self) -> bool:
        return self._vt is not None

    @property
    def available(self) -> bool:
        """True when at least one feed has been ingested or VirusTotal is enabled."""
        return bool(self.store.feed_snapshot()) or self.vt_enabled

    def lookup(self, url: str) -> ReputationResult:
        result = self.store.lookup(url)
        if not result.feed_snapshot:
            result.notes.append("local reputation store is empty (run scripts/build_kb.py reputation)")
        if self._vt is not None:
            result.sources_checked.append("virustotal")
            result.notes.append(PRIVACY_NOTE)
            try:
                match, note = self._vt.lookup(url)
                result.notes.append(note)
                if match is not None:
                    result.matches.append(match)
            except Exception as exc:                        # network/API failure must not break explanation
                log.warning("VirusTotal lookup failed: %s", exc)
                result.notes.append(f"VirusTotal lookup failed: {type(exc).__name__}")
        return result
