"""URL/domain reputation contract (exact lookups in SQL, not in the vector DB)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MatchLevel = Literal["url", "host", "registered_domain"]


class ReputationEntry(BaseModel):
    url_norm: str                  # normalized URL (scheme://host/path?query, no fragment)
    host: str
    registered_domain: str         # PSL incl. private suffixes (x.blogspot.com stays distinct)
    source: str                    # openphish | phishtank | virustotal
    label: str = "phishing"
    target: str = ""               # targeted brand if the feed provides it
    first_seen: str = ""
    last_seen: str = ""
    verified: bool | None = None
    reference_url: str = ""        # e.g. PhishTank detail page


class ReputationMatch(BaseModel):
    source: str
    match_level: MatchLevel
    label: str
    target: str = ""
    first_seen: str = ""
    last_seen: str = ""
    verified: bool | None = None
    reference_url: str = ""


class ReputationResult(BaseModel):
    queried_url: str
    matches: list[ReputationMatch] = Field(default_factory=list)
    sources_checked: list[str] = Field(default_factory=list)
    feed_snapshot: dict[str, str] = Field(default_factory=dict)   # source -> last ingestion time
    notes: list[str] = Field(default_factory=list)

    @property
    def listed(self) -> bool:
        return bool(self.matches)
