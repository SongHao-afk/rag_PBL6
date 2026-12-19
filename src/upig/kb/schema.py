"""Shared document schema for the vector knowledge bases (KB1 cybersecurity, KB3 CTI reports).

Collectors emit ``KBDocument`` objects (one per technique / attack pattern / cheat sheet /
report) with section structure preserved; ``upig.rag.chunking`` turns them into ``Chunk``s
that are embedded and stored together with citation metadata.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

KBName = Literal["cyber", "cti"]
ATTACK_ID_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
CAPEC_ID_RE = re.compile(r"\bCAPEC-\d{1,5}\b")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_id(*parts: str, length: int = 16) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:length]


class Section(BaseModel):
    heading: str = ""
    text: str
    # Optional location hints for citation (e.g. PDF page numbers).
    page_start: int | None = None
    page_end: int | None = None

    @field_validator("text")
    @classmethod
    def _strip(cls, v: str) -> str:
        return re.sub(r"[ \t]+\n", "\n", v).strip()


class KBDocument(BaseModel):
    """One citable source document, normalized across sources."""

    doc_id: str                                  # e.g. "attack:T1566.002", "capec:98", "owasp:Authentication_Cheat_Sheet"
    kb: KBName
    source: str                                  # mitre_attack | capec | owasp | nist | cisa | microsoft | google_ti | unit42 | apwg | ...
    source_url: str                              # canonical human-readable URL used in citations
    title: str
    sections: list[Section]
    published: date | None = None
    modified: date | None = None
    retrieved_at: str = Field(default_factory=utc_now)
    content_type: str = "text/html"              # format of the raw source (application/json, application/xml, text/markdown, application/pdf)
    license: str = ""                            # licence / terms note for redistribution
    attack_ids: list[str] = Field(default_factory=list)   # MITRE ATT&CK technique IDs explicitly linked by the source
    capec_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)          # e.g. ["phishing", "credential_harvesting"]
    raw_sha256: str = ""                         # sha256 of the raw downloaded bytes
    extra: dict = Field(default_factory=dict)    # source-specific metadata (tactics, platforms, severity, ...)

    @property
    def text(self) -> str:
        return "\n\n".join((s.heading + "\n" + s.text).strip() for s in self.sections)

    def content_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class Chunk(BaseModel):
    """Retrieval unit. ``text`` is what gets embedded; metadata is stored as payload for citation."""

    chunk_id: str
    doc_id: str
    kb: KBName
    source: str
    source_url: str
    title: str
    section: str = ""
    text: str
    chunk_index: int = 0
    n_words: int = 0
    published: date | None = None
    modified: date | None = None
    attack_ids: list[str] = Field(default_factory=list)
    capec_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    license: str = ""

    def payload(self) -> dict:
        data = self.model_dump(mode="json")
        return data


def read_jsonl(path) -> list[dict]:
    import json
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows) -> int:
    import json
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            if isinstance(row, BaseModel):
                row = row.model_dump(mode="json")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n
