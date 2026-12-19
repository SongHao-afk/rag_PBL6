"""Local URL-reputation store (SQLite) with exact URL / host / registered-domain lookups.

Not a RAG source: feed listings are facts to look up, not passages to retrieve.

Matching levels, most specific first:
  url                normalized URL equality
  host               same hostname
  registered_domain  same registrable domain (Public Suffix List *including private suffixes*,
                     bundled snapshot, no network) - so ``x.blogspot.com`` and ``y.blogspot.com``
                     are different registrable domains; a bare public suffix never matches.

Multi-tenant platforms (Google Docs/Sites, OneDrive, Dropbox, GCS/S3 buckets, ...) host phishing
pages next to millions of benign ones, so for them only the exact-URL level is used.
"""
from __future__ import annotations

import ipaddress
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import tldextract

from .schema import ReputationEntry, ReputationMatch, ReputationResult

DEFAULT_PORTS = {"http": 80, "https": 443, "ftp": 21}

# Shared hosting / SaaS domains where a host- or domain-level hit says nothing about other URLs.
SHARED_PLATFORMS = frozenset({
    "google.com", "goo.gl", "forms.gle", "googleusercontent.com", "storage.googleapis.com", "firebasestorage.googleapis.com",
    "microsoft.com", "live.com", "office.com", "office365.com", "microsoftonline.com", "sharepoint.com", "1drv.ms",
    "onedrive.com", "outlook.com", "azureedge.net", "windows.net", "dropbox.com", "dropboxusercontent.com",
    "box.com", "github.com", "githubusercontent.com", "gitlab.com", "bitbucket.org", "amazonaws.com", "cloudfront.net",
    "apple.com", "icloud.com", "notion.so", "notion.site", "canva.com", "canva.site", "wix.com", "wixsite.com",
    "weebly.com", "square.site", "godaddysites.com", "webflow.io", "jimdosite.com", "yolasite.com", "ipfs.io",
    "dweb.link", "cloudflare-ipfs.com", "linktr.ee", "bit.ly", "t.co", "tinyurl.com", "facebook.com", "instagram.com",
    "linkedin.com", "twitter.com", "x.com", "telegram.org", "t.me", "discord.com", "discordapp.com", "yandex.ru",
    "mailchimp.com", "list-manage.com", "sendgrid.net", "typeform.com", "jotform.com", "surveymonkey.com",
    "wordpress.com", "blogger.com", "medium.com", "adobe.com", "zoom.us", "docusign.net", "archive.org",
})


@lru_cache(maxsize=1)
def _extractor() -> tldextract.TLDExtract:
    # suffix_list_urls=() -> bundled PSL snapshot only (no network); private suffixes included.
    return tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True, cache_dir=None)


def _idna(host: str) -> str:
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return host


def split_url(url: str) -> tuple[str, str]:
    """Return (normalized_url, host)."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("empty URL")
    if "://" not in raw.split("?", 1)[0]:
        raw = "http://" + raw
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise ValueError(f"URL has no host: {url!r}")
    host = _idna(host.lower())
    try:
        port = parts.port
    except ValueError:
        port = None
    netloc = f"[{host}]" if ":" in host else host
    if parts.username is not None:
        userinfo = parts.username + (f":{parts.password}" if parts.password is not None else "")
        netloc = f"{userinfo}@{netloc}"
    if port is not None and DEFAULT_PORTS.get(scheme) != port:
        netloc += f":{port}"
    return urlunsplit((scheme, netloc, parts.path or "/", parts.query, "")), host


def normalize_url(url: str) -> str:
    """Lowercase scheme/host, IDNA-encode host, drop fragment and default port, keep path+query."""
    return split_url(url)[0]


def is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def registered_domain(host: str) -> str:
    """Registrable domain under the PSL (private suffixes included); '' for IPs and bare suffixes."""
    if not host or is_ip(host):
        return ""
    ext = _extractor()(host)
    value = getattr(ext, "top_domain_under_public_suffix", None)
    if value is None:                                  # tldextract < 5.3
        value = ext.registered_domain
    return value or ""


def is_shared_platform(host: str, domain: str = "", platforms: frozenset[str] = SHARED_PLATFORMS) -> bool:
    """True if the host, any parent domain of it, or its registered domain is a shared platform."""
    labels = host.split(".")
    parents = {".".join(labels[i:]) for i in range(len(labels))}
    return bool(parents & platforms) or (domain in platforms)


def make_entry(url: str, source: str, **fields) -> ReputationEntry:
    url_norm, host = split_url(url)
    return ReputationEntry(url_norm=url_norm, host=host, registered_domain=registered_domain(host),
                           source=source, **fields)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    url_norm TEXT NOT NULL, host TEXT NOT NULL, registered_domain TEXT NOT NULL, source TEXT NOT NULL,
    label TEXT, target TEXT, first_seen TEXT, last_seen TEXT, verified INTEGER, reference_url TEXT,
    ingested_at TEXT NOT NULL, PRIMARY KEY (url_norm, source));
CREATE INDEX IF NOT EXISTS idx_entries_host ON entries(host);
CREATE INDEX IF NOT EXISTS idx_entries_domain ON entries(registered_domain);
CREATE TABLE IF NOT EXISTS feeds (source TEXT PRIMARY KEY, last_ingested_at TEXT, entries INTEGER, note TEXT);
"""


class ReputationStore:
    def __init__(self, path: str | Path, *, shared_platforms: Iterable[str] | None = None, max_matches_per_level: int = 10):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.shared = frozenset(shared_platforms) if shared_platforms is not None else SHARED_PLATFORMS
        self.max_matches = max_matches_per_level
        with closing(self._connect()) as con:
            con.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    # ------------------------------------------------------------------ write
    def ingest(self, entries: Iterable[ReputationEntry], *, replace_source: str | None = None, note: str = "") -> int:
        """Upsert entries (keyed by normalized URL + source). ``replace_source`` first drops that
        source's previous rows, so the store mirrors the latest feed snapshot. Returns rows written."""
        now = _now()
        counts: dict[str, int] = {}
        with closing(self._connect()) as con, con:
            if replace_source:
                con.execute("DELETE FROM entries WHERE source = ?", (replace_source,))
            for e in entries:
                con.execute(
                    """INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(url_norm, source) DO UPDATE SET
                         label=excluded.label, target=COALESCE(NULLIF(excluded.target,''), entries.target),
                         first_seen=CASE WHEN entries.first_seen IS NULL OR entries.first_seen='' THEN excluded.first_seen
                                         WHEN excluded.first_seen='' THEN entries.first_seen
                                         ELSE MIN(entries.first_seen, excluded.first_seen) END,
                         last_seen=MAX(COALESCE(entries.last_seen,''), excluded.last_seen),
                         verified=COALESCE(excluded.verified, entries.verified),
                         reference_url=COALESCE(NULLIF(excluded.reference_url,''), entries.reference_url),
                         ingested_at=excluded.ingested_at""",
                    (e.url_norm, e.host, e.registered_domain, e.source, e.label, e.target, e.first_seen,
                     e.last_seen, None if e.verified is None else int(e.verified), e.reference_url, now))
                counts[e.source] = counts.get(e.source, 0) + 1
            sources = set(counts) | ({replace_source} if replace_source else set())
            for source in sources:
                total = con.execute("SELECT COUNT(*) FROM entries WHERE source=?", (source,)).fetchone()[0]
                con.execute("INSERT INTO feeds VALUES (?,?,?,?) ON CONFLICT(source) DO UPDATE SET "
                            "last_ingested_at=excluded.last_ingested_at, entries=excluded.entries, note=excluded.note",
                            (source, now, total, note))
        return sum(counts.values())

    # ------------------------------------------------------------------ read
    def _match(self, rows, level: str) -> list[ReputationMatch]:
        grouped: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            grouped.setdefault(row["source"], []).append(row)
        out = []
        for source, items in grouped.items():
            firsts = [r["first_seen"] for r in items if r["first_seen"]]
            lasts = [r["last_seen"] for r in items if r["last_seen"]]
            verified = [bool(r["verified"]) for r in items if r["verified"] is not None]
            targets = sorted({r["target"] for r in items if r["target"]})
            out.append(ReputationMatch(
                source=source, match_level=level, label=items[0]["label"] or "phishing",
                target=", ".join(targets[:3]), first_seen=min(firsts) if firsts else "",
                last_seen=max(lasts) if lasts else "", verified=any(verified) if verified else None,
                reference_url=next((r["reference_url"] for r in items if r["reference_url"]), "")))
        return out

    def lookup(self, url: str) -> ReputationResult:
        snapshot = self.feed_snapshot()
        result = ReputationResult(queried_url=url, sources_checked=sorted(snapshot), feed_snapshot=snapshot)
        try:
            url_norm, host = split_url(url)
        except ValueError as exc:
            result.notes.append(f"unparseable URL: {exc}")
            return result
        domain = registered_domain(host)
        shared = is_shared_platform(host, domain, self.shared)
        lim = self.max_matches * 50
        with closing(self._connect()) as con:
            rows = con.execute("SELECT * FROM entries WHERE url_norm=? LIMIT ?", (url_norm, lim)).fetchall()
            result.matches.extend(self._match(rows, "url"))
            url_sources = {r["source"] for r in rows}
            if shared:
                result.notes.append(f"{host} is a shared hosting/SaaS platform: only exact-URL matches are used")
                return result
            rows = con.execute("SELECT * FROM entries WHERE host=? AND url_norm<>? LIMIT ?", (host, url_norm, lim)).fetchall()
            rows = [r for r in rows if r["source"] not in url_sources]
            if rows:
                result.matches.extend(self._match(rows, "host"))
                result.notes.append(f"host-level: {len({r['url_norm'] for r in rows})} other listed URL(s) on {host}")
            host_sources = url_sources | {r["source"] for r in rows}
            if domain:
                rows = con.execute("SELECT * FROM entries WHERE registered_domain=? AND host<>? LIMIT ?",
                                   (domain, host, lim)).fetchall()
                rows = [r for r in rows if r["source"] not in host_sources]
                if rows:
                    result.matches.extend(self._match(rows, "registered_domain"))
                    result.notes.append(f"registered-domain-level: {len({r['host'] for r in rows})} other listed host(s) "
                                        f"under {domain}")
        return result

    def stats(self) -> dict:
        with closing(self._connect()) as con:
            total = con.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
            by_source = {r[0]: r[1] for r in con.execute("SELECT source, COUNT(*) FROM entries GROUP BY source")}
            hosts = con.execute("SELECT COUNT(DISTINCT host) FROM entries").fetchone()[0]
            domains = con.execute("SELECT COUNT(DISTINCT registered_domain) FROM entries WHERE registered_domain<>''").fetchone()[0]
        return {"path": str(self.path), "entries": total, "by_source": by_source, "distinct_hosts": hosts,
                "distinct_registered_domains": domains, "feeds": self.feed_snapshot()}

    def feed_snapshot(self) -> dict[str, str]:
        with closing(self._connect()) as con:
            return {r["source"]: r["last_ingested_at"] for r in con.execute("SELECT * FROM feeds ORDER BY source")}
