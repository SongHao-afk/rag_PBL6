"""SQLite storage for KB2 (brands). Plain SQL, exact lookups; no vector search needed."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from .matcher import compact, is_suffix_only, registered_domain, to_ascii_host
from .schema import Brand, OfficialDomain
from ..schema import utc_now

SCHEMA = """
CREATE TABLE IF NOT EXISTS brands (
    brand_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    organization TEXT,
    description TEXT,
    wikidata_qid TEXT,
    industry TEXT,
    country TEXT,
    updated_at TEXT,
    data_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS brand_domains (
    domain TEXT NOT NULL,
    brand_id TEXT NOT NULL REFERENCES brands(brand_id) ON DELETE CASCADE,
    source TEXT,
    source_url TEXT,
    PRIMARY KEY (domain, brand_id)
);
CREATE INDEX IF NOT EXISTS idx_brand_domains_domain ON brand_domains(domain);
CREATE TABLE IF NOT EXISTS brand_aliases (
    alias_norm TEXT NOT NULL,
    brand_id TEXT NOT NULL REFERENCES brands(brand_id) ON DELETE CASCADE,
    alias TEXT NOT NULL,
    PRIMARY KEY (alias_norm, brand_id)
);
CREATE INDEX IF NOT EXISTS idx_brand_aliases_norm ON brand_aliases(alias_norm);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class BrandRepository:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    @contextmanager
    def _tx(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ writes
    @staticmethod
    def _clean_domains(brand: Brand) -> list[OfficialDomain]:
        seen: dict[str, OfficialDomain] = {}
        for od in brand.official_domains:
            domain = to_ascii_host(od.domain.strip().lower().strip(".").lstrip("*."))
            # A bare public suffix (gov.vn, blogspot.com) never identifies a brand.
            if not domain or is_suffix_only(domain):
                continue
            if domain not in seen:
                seen[domain] = OfficialDomain(domain=domain, source=od.source, source_url=od.source_url)
        return list(seen.values())

    def _upsert(self, conn: sqlite3.Connection, brand: Brand) -> None:
        brand = brand.model_copy(update={"official_domains": self._clean_domains(brand),
                                         "updated_at": brand.updated_at or utc_now()})
        conn.execute("DELETE FROM brands WHERE brand_id = ?", (brand.brand_id,))
        conn.execute(
            "INSERT INTO brands(brand_id, name, organization, description, wikidata_qid, industry, country, updated_at, data_json)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (brand.brand_id, brand.name, brand.organization, brand.description, brand.wikidata_qid,
             brand.industry, brand.country, brand.updated_at, brand.model_dump_json()))
        for od in brand.official_domains:
            conn.execute("INSERT OR IGNORE INTO brand_domains(domain, brand_id, source, source_url) VALUES (?,?,?,?)",
                         (od.domain, brand.brand_id, od.source, od.source_url))
        for alias in dict.fromkeys([brand.name] + list(brand.aliases)):
            norm = compact(alias)
            if norm:
                conn.execute("INSERT OR IGNORE INTO brand_aliases(alias_norm, brand_id, alias) VALUES (?,?,?)",
                             (norm, brand.brand_id, alias))

    def upsert(self, brand: Brand) -> None:
        with self._tx() as conn:
            self._upsert(conn, brand)

    def replace_all(self, brands: list[Brand]) -> None:
        """Atomic full rebuild (idempotent)."""
        with self._tx() as conn:
            conn.execute("DELETE FROM brand_aliases")
            conn.execute("DELETE FROM brand_domains")
            conn.execute("DELETE FROM brands")
            for brand in brands:
                self._upsert(conn, brand)
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('built_at', ?)", (utc_now(),))

    def set_meta(self, key: str, value: str) -> None:
        with self._tx() as conn:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    # ------------------------------------------------------------------ reads
    def get(self, brand_id: str) -> Brand | None:
        row = self._conn.execute("SELECT data_json FROM brands WHERE brand_id = ?", (brand_id,)).fetchone()
        return Brand.model_validate_json(row["data_json"]) if row else None

    def all_brands(self) -> list[Brand]:
        rows = self._conn.execute("SELECT data_json FROM brands ORDER BY brand_id").fetchall()
        return [Brand.model_validate_json(r["data_json"]) for r in rows]

    def find_by_domain(self, host_or_domain: str) -> list[tuple[Brand, str]]:
        """Brands whose official list contains the host, one of its parent domains, or its registered domain."""
        host = to_ascii_host((host_or_domain or "").strip().lower().rstrip("."))
        if not host:
            return []
        reg = registered_domain(host)
        parts = host.split(".")
        candidates = []
        for i in range(len(parts) - 1):
            cand = ".".join(parts[i:])
            if is_suffix_only(cand):
                break
            candidates.append(cand)
            if cand == reg:
                break
        if not candidates:
            return []
        marks = ",".join("?" * len(candidates))
        rows = self._conn.execute(
            f"SELECT brand_id, domain FROM brand_domains WHERE domain IN ({marks})", candidates).fetchall()
        out = []
        for row in rows:
            brand = self.get(row["brand_id"])
            if brand:
                out.append((brand, row["domain"]))
        return out

    def aliases(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for row in self._conn.execute("SELECT alias_norm, brand_id FROM brand_aliases"):
            result.setdefault(row["alias_norm"], []).append(row["brand_id"])
        return result

    def stats(self) -> dict:
        one = lambda q: self._conn.execute(q).fetchone()[0]  # noqa: E731
        built = self._conn.execute("SELECT value FROM meta WHERE key='built_at'").fetchone()
        return {
            "brands": one("SELECT COUNT(*) FROM brands"),
            "brands_with_domains": one("SELECT COUNT(DISTINCT brand_id) FROM brand_domains"),
            "official_domains": one("SELECT COUNT(*) FROM brand_domains"),
            "aliases": one("SELECT COUNT(*) FROM brand_aliases"),
            "with_wikidata": one("SELECT COUNT(*) FROM brands WHERE wikidata_qid <> ''"),
            "built_at": built[0] if built else None,
        }

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM brands").fetchone()[0]


def open_existing(path: str | Path) -> BrandRepository | None:
    p = Path(path)
    if not p.is_file():
        return None
    repo = BrandRepository(p)
    return repo if repo.count() else None
