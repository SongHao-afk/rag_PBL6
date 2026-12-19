"""KB1 (cyber) / KB3 (CTI) collection orchestration and the reputation-store build.

Outputs
  {data_dir}/raw/{source}/...                    cached downloads (+ .meta.json provenance)
  {data_dir}/processed/{kb}/{source}.jsonl       one KBDocument per line
  {data_dir}/processed/collection_report.json    per-source fetched/kept/skipped/blocked/errors

The RAG indexer only needs :func:`load_documents`.
"""
from __future__ import annotations

import json
import logging
import traceback
from collections import defaultdict
from pathlib import Path

import yaml

from .http import PoliteFetcher
from .schema import KBDocument, read_jsonl, utc_now, write_jsonl
from .sources import apwg, attack, capec, cti_feeds, manual, nist, owasp, web
from .sources.base import CollectContext, SourceReport

log = logging.getLogger(__name__)
KBS = ("cyber", "cti")

COLLECTORS = {
    "mitre_attack_stix": attack.collect,
    "capec_xml": capec.collect,
    "owasp_cheatsheets": owasp.collect,
    "nist": nist.collect,
    "rss_feeds": cti_feeds.collect,
    "apwg_reports": apwg.collect,
    "web_seeds": web.collect,
}


def load_config(settings, path: Path | None = None) -> dict:
    path = path or Path(settings.configs_dir) / "sources.yaml"
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def processed_dir(settings, kb: str) -> Path:
    return Path(settings.data_dir) / "processed" / kb


def report_path(settings) -> Path:
    return Path(settings.data_dir) / "processed" / "collection_report.json"


def make_context(settings, *, offline: bool = False, refresh: bool = False, limit: int | None = None) -> CollectContext:
    fetcher = PoliteFetcher(Path(settings.data_dir) / "raw", settings.user_agent,
                            min_interval_s=settings.http_min_interval_s, timeout_s=max(settings.http_timeout_s, 60.0))
    return CollectContext(fetcher=fetcher, offline=offline, refresh=refresh, limit=limit)


def _run_source(ctx: CollectContext, cfg: dict, settings) -> tuple[list[KBDocument], SourceReport]:
    kind = cfg["type"]
    if kind == "manual":
        return manual.collect(ctx, cfg, manual_root=Path(settings.data_dir) / "manual")
    if kind not in COLLECTORS:
        raise ValueError(f"unknown source type {kind!r}")
    return COLLECTORS[kind](ctx, cfg)


def _dedupe(docs: list[KBDocument]) -> list[KBDocument]:
    seen, out = set(), []
    for doc in docs:
        if doc.doc_id not in seen:
            seen.add(doc.doc_id)
            out.append(doc)
    return out


def _update_report(settings, updates: dict) -> dict:
    path = report_path(settings)
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    report.setdefault("sources", {}).update(updates.get("sources", {}))
    if "reputation" in updates:
        report["reputation"] = updates["reputation"]
    report["generated_at"] = utc_now()
    report["totals"] = {kb: sum(1 for _ in _iter_rows(settings, kb)) for kb in KBS}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def build_kb(settings, kb: str, *, offline: bool = False, sources: list[str] | None = None,
             limit: int | None = None, refresh: bool = False, config: dict | None = None,
             ctx: CollectContext | None = None) -> dict[str, dict]:
    """Collect every enabled source of ``kb``; each source fails independently."""
    if kb not in KBS:
        raise ValueError(f"kb must be one of {KBS}")
    config = config or load_config(settings)
    ctx = ctx or make_context(settings, offline=offline, refresh=refresh, limit=limit)
    reports: dict[str, dict] = {}
    for cfg in config.get(kb, []):
        name = cfg["name"]
        cfg.setdefault("kb", kb)
        if sources and name not in sources:
            continue
        if not cfg.get("enabled", True):
            reports[name] = SourceReport(source=name, kb=kb, type=cfg.get("type", ""),
                                         notes=["disabled in configs/sources.yaml"]).finish([]).to_dict()
            continue
        log.info("[%s] collecting (%s)", name, cfg["type"])
        try:
            docs, report = _run_source(ctx, cfg, settings)
        except Exception as exc:                                     # parser bug, bad config...
            log.exception("[%s] failed", name)
            report = SourceReport(source=name, kb=kb, type=cfg.get("type", ""))
            report.errors.append(f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}")
            docs = []
        docs = _dedupe(docs)
        by_kb: dict[str, list[KBDocument]] = defaultdict(list)
        for doc in docs:
            by_kb[doc.kb].append(doc)
        for target_kb, items in by_kb.items():
            write_jsonl(processed_dir(settings, target_kb) / f"{name}.jsonl", items)
        if not docs:
            existing = processed_dir(settings, kb) / f"{name}.jsonl"
            if existing.exists():
                report.notes.append("no documents this run; previous output kept")
        reports[name] = report.finish(docs).to_dict()
        log.info("[%s] kept=%d sections=%d blocked=%d errors=%d", name, report.kept, report.sections,
                 len(report.blocked), len(report.errors))
    _update_report(settings, {"sources": reports})
    return reports


def build_reputation(settings, *, offline: bool = False, config: dict | None = None,
                     ctx: CollectContext | None = None) -> dict:
    """Ingest the reputation feeds into the SQLite store (not a RAG source)."""
    from .reputation import openphish, phishtank
    from .reputation.store import ReputationStore

    config = (config or load_config(settings)).get("reputation", {})
    store = ReputationStore(settings.reputation_db_path)
    ctx = ctx or make_context(settings, offline=offline)
    out: dict = {"feeds": {}}
    op_cfg = config.get("openphish", {"enabled": True})
    if op_cfg.get("enabled", True):
        rep = {"source": "openphish"}
        try:
            entries, meta = openphish.fetch_entries(ctx, op_cfg.get("url", openphish.FEED_URL))
            rep.update(meta, ingested=store.ingest(entries, replace_source="openphish" if op_cfg.get("snapshot", True) else None,
                                                   note=f"OpenPhish community feed {meta.get('retrieved_at', '')}"))
        except Exception as exc:
            rep["error"] = f"{type(exc).__name__}: {exc}"
        out["feeds"]["openphish"] = rep
    pt_cfg = config.get("phishtank", {"enabled": True})
    if pt_cfg.get("enabled", True):
        rep = {"source": "phishtank"}
        if not settings.phishtank_app_key and not offline:
            rep["skipped"] = "PHISHTANK_APP_KEY not set (PhishTank downloads require a registered application key)"
        else:
            try:
                entries, meta = phishtank.fetch_entries(settings, raw_dir=Path(settings.data_dir) / "raw", offline=offline)
                rep.update(meta, ingested=store.ingest(entries, replace_source="phishtank", note="PhishTank online-valid"))
            except Exception as exc:
                rep["error"] = f"{type(exc).__name__}: {exc}"
        out["feeds"]["phishtank"] = rep
    out["virustotal"] = ("enabled (live per-URL lookups at query time; sends URLs to virustotal.com)"
                         if settings.virustotal_enabled and settings.virustotal_api_key else
                         "disabled (set VIRUSTOTAL_ENABLED=true and VIRUSTOTAL_API_KEY to enable)")
    out["stats"] = store.stats()
    out["finished_at"] = utc_now()
    _update_report(settings, {"reputation": out})
    return out


def _iter_rows(settings, kb: str):
    folder = processed_dir(settings, kb)
    if not folder.is_dir():
        return
    for path in sorted(folder.glob("*.jsonl")):
        yield from read_jsonl(path)


def load_documents(settings, kb: str) -> list[KBDocument]:
    """All processed documents of a KB (validated, de-duplicated by doc_id, stable order)."""
    if kb not in KBS:
        raise ValueError(f"kb must be one of {KBS}")
    docs, seen = [], set()
    for row in _iter_rows(settings, kb):
        doc = KBDocument.model_validate(row)
        if doc.kb == kb and doc.doc_id not in seen:
            seen.add(doc.doc_id)
            docs.append(doc)
    return docs
