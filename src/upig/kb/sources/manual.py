"""Manual drop-in documents for sources that refuse automated clients (e.g. CISA returns HTTP 403).

Layout::

    {data_dir}/manual/<source>/manifest.yaml
    {data_dir}/manual/<source>/<files saved by a human from a browser>

``manifest.yaml``::

    documents:
      - file: phishing-guidance.pdf
        source_url: https://www.cisa.gov/...           # the page the file was saved from (required)
        title: "Phishing Guidance: Stopping the Attack Cycle at Phase One"
        published: 2023-10-18                          # optional
        kb: cyber                                      # cyber | cti (default: the source's kb)
        tags: [cisa, guidance]
        license: "U.S. Government work (CISA)"        # optional
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from ..schema import ATTACK_ID_RE, KBDocument, Section, stable_id
from .base import CollectContext, SourceReport, tags_for
from .extract import html_sections, markdown_sections, parse_date, pdf_sections


def parse_file(path: Path) -> tuple[str, list[Section], str]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        sections, meta = pdf_sections(path, pages_per_section=1)
        return meta.get("Title", ""), sections, "application/pdf"
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix in (".html", ".htm", ".xhtml", ".mhtml"):
        title, sections = html_sections(text)
        return title, sections, "text/html"
    if suffix in (".md", ".markdown"):
        title, sections = markdown_sections(text)
        return title, sections, "text/markdown"
    return "", [Section(heading="", text=text)], "text/plain"


def load_manifest(directory: Path) -> list[dict]:
    manifest = directory / "manifest.yaml"
    if not manifest.exists():
        return []
    data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    return list(data.get("documents", []) if isinstance(data, dict) else data)


def collect_dir(directory: Path, *, source: str, default_kb: str, report: SourceReport,
                default_license: str = "") -> list[KBDocument]:
    docs = []
    for item in load_manifest(directory):
        file = directory / str(item.get("file", ""))
        url = item.get("source_url", "")
        if not item.get("file") or not file.is_file() or file.resolve().parent != directory.resolve():
            report.errors.append(f"manifest entry missing/invalid file: {item.get('file')!r}")
            continue
        if not url:
            report.errors.append(f"{file.name}: source_url is required")
            continue
        report.fetched += 1
        title, sections, content_type = parse_file(file)
        if not sections:
            report.skipped += 1
            continue
        text = "\n".join(s.text for s in sections)
        title = item.get("title") or title or file.stem
        docs.append(KBDocument(
            doc_id=f"manual:{source}:{stable_id(url)}", kb=item.get("kb", default_kb), source=source, source_url=url,
            title=title, sections=sections, published=parse_date(item.get("published")), content_type=content_type,
            license=item.get("license", default_license), attack_ids=sorted(set(ATTACK_ID_RE.findall(text))),
            tags=tags_for(title + " " + text[:20000], list(item.get("tags", [])) + ["manual_dropin"]),
            raw_sha256=hashlib.sha256(file.read_bytes()).hexdigest(), extra={"manual_file": file.name},
        ))
    return docs


def collect(ctx: CollectContext, cfg: dict, *, manual_root: Path) -> tuple[list[KBDocument], SourceReport]:
    name = cfg["name"]
    report = SourceReport(source=name, kb=cfg.get("kb", "cyber"), type=cfg["type"])
    probe = cfg.get("probe_url")
    if probe and not ctx.offline:
        # One honest request so the report reflects the source's current policy. A 401/403/429
        # is recorded as "blocked" and NOT retried with another identity.
        result = ctx.try_fetch(report, name, probe, suffix=".html")
        if result is not None:
            report.notes.append(f"probe {probe} succeeded (HTTP {result.status}); automated collection may now be possible")
    directory = manual_root / name
    docs = collect_dir(directory, source=name, default_kb=report.kb, report=report,
                       default_license=cfg.get("license", ""))
    if not docs:
        report.notes.append(f"no manual documents: save pages into {directory} and list them in manifest.yaml "
                            f"(see docs/KB_SOURCES.md)")
    return docs, report.finish(docs)
