"""APWG Phishing Activity Trends Reports (KB3): discover the latest PDFs and parse them per page."""
from __future__ import annotations

import re

from ..schema import KBDocument
from .base import CollectContext, SourceReport, tags_for
from .extract import parse_date, pdf_sections

PDF_RE = re.compile(r"https?://docs\.apwg\.org/reports/apwg_trends_report_([a-z0-9\-]+)_(\d{4})\.pdf", re.I)
PERIOD_ORDER = {"q1": 1, "q2": 2, "h1": 2, "q3": 3, "q1-q3": 3, "q4": 4, "h2": 4}


def discover(index_html: str) -> list[tuple[int, int, str, str]]:
    """Return (year, order, period, url) for every trends-report PDF linked from the index page."""
    found = {}
    for m in PDF_RE.finditer(index_html):
        period, year = m.group(1).lower(), int(m.group(2))
        url = m.group(0).replace("http://", "https://")
        found[url] = (year, PERIOD_ORDER.get(period, 0), period.upper(), url)
    return sorted(found.values(), reverse=True)


def collect(ctx: CollectContext, cfg: dict) -> tuple[list[KBDocument], SourceReport]:
    name = cfg["name"]
    report = SourceReport(source=name, kb=cfg.get("kb", "cti"), type=cfg["type"])
    index = ctx.try_fetch(report, name, cfg["index_url"], suffix=".html", refresh=True)
    if index is None:
        return [], report.finish([])
    reports = discover(index.read_text())[: int(cfg.get("latest", 3))]
    if not reports:
        report.notes.append("no trends-report PDFs found on the index page")
    docs = []
    for year, _, period, url in reports[: ctx.limit] if ctx.limit else reports:
        result = ctx.try_fetch(report, name, url, suffix=".pdf")
        if result is None:
            continue
        sections, meta = pdf_sections(result.path, pages_per_section=1)
        if not sections:
            report.skipped += 1
            continue
        title = f"APWG Phishing Activity Trends Report, {period} {year}"
        docs.append(KBDocument(
            doc_id=f"cti:apwg:trends-{period.lower()}-{year}", kb="cti", source=name, source_url=url, title=title,
            sections=sections, published=parse_date(meta.get("CreationDate")), modified=parse_date(meta.get("ModDate")),
            content_type="application/pdf", license=cfg.get("license", ""), raw_sha256=result.sha256,
            tags=tags_for(title + " " + " ".join(s.text[:1500] for s in sections[:4]), ["apwg", "phishing_statistics"]),
            extra={"period": period, "year": year, "pages": sections[-1].page_end, "index_url": cfg["index_url"]},
        ))
    return docs, report.finish(docs)
