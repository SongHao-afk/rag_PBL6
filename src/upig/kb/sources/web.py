"""Generic page -> KBDocument parsing (HTML or PDF), plus the curated ``web_seeds`` collector."""
from __future__ import annotations

from datetime import date

from ..http import FetchResult
from ..schema import ATTACK_ID_RE, CAPEC_ID_RE, KBDocument, stable_id
from .base import CollectContext, SourceReport, tags_for
from .extract import html_meta_date, html_sections, parse_date, pdf_sections

# Headings that mark the end of the article body on vendor blogs (trailing CTAs, author bios...).
TAIL_HEADINGS = ("related articles", "related posts", "related content", "learn more", "more from",
                 "about the author", "subscribe", "additional resources", "get updates", "share this",
                 "recommended for you", "contact us", "stay informed", "read more", "you may also like")


def trim_tail(sections):
    out = []
    for sec in sections:
        low = sec.heading.lower().split(" > ")[-1]
        if any(low.startswith(t) for t in TAIL_HEADINGS):
            break
        out.append(sec)
    return out


def parse_page(result: FetchResult, url: str, *, source: str, kb: str, doc_prefix: str, title: str = "",
               published: date | None = None, tags: list[str] | None = None, license: str = "",
               extra: dict | None = None, html: str | None = None) -> KBDocument | None:
    """Parse a fetched page (or pre-supplied HTML such as an RSS ``content:encoded`` body)."""
    is_pdf = result is not None and (result.content_type.startswith("application/pdf") or str(result.path).endswith(".pdf"))
    if is_pdf:
        sections, meta = pdf_sections(result.path)
        title = title or meta.get("Title", "")
        published = published or parse_date(meta.get("CreationDate"))
        content_type = "application/pdf"
    else:
        body = html if html is not None else result.read_text()
        page_title, sections = html_sections(body)
        sections = trim_tail(sections)
        title = title or page_title
        published = published or html_meta_date(body)
        content_type = "text/html"
    sections = [s for s in sections if len(s.text) >= 40 or s.heading]
    if not sections:
        return None
    text = "\n".join(s.text for s in sections)
    return KBDocument(
        doc_id=f"{doc_prefix}:{stable_id(url)}", kb=kb, source=source, source_url=url, title=title or url,
        sections=sections, published=published, content_type=content_type, license=license,
        attack_ids=sorted(set(ATTACK_ID_RE.findall(text))), capec_ids=sorted(set(CAPEC_ID_RE.findall(text))),
        tags=tags_for(title + "\n" + text, tags or []), raw_sha256=result.sha256 if result else "",
        extra=extra or {},
    )


def collect(ctx: CollectContext, cfg: dict) -> tuple[list[KBDocument], SourceReport]:
    """Curated, individually verified URLs (``seeds``) for a source."""
    name = cfg["name"]
    report = SourceReport(source=name, kb=cfg.get("kb", "cti"), type=cfg["type"])
    docs = []
    seeds = cfg.get("seeds", [])
    for seed in seeds[: ctx.limit] if ctx.limit else seeds:
        url = seed["url"]
        result = ctx.try_fetch(report, name, url, suffix=".pdf" if url.lower().endswith(".pdf") else ".html")
        if result is None:
            continue
        doc = parse_page(result, url, source=name, kb=seed.get("kb", cfg.get("kb", "cti")),
                         doc_prefix=cfg.get("doc_prefix", name), title=seed.get("title", ""),
                         published=parse_date(seed.get("published")), tags=list(seed.get("tags", [])),
                         license=seed.get("license", cfg.get("license", "")), extra={"seed": True})
        if doc:
            docs.append(doc)
        else:
            report.skipped += 1
    return docs, report.finish(docs)
