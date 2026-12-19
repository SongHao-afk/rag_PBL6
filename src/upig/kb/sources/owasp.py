"""OWASP Cheat Sheet Series (Markdown sources on GitHub) -> section-structured documents."""
from __future__ import annotations

from ..schema import KBDocument
from .base import CollectContext, SourceReport, tags_for
from .extract import markdown_sections

LICENSE = "OWASP Cheat Sheet Series - Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)"
RAW = "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/master/cheatsheets/{name}.md"
PAGE = "https://cheatsheetseries.owasp.org/cheatsheets/{name}.html"


def parse_cheatsheet(name: str, markdown: str, *, raw_sha256: str = "") -> KBDocument:
    title, sections = markdown_sections(markdown, max_level=3)
    title = title or name.replace("_", " ")
    return KBDocument(
        doc_id=f"owasp:{name}", kb="cyber", source="owasp", source_url=PAGE.format(name=name),
        title=f"OWASP {title}" if not title.lower().startswith("owasp") else title,
        sections=sections, content_type="text/markdown", license=LICENSE,
        tags=tags_for(title + " " + markdown[:20000], ["owasp", "defense"]), raw_sha256=raw_sha256,
        extra={"raw_url": RAW.format(name=name)},
    )


def collect(ctx: CollectContext, cfg: dict) -> tuple[list[KBDocument], SourceReport]:
    report = SourceReport(source=cfg["name"], kb=cfg.get("kb", "cyber"), type=cfg["type"])
    docs = []
    names = cfg.get("cheatsheets", [])
    for name in names[: ctx.limit] if ctx.limit else names:
        result = ctx.try_fetch(report, cfg["name"], RAW.format(name=name), suffix=".md")
        if result is None:
            continue
        doc = parse_cheatsheet(name, result.read_text(), raw_sha256=result.sha256)
        if doc.sections:
            docs.append(doc)
        else:
            report.skipped += 1
    return docs, report.finish(docs)
