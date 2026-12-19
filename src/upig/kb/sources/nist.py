"""NIST: SP 800-63B-4 (HTML), CSRC glossary terms, and selected NIST PDFs (page-numbered)."""
from __future__ import annotations

import re

from bs4 import BeautifulSoup

from ..schema import KBDocument, Section
from .base import CollectContext, SourceReport, tags_for
from .extract import clean_text, group_by_top_heading, html_sections, parse_date, pdf_sections

LICENSE = ("NIST publication - U.S. Government work, not subject to copyright in the United States "
           "(17 U.S.C. 105); cite NIST as the source.")
SKIP_CHAPTERS = {"", "keywords", "references", "acknowledgments", "change log", "errata", "audience", "preface",
                 "list of symbols, abbreviations, and acronyms"}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def parse_sp800_63b(html: str, url: str, *, raw_sha256: str = "", doc_prefix: str = "nist:sp800-63b-4",
                    publication: str = "NIST SP 800-63B-4", short_name: str = "") -> list[KBDocument]:
    """One document per top-level chapter, anchored at the chapter's ``id``."""
    soup = BeautifulSoup(html, "lxml")
    anchors = {clean_text(h.get_text(" ", strip=True)): h.get("id", "") for h in soup.find_all("h1")}
    _, sections = html_sections(html, keep_heading_levels=("h1", "h2", "h3", "h4"))
    docs = []
    for chapter, secs in group_by_top_heading(sections):
        if chapter.lower() in SKIP_CHAPTERS or sum(len(s.text) for s in secs) < 200:
            continue
        anchor = anchors.get(chapter, "")
        renamed = [Section(heading=s.heading.split(" > ", 1)[1] if " > " in s.heading else s.heading, text=s.text)
                   for s in secs]
        docs.append(KBDocument(
            doc_id=f"{doc_prefix}:{_slug(chapter)}", kb="cyber", source="nist",
            source_url=f"{url}#{anchor}" if anchor else url, title=f"{short_name or publication}: {chapter}",
            sections=renamed, license=LICENSE, raw_sha256=raw_sha256,
            tags=tags_for(chapter + " " + " ".join(s.text[:2000] for s in secs), ["nist", "authentication"]),
            extra={"publication": publication, "chapter": chapter},
        ))
    return docs


def parse_glossary(html: str, term: str, url: str, *, raw_sha256: str = "") -> KBDocument | None:
    soup = BeautifulSoup(html, "lxml")
    name_el = soup.find(id="term-text")
    name = clean_text(name_el.get_text(" ", strip=True)) if name_el else term.replace("_", " ")
    lines = []
    i = 0
    while (definition := soup.find(id=f"term-def-text-{i}")) is not None:
        text = clean_text(definition.get_text(" ", strip=True))
        src_el = soup.find(id=f"term-def-sources-{i}")
        src = clean_text(src_el.get_text(" ", strip=True)) if src_el else ""
        if text:
            lines.append(f"- {text}" + (f" (Source: {src})" if src else ""))
        i += 1
    if not lines:
        return None
    sections = [Section(heading="Definitions", text="\n".join(lines))]
    return KBDocument(
        doc_id=f"nist:glossary:{term}", kb="cyber", source="nist", source_url=url,
        title=f"NIST CSRC Glossary: {name}", sections=sections, license=LICENSE, raw_sha256=raw_sha256,
        tags=tags_for(name + " " + sections[0].text, ["nist", "glossary"]), extra={"term": name},
    )


def parse_pdf(path, cfg: dict, *, raw_sha256: str = "") -> KBDocument | None:
    sections, meta = pdf_sections(path, pages_per_section=int(cfg.get("pages_per_section", 1)))
    if not sections:
        return None
    title = cfg.get("title") or meta.get("Title") or cfg["url"].rsplit("/", 1)[-1]
    published = parse_date(cfg.get("published")) or parse_date(meta.get("CreationDate"))
    return KBDocument(
        doc_id=cfg["doc_id"], kb=cfg.get("kb", "cyber"), source="nist", source_url=cfg.get("landing_url") or cfg["url"],
        title=title, sections=sections, published=published, modified=parse_date(meta.get("ModDate")),
        content_type="application/pdf", license=LICENSE, raw_sha256=raw_sha256,
        tags=tags_for(title + " " + meta.get("Keywords", "") + " " + meta.get("Subject", ""), ["nist"] + cfg.get("tags", [])),
        extra={"pdf_url": cfg["url"], "pages": sections[-1].page_end, "keywords": meta.get("Keywords", "")},
    )


def collect(ctx: CollectContext, cfg: dict) -> tuple[list[KBDocument], SourceReport]:
    name = cfg["name"]
    report = SourceReport(source=name, kb=cfg.get("kb", "cyber"), type=cfg["type"])
    docs: list[KBDocument] = []
    for item in cfg.get("html_publications", []):
        result = ctx.try_fetch(report, name, item["url"], suffix=".html")
        if result:
            got = parse_sp800_63b(result.read_text(), item["url"], raw_sha256=result.sha256,
                                  doc_prefix=item.get("doc_prefix", "nist:sp800-63b-4"),
                                  publication=item.get("publication", "NIST SP 800-63B-4"),
                                  short_name=item.get("short_name", ""))
            docs.extend(got)
            if not got:
                report.skipped += 1
    for term in cfg.get("glossary_terms", []):
        url = f"https://csrc.nist.gov/glossary/term/{term}"
        result = ctx.try_fetch(report, name, url, suffix=".html")
        if result:
            doc = parse_glossary(result.read_text(), term, url, raw_sha256=result.sha256)
            if doc:
                docs.append(doc)
            else:
                report.skipped += 1
    for item in cfg.get("pdfs", []):
        if not item.get("enabled", True):
            continue
        result = ctx.try_fetch(report, name, item["url"], suffix=".pdf")
        if result:
            doc = parse_pdf(result.path, item, raw_sha256=result.sha256)
            if doc:
                docs.append(doc)
            else:
                report.skipped += 1
    if ctx.limit:
        docs = docs[: ctx.limit]
    return docs, report.finish(docs)
