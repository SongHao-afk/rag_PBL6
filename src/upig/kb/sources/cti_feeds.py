"""Vendor threat-intelligence blogs via RSS/Atom (KB3): phishing-filtered, full article text.

Entries come from the publisher's own feeds. Topic feeds (a publisher's "phishing" tag) are trusted
as relevant; general feeds are keyword-filtered. Articles whose feed item carries the full body
(``content:encoded``) are parsed from the feed; otherwise the article page is fetched (robots.txt
respected, honest User-Agent).
"""
from __future__ import annotations

import logging
import re
from urllib.parse import urlsplit, urlunsplit

import feedparser

from ..schema import KBDocument
from .base import PHISHING_RE, CollectContext, SourceReport
from .extract import parse_date, strip_html
from .web import parse_page

log = logging.getLogger(__name__)


def canonical(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, "", ""))


def relevance(entry, extra_text: str = "") -> int:
    """Distinct phishing keywords in title/summary/tags (+ optional body); title hits weigh 2."""
    title = entry.get("title", "")
    tags = " ".join(t.get("term", "") for t in entry.get("tags", []) or [])
    summary = strip_html(entry.get("summary", ""))
    hits = {m.group(0).lower() for m in PHISHING_RE.finditer(" ".join((summary, tags, extra_text)))}
    return len(hits) + (2 if PHISHING_RE.search(title) else 0)


def _entry_body(entry) -> str:
    for content in entry.get("content", []) or []:
        if content.get("value"):
            return content["value"]
    return ""


def collect(ctx: CollectContext, cfg: dict) -> tuple[list[KBDocument], SourceReport]:
    name = cfg["name"]
    report = SourceReport(source=name, kb=cfg.get("kb", "cti"), type=cfg["type"])
    min_score = int(cfg.get("min_relevance", 2))
    max_articles = int(cfg.get("max_articles", 40))
    if ctx.limit:
        max_articles = min(max_articles, ctx.limit)
    exclude = re.compile(cfg["exclude_title"], re.I) if cfg.get("exclude_title") else None
    candidates: dict[str, tuple[dict, bool, int]] = {}
    for feed in cfg.get("feeds", []):
        pages = int(feed.get("pages", 1))
        feed_min = int(feed.get("min_relevance", min_score))
        for page in range(1, pages + 1):
            url = feed["url"] if page == 1 else f"{feed['url']}?paged={page}"
            # feeds change constantly: re-download unless running offline
            result = ctx.try_fetch(report, name, url, suffix=".xml", refresh=True)
            if result is None:
                break
            parsed = feedparser.parse(result.read_bytes())
            if not parsed.entries:
                report.notes.append(f"feed returned no entries: {url}")
                break
            for entry in parsed.entries:
                link = entry.get("link")
                if link:
                    key = canonical(link)
                    _, was_trusted, was_min = candidates.get(key, (None, False, feed_min))
                    candidates[key] = (entry, bool(feed.get("topic_feed")) or was_trusted, min(feed_min, was_min))
    docs: list[KBDocument] = []
    for key, (entry, trusted, needed) in sorted(candidates.items(), key=lambda kv: kv[1][0].get("published_parsed") or (),
                                                reverse=True):
        if len(docs) >= max_articles:
            break
        if exclude and exclude.search(entry.get("title", "")):
            report.skipped += 1
            continue
        body = _entry_body(entry)
        if not trusted and relevance(entry, strip_html(body)[:8000]) < needed:
            report.skipped += 1
            continue
        published = parse_date(entry.get("published_parsed") or entry.get("updated_parsed") or entry.get("published"))
        tags = [cfg.get("tag", name)] + [t.get("term", "").strip().lower() for t in entry.get("tags", []) or [] if t.get("term")]
        meta = {"publisher": cfg.get("publisher", ""), "feed_trusted_topic": trusted,
                "authors": [a.get("name", "") for a in entry.get("authors", []) or [] if a.get("name")]}
        doc = None
        if len(strip_html(body)) >= int(cfg.get("min_feed_body_chars", 2500)):
            doc = parse_page(None, key, source=name, kb=report.kb, doc_prefix=f"cti:{name}", title=entry.get("title", ""),
                             published=published, tags=tags, license=cfg.get("license", ""),
                             extra={**meta, "text_from": "feed"}, html=f"<html><body><article>{body}</article></body></html>")
        if doc is None:
            result = ctx.try_fetch(report, name, entry.get("link"), suffix=".html")
            if result is None:
                continue
            doc = parse_page(result, key, source=name, kb=report.kb, doc_prefix=f"cti:{name}", title=entry.get("title", ""),
                             published=published, tags=tags, license=cfg.get("license", ""),
                             extra={**meta, "text_from": "article_page"})
        if doc is None or sum(len(s.text) for s in doc.sections) < int(cfg.get("min_article_chars", 500)):
            report.skipped += 1
            continue
        docs.append(doc)
    return docs, report.finish(docs)
