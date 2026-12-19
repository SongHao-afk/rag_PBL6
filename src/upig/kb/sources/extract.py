"""Text extraction helpers: HTML / Markdown / PDF -> heading-structured ``Section`` lists.

Section boundaries follow the source's own headings so the RAG chunker never splits a chunk
across topics, and citations can name the section a statement came from.
"""
from __future__ import annotations

import email.utils
import re
import time
import unicodedata
from datetime import date, datetime
from pathlib import Path

from bs4 import BeautifulSoup, Comment, Tag

from ..schema import Section

_WS = re.compile(r"[ \t  -​  　]+")
_MANY_NL = re.compile(r"\n{3,}")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\((?:[^()]|\([^)]*\))*\)")
_ATTACK_CITATION = re.compile(r"\(Citation:[^)]*\)")
_HTML_TAG = re.compile(r"<[^>]+>")
_INLINE_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9\-]*(?:\s[^<>]*)?/?>")   # real tags only, not "a < b" or "<?php"

BOILERPLATE_TAGS = ("script", "style", "noscript", "svg", "nav", "footer", "header", "aside",
                    "form", "button", "iframe", "template", "select", "input", "picture", "video", "audio")
BOILERPLATE_HINTS = ("breadcrumb", "share", "social", "newsletter", "subscribe", "cookie", "related-post",
                     "related_posts", "relatedposts", "sidebar", "site-footer", "site-header", "skip-link",
                     "author-bio", "comment", "promo", "advert", "table-of-contents", "toc-container", "menu")
BLOCK_TAGS = ("p", "li", "pre", "blockquote", "dt", "dd", "figcaption", "table")
HEADING_TAGS = ("h1", "h2", "h3", "h4")


def clean_text(text: str) -> str:
    """Normalize unicode/whitespace while keeping paragraph breaks."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _MANY_NL.sub("\n\n", text).strip()


def strip_markdown_links(text: str) -> str:
    """``[label](url)`` -> ``label`` and drop images; keeps the readable text only."""
    return _MD_LINK.sub(lambda m: m.group(1) if not m.group(0).startswith("!") else "", text)


def strip_attack_citations(text: str) -> str:
    return clean_text(strip_markdown_links(_ATTACK_CITATION.sub("", text or "")))


def strip_html(text: str) -> str:
    return clean_text(_HTML_TAG.sub(" ", text or ""))


# ----------------------------------------------------------------------------- dates
def parse_date(value) -> date | None:
    """Accept ISO strings, RFC 822 strings, ``time.struct_time`` or datetime/date objects."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, time.struct_time):
        return date(value.tm_year, value.tm_mon, value.tm_mday)
    text = str(value).strip()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            return None
    try:
        return email.utils.parsedate_to_datetime(text).date()
    except (TypeError, ValueError, IndexError):
        pass
    m = re.match(r"D:(\d{4})(\d{2})(\d{2})", text)          # PDF date "D:20250612..."
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            return None
    return None


# ----------------------------------------------------------------------------- markdown
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def markdown_sections(markdown: str, *, max_level: int = 3, drop_code: bool = False) -> tuple[str, list[Section]]:
    """Split Markdown on headings up to ``max_level``. Returns (h1 title, sections)."""
    text = re.sub(r"<!--.*?-->", "", markdown or "", flags=re.S)
    title = ""
    sections: list[Section] = []
    stack: list[str] = []
    heading = ""
    buf: list[str] = []
    in_code = False

    def flush():
        body = clean_text("\n".join(buf))
        if body:
            sections.append(Section(heading=heading, text=body))

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            if not drop_code:
                buf.append(line)
            continue
        if in_code:
            if not drop_code:
                buf.append(line)
            continue
        line = _INLINE_TAG.sub("", strip_markdown_links(line))      # prose only; code kept verbatim
        m = _MD_HEADING.match(line)
        if m and len(m.group(1)) <= max_level:
            level, name = len(m.group(1)), strip_markdown_links(m.group(2)).strip()
            if level == 1 and not title:
                title = name
                flush(); buf = []
                heading = ""
                continue
            flush(); buf = []
            stack = stack[: max(0, level - 2)] + [name]
            heading = " > ".join(stack)
            continue
        buf.append(line)
    flush()
    return title, sections


# ----------------------------------------------------------------------------- HTML
def _is_boilerplate(tag: Tag) -> bool:
    if not isinstance(tag, Tag) or tag.attrs is None:
        return False
    if tag.get("role") in ("navigation", "banner", "contentinfo", "complementary"):
        return True
    if tag.get("aria-hidden") == "true":
        return True
    names = " ".join([" ".join(tag.get("class") or []), str(tag.get("id") or "")]).lower()
    return any(hint in names for hint in BOILERPLATE_HINTS)


def _block_text(tag: Tag) -> str:
    if tag.name == "table":
        rows = []
        for tr in tag.find_all("tr"):
            cells = [clean_text(c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if cells:
                rows.append(" | ".join(cells))
        return "\n".join(rows)
    if tag.name == "pre":
        return clean_text(tag.get_text("\n"))
    text = clean_text(tag.get_text(" ", strip=True))
    return ("- " + text) if (tag.name == "li" and text) else text


def html_root(soup: BeautifulSoup) -> Tag:
    articles = soup.find_all("article")
    if articles:
        return max(articles, key=lambda a: len(a.get_text(" ", strip=True)))
    for finder in (lambda: soup.find("main"), lambda: soup.find(attrs={"role": "main"}),
                   lambda: soup.find(id=re.compile(r"^(content|main-content|main)$"))):
        node = finder()
        if node is not None and len(node.get_text(" ", strip=True)) > 200:
            return node
    return soup.body or soup


def html_sections(html: str, *, min_chars: int = 400, keep_heading_levels=HEADING_TAGS,
                  root_selector: str | None = None, heading_path: bool = True) -> tuple[str, list[Section]]:
    """Main-content extraction with heading-based sections. Returns (page title, sections).

    With ``heading_path`` a section heading is the path of open headings ("Chapter > Topic").
    """
    soup = BeautifulSoup(html or "", "lxml")
    title = ""
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        title = clean_text(og["content"])
    elif soup.title:
        title = clean_text(soup.title.get_text(" ", strip=True))
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    root = soup.select_one(root_selector) if root_selector else None
    root = root or html_root(soup)
    for tag in root.find_all(BOILERPLATE_TAGS):
        tag.decompose()
    for tag in list(root.find_all(True)):
        if tag.attrs is not None and _is_boilerplate(tag):
            tag.decompose()
    sections: list[Section] = []
    heading = ""
    stack: list[tuple[int, str]] = []          # (level, name) of the open headings
    buf: list[str] = []
    seen_ids: set[int] = set()

    def flush():
        body = clean_text("\n".join(b for b in buf if b))
        if body:
            sections.append(Section(heading=heading, text=body))

    wanted = tuple(keep_heading_levels) + BLOCK_TAGS
    for tag in root.find_all(wanted):
        if any(id(p) in seen_ids for p in tag.parents):
            continue                       # text already captured by an enclosing block
        if tag.name in keep_heading_levels:
            name = clean_text(tag.get_text(" ", strip=True))
            if name:
                flush(); buf = []
                level = int(tag.name[1])
                stack = [(lv, nm) for lv, nm in stack if lv < level] + [(level, name)]
                heading = " > ".join(nm for _, nm in stack) if heading_path else name
            continue
        seen_ids.add(id(tag))
        text = _block_text(tag)
        if text:
            buf.append(text)
    flush()
    total = sum(len(s.text) for s in sections)
    if total < min_chars:
        fallback = trafilatura_sections(html)
        if sum(len(s.text) for s in fallback) > total:
            sections = fallback
    if not title:
        h1 = soup.find("h1")
        title = clean_text(h1.get_text(" ", strip=True)) if h1 else ""
    return title, sections


def trafilatura_sections(html: str) -> list[Section]:
    try:
        import trafilatura
    except ImportError:
        return []
    md = trafilatura.extract(html, output_format="markdown", include_tables=True,
                             include_comments=False, favor_precision=True) or ""
    _, sections = markdown_sections(md)
    if not sections and md.strip():
        sections = [Section(heading="", text=clean_text(md))]
    return sections


def html_meta_date(html: str) -> date | None:
    soup = BeautifulSoup(html or "", "lxml")
    for attrs in ({"property": "article:published_time"}, {"name": "date"}, {"itemprop": "datePublished"},
                  {"name": "citation_publication_date"}, {"name": "DC.date"}):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content") and (d := parse_date(tag["content"])):
            return d
    t = soup.find("time", attrs={"datetime": True})
    return parse_date(t["datetime"]) if t else None


# ----------------------------------------------------------------------------- PDF
def pdf_pages(path: Path) -> tuple[list[str], dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(clean_text(page.extract_text() or ""))
        except Exception:                    # malformed page: keep numbering stable
            pages.append("")
    meta = {}
    try:
        info = reader.metadata or {}
        meta = {k.lstrip("/"): str(v) for k, v in info.items()}
    except Exception:
        meta = {}
    return pages, meta


def pdf_sections(path: Path, *, pages_per_section: int = 2, min_chars: int = 80) -> tuple[list[Section], dict]:
    pages, meta = pdf_pages(path)
    sections = []
    for start in range(0, len(pages), pages_per_section):
        group = pages[start:start + pages_per_section]
        body = clean_text("\n\n".join(group))
        if len(body) < min_chars:
            continue
        first, last = start + 1, start + len(group)
        heading = f"Page {first}" if first == last else f"Pages {first}-{last}"
        sections.append(Section(heading=heading, text=body, page_start=first, page_end=last))
    return sections, meta


def group_by_top_heading(sections: list[Section]) -> list[tuple[str, list[Section]]]:
    """Group path-headed sections ("A > B") by their first path component, in order."""
    groups: list[tuple[str, list[Section]]] = []
    for sec in sections:
        top = sec.heading.split(" > ", 1)[0]
        if not groups or groups[-1][0] != top:
            groups.append((top, []))
        groups[-1][1].append(sec)
    return groups
