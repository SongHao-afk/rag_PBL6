"""Section-aware chunking of KB documents.

Rules (configurable in ``configs/rag.yaml``):

* A chunk never mixes two documents, so every chunk has exactly one citation (URL, title).
* A section up to ``max_words`` stays whole. Short neighbouring sections of the same document
  are packed together (up to ``target_words``; a section below ``min_words`` may push the pack
  up to ``max_words``), keeping their headings inside the chunk text.
* A longer section is split on the coarsest boundary that fits (paragraph, then line, then
  sentence, then words) into pieces of at most ``target_words``. Consecutive pieces of the same
  section overlap by up to ``overlap_words`` (whole units only), so a sentence near a cut is
  still seen with its context.
* The text that is embedded is ``"<title> — <section>\\n\\n<text>"`` (see :func:`embed_text`), so
  a chunk such as "Mitigations" still carries which technique it belongs to.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from upig.kb.schema import Chunk, KBDocument

# Sentence boundary: end punctuation, whitespace, then something that can start a sentence.
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_PARA_RE = re.compile(r"\n\s*\n")


def n_words(text: str) -> int:
    return len(text.split())


@dataclass(frozen=True)
class ChunkingConfig:
    target_words: int = 300
    max_words: int = 400
    min_words: int = 60
    overlap_words: int = 50
    exclude_doc_ids: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not 0 < self.min_words <= self.target_words <= self.max_words:
            raise ValueError("need 0 < min_words <= target_words <= max_words")
        if not 0 <= self.overlap_words < self.target_words // 2:
            raise ValueError("overlap_words must be in [0, target_words / 2)")


def load_rag_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def chunking_config(cfg: dict) -> ChunkingConfig:
    c = dict(cfg.get("chunking") or {})
    excluded = cfg.get("exclude_doc_ids") or {}
    return ChunkingConfig(
        target_words=int(c.get("target_words", 300)),
        max_words=int(c.get("max_words", 400)),
        min_words=int(c.get("min_words", 60)),
        overlap_words=int(c.get("overlap_words", 50)),
        exclude_doc_ids=frozenset(excluded),
    )


# --------------------------------------------------------------------------- splitting
Atom = tuple[str, str]  # (separator placed before it when it follows another atom, text)


def _split(text: str, limit: int, joiner: str, level: int) -> list[Atom]:
    """Split ``text`` into atoms of at most ``limit`` words on the coarsest boundary that works."""
    if n_words(text) <= limit:
        return [(joiner, text)]
    if level == 0:
        parts, sub = [p for p in text.split("\n") if p.strip()], "\n"
    elif level == 1:
        parts, sub = [s for s in _SENT_RE.split(text) if s.strip()], " "
    else:
        words = text.split()
        return [(joiner if i == 0 else " ", " ".join(words[i:i + limit])) for i in range(0, len(words), limit)]
    if len(parts) <= 1:
        return _split(text, limit, joiner, level + 1)
    out: list[Atom] = []
    for i, part in enumerate(parts):
        out.extend(_split(part.strip(), limit, joiner if i == 0 else sub, level + 1))
    return out


def atomize(text: str, limit: int) -> list[Atom]:
    atoms: list[Atom] = []
    for para in _PARA_RE.split(text):
        para = para.strip()
        if para:
            atoms.extend(_split(para, limit, "\n\n", 0))
    return atoms


def _join(atoms: list[Atom]) -> str:
    if not atoms:
        return ""
    return atoms[0][1] + "".join(sep + t for sep, t in atoms[1:])


def window(text: str, target: int, overlap: int) -> list[str]:
    """Split one long section into pieces of <= ``target`` words with whole-atom overlap."""
    pieces: list[str] = []
    cur: list[Atom] = []
    cur_w = 0
    for atom in atomize(text, target):
        w = n_words(atom[1])
        if cur and cur_w + w > target:
            pieces.append(_join(cur))
            tail: list[Atom] = []
            tw = 0
            for a in reversed(cur[1:]):          # never carry the whole previous piece
                aw = n_words(a[1])
                if tw + aw > overlap:
                    break
                tail.insert(0, a)
                tw += aw
            cur, cur_w = (tail, tw) if tw + w <= target else ([], 0)
        cur.append(atom)
        cur_w += w
    if cur:
        pieces.append(_join(cur))
    return pieces


# --------------------------------------------------------------------------- packing
@dataclass
class _Unit:
    heading: str
    text: str
    words: int
    page_start: int | None
    page_end: int | None
    whole: bool  # complete section (may be packed) vs. piece of a long section (stands alone)


def _units(doc: KBDocument, cfg: ChunkingConfig) -> list[_Unit]:
    units: list[_Unit] = []
    for s in doc.sections:
        w = n_words(s.text)
        if w == 0:
            continue
        if w <= cfg.max_words:
            units.append(_Unit(s.heading, s.text, w, s.page_start, s.page_end, True))
        else:
            for piece in window(s.text, cfg.target_words, cfg.overlap_words):
                units.append(_Unit(s.heading, piece, n_words(piece), s.page_start, s.page_end, False))
    return units


def _group_words(group: list[_Unit]) -> int:
    return sum(u.words for u in group)


def _can_absorb(prev: list[_Unit], tiny: list[_Unit], cfg: ChunkingConfig) -> bool:
    return all(u.whole for u in prev + tiny) and _group_words(prev) + _group_words(tiny) <= cfg.max_words


def _groups(units: list[_Unit], cfg: ChunkingConfig) -> list[list[_Unit]]:
    groups: list[list[_Unit]] = []
    buf: list[_Unit] = []

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        # A tiny pack that cannot grow any more joins the previous pack when that still fits.
        if _group_words(buf) < cfg.min_words and groups and _can_absorb(groups[-1], buf, cfg):
            groups[-1].extend(buf)
        else:
            groups.append(buf)
        buf = []

    for u in units:
        if not u.whole:
            bw = _group_words(buf)
            # A tiny intro section ("Description", "This section is informative.") that cannot
            # join the previous pack is put in front of the first piece of the long section.
            if buf and bw < cfg.min_words and not (groups and _can_absorb(groups[-1], buf, cfg)) \
                    and bw + u.words <= cfg.max_words:
                groups.append(buf + [u])
                buf = []
                continue
            flush()
            groups.append([u])
            continue
        bw = _group_words(buf)
        if buf and bw + u.words > cfg.target_words and not (bw < cfg.min_words and bw + u.words <= cfg.max_words):
            flush()
        buf.append(u)
    flush()
    return groups


def _chunk_text(group: list[_Unit]) -> tuple[str, str]:
    if len(group) == 1:
        return group[0].text, group[0].heading
    parts, headings = [], []
    for u in group:
        parts.append(f"{u.heading}\n{u.text}" if u.heading else u.text)
        if u.heading and u.heading not in headings:
            headings.append(u.heading)
    return "\n\n".join(parts), " | ".join(headings)


def chunk_document(doc: KBDocument, cfg: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i, group in enumerate(_groups(_units(doc, cfg), cfg)):
        text, section = _chunk_text(group)
        pages_s = [u.page_start for u in group if u.page_start is not None]
        pages_e = [u.page_end if u.page_end is not None else u.page_start for u in group if u.page_start is not None]
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}#{i:03d}",
            doc_id=doc.doc_id,
            kb=doc.kb,
            source=doc.source,
            source_url=doc.source_url,
            title=doc.title,
            section=section,
            text=text,
            chunk_index=i,
            n_words=n_words(text),
            published=doc.published,
            modified=doc.modified,
            attack_ids=list(doc.attack_ids),
            capec_ids=list(doc.capec_ids),
            tags=list(doc.tags),
            page_start=min(pages_s) if pages_s else None,
            page_end=max(pages_e) if pages_e else None,
            license=doc.license,
        ))
    return chunks


def chunk_documents(docs: list[KBDocument], cfg: ChunkingConfig) -> tuple[list[Chunk], list[str]]:
    """Chunk every document not excluded by config. Returns (chunks, excluded doc_ids found)."""
    chunks: list[Chunk] = []
    excluded: list[str] = []
    for doc in docs:
        if doc.doc_id in cfg.exclude_doc_ids:
            excluded.append(doc.doc_id)
            continue
        chunks.extend(chunk_document(doc, cfg))
    return chunks, excluded


def embed_text(chunk: Chunk) -> str:
    """Text given to the embedding model: document title and section first, then the body."""
    head = f"{chunk.title} — {chunk.section}" if chunk.section else chunk.title
    return f"{head}\n\n{chunk.text}"
