from __future__ import annotations

import re

import pytest

from upig.kb.schema import KBDocument, Section
from upig.rag.chunking import (ChunkingConfig, atomize, chunk_document, chunk_documents, chunking_config,
                               embed_text, n_words, window)

CFG = ChunkingConfig(target_words=40, max_words=60, min_words=10, overlap_words=8)


def sentences(prefix: str, n: int, words_each: int = 6) -> str:
    # "Alpha0 w w w w w." style sentences; each sentence has a unique first word.
    return " ".join(f"{prefix.capitalize()}{i} " + " ".join(["filler"] * (words_each - 2)) + " end." for i in range(n))


def doc(sections, **kw) -> KBDocument:
    base = dict(doc_id="test:doc", kb="cyber", source="test", source_url="https://example.org/doc",
                title="T0000: Test Document", license="test-only", attack_ids=["T1566"], capec_ids=["CAPEC-98"])
    base.update(kw)
    return KBDocument(sections=[Section(heading=h, text=t, **extra) for h, t, *rest in sections
                                for extra in [rest[0] if rest else {}]], **base)


def test_config_validation():
    with pytest.raises(ValueError):
        ChunkingConfig(target_words=10, max_words=5)
    with pytest.raises(ValueError):
        ChunkingConfig(target_words=40, max_words=60, min_words=10, overlap_words=25)
    cfg = chunking_config({"chunking": {"target_words": 50, "max_words": 70, "min_words": 5, "overlap_words": 5},
                           "exclude_doc_ids": {"x:1": "reason"}})
    assert cfg.target_words == 50 and cfg.exclude_doc_ids == frozenset({"x:1"})


def test_atomize_respects_limit_and_prefers_paragraphs():
    text = sentences("a", 3) + "\n\n" + sentences("b", 20)
    atoms = atomize(text, 40)
    assert all(n_words(t) <= 40 for _, t in atoms)
    assert atoms[0] == ("\n\n", sentences("a", 3))          # short paragraph stays one atom
    long_word_run = " ".join(["x"] * 95)
    assert [n_words(t) for _, t in atomize(long_word_run, 40)] == [40, 40, 15]


def test_window_pieces_fit_overlap_and_cover_everything():
    text = sentences("s", 30)                                  # 180 words, one paragraph
    pieces = window(text, target=40, overlap=8)
    assert len(pieces) > 1
    assert all(n_words(p) <= 40 for p in pieces)
    for a, b in zip(pieces, pieces[1:]):
        last_sentence = re.findall(r"S\d+ [^.]*\.", a)[-1]
        assert b.startswith(last_sentence)                     # whole-sentence overlap
    covered = " ".join(pieces)
    for i in range(30):
        assert f"S{i} " in covered


def test_short_sections_are_packed_without_crossing_documents():
    d = doc([("Description", sentences("d", 2)), ("Detection", sentences("e", 2)), ("Mitigation", sentences("m", 2))])
    chunks = chunk_document(d, CFG)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.section == "Description | Detection | Mitigation"
    assert "Detection\nE0" in c.text
    assert c.source_url == d.source_url and c.attack_ids == ["T1566"] and c.license == "test-only"


def test_long_section_split_and_neighbours_kept_whole():
    d = doc([("Intro", sentences("i", 1)), ("Body", sentences("b", 30)), ("Outro", sentences("o", 8))])
    chunks = chunk_document(d, CFG)
    assert all(c.n_words <= CFG.max_words for c in chunks)
    assert chunks[0].section == "Intro | Body"                 # tiny intro goes in front of the first piece
    assert chunks[-1].section == "Outro" and chunks[-1].text == sentences("o", 8)
    body = [c for c in chunks if "Body" in c.section]
    assert len(body) >= 3


def test_chunk_ids_are_stable_unique_and_ordered():
    d = doc([("A", sentences("a", 12)), ("B", sentences("b", 12)), ("C", sentences("c", 12))])
    first = chunk_document(d, CFG)
    second = chunk_document(d, CFG)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)
    assert [c.chunk_index for c in first] == list(range(len(first)))
    assert first[0].chunk_id == "test:doc#000"


def test_page_range_is_propagated():
    d = doc([("P1", sentences("p", 3), {"page_start": 2, "page_end": 2}),
             ("P2", sentences("q", 3), {"page_start": 3, "page_end": 4})])
    c = chunk_document(d, CFG)[0]
    assert (c.page_start, c.page_end) == (2, 4)


def test_excluded_documents_are_skipped_and_reported():
    cfg = ChunkingConfig(target_words=40, max_words=60, min_words=10, overlap_words=8,
                         exclude_doc_ids=frozenset({"test:skip"}))
    keep = doc([("A", sentences("a", 3))], doc_id="test:keep")
    skip = doc([("A", sentences("a", 3))], doc_id="test:skip")
    chunks, excluded = chunk_documents([keep, skip], cfg)
    assert excluded == ["test:skip"]
    assert {c.doc_id for c in chunks} == {"test:keep"}


def test_embed_text_carries_title_and_section():
    c = chunk_document(doc([("Mitigations", sentences("m", 2))]), CFG)[0]
    assert embed_text(c).startswith("T0000: Test Document — Mitigations\n\n")
