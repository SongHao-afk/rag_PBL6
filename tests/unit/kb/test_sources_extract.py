from datetime import date

from conftest import FIXTURES, make_pdf

from upig.kb.sources.extract import (clean_text, group_by_top_heading, html_meta_date, html_sections,
                                     markdown_sections, parse_date, pdf_sections, strip_attack_citations)


def test_clean_text_normalizes_whitespace_keeps_paragraphs():
    assert clean_text("a  b\r\n\r\n\r\n\nc  ") == "a b\n\nc"


def test_strip_attack_citations_and_links():
    text = "Use [User Execution](https://attack.mitre.org/techniques/T1204) now. (Citation: Foo 2020)"
    assert strip_attack_citations(text) == "Use User Execution now."


def test_parse_date_variants():
    assert parse_date("2025-04-15T19:58:00.000Z") == date(2025, 4, 15)
    assert parse_date("Tue, 06 May 2025 10:00:00 +0000") == date(2025, 5, 6)
    assert parse_date("D:20231116013318Z") == date(2023, 11, 16)
    assert parse_date("") is None and parse_date("not a date") is None


def test_markdown_sections_heading_paths_and_code_preserved():
    title, sections = markdown_sections((FIXTURES / "cheatsheet.md").read_text(encoding="utf-8"))
    assert title == "Redirect Test Cheat Sheet"
    headings = [s.heading for s in sections]
    assert headings == ["Introduction", "Safe Redirects", "Safe Redirects > Example", "Dangerous Redirects"]
    intro = sections[0].text
    assert "phishing attacker reuse a trusted domain" in intro          # link + inline tag stripped
    assert '<?php header("Location: /home"); ?>' in sections[1].text   # code block kept verbatim
    assert "a < b" in sections[2].text


def test_html_sections_main_content_boilerplate_and_tail():
    html = (FIXTURES / "article.html").read_text(encoding="utf-8")
    title, sections = html_sections(html)
    assert title == "Kit Abuses Lookalike Login Pages"
    joined = "\n".join(s.text for s in sections)
    assert "Subscribe" not in joined and "Share on social" not in joined and "Copyright footer" not in joined
    headings = [s.heading for s in sections]
    assert "Kit Abuses Lookalike Login Pages > Infrastructure > Hosting" in headings
    infra = next(s for s in sections if s.heading.endswith("> Infrastructure"))
    assert "- Lookalike domain registration" in infra.text
    mitig = next(s for s in sections if s.heading.endswith("> Mitigations"))
    assert "Indicator | Type" in mitig.text
    assert html_meta_date(html) == date(2025, 5, 6)


def test_group_by_top_heading():
    _, sections = html_sections((FIXTURES / "sp800_63b_sample.html").read_text(encoding="utf-8"), min_chars=0)
    groups = [name for name, _ in group_by_top_heading(sections)]
    assert groups == ["Keywords", "Session Management", "Threats and Security Considerations"]


def test_pdf_sections_page_numbers(tmp_path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(make_pdf(["Page one phishing statistics overview text.",
                               "Page two lookalike domain counts and more words.",
                               "Page three closing remarks about brands."]))
    sections, meta = pdf_sections(path, pages_per_section=2, min_chars=10)
    assert [(s.page_start, s.page_end) for s in sections] == [(1, 2), (3, 3)]
    assert sections[0].heading == "Pages 1-2" and "Page two lookalike" in sections[0].text
    assert meta["Title"] == "Synthetic Test PDF"
