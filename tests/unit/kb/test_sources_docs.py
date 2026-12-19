"""OWASP, NIST, manual drop-in (CISA) collectors."""
from datetime import date

import yaml
from conftest import FIXTURES, make_pdf

from upig.kb.sources import manual, nist, owasp


def test_owasp_collect(ctx, fake_fetcher):
    fake_fetcher.add_file(owasp.RAW.format(name="Redirect_Test_Cheat_Sheet"), "cheatsheet.md", "text/plain")
    docs, report = owasp.collect(ctx, {"name": "owasp", "type": "owasp_cheatsheets",
                                       "cheatsheets": ["Redirect_Test_Cheat_Sheet", "Missing_Cheat_Sheet"]})
    assert len(docs) == 1 and report.fetched == 1 and len(report.errors) == 1     # missing one -> error, not crash
    doc = docs[0]
    assert doc.doc_id == "owasp:Redirect_Test_Cheat_Sheet"
    assert doc.source_url == "https://cheatsheetseries.owasp.org/cheatsheets/Redirect_Test_Cheat_Sheet.html"
    assert doc.title == "OWASP Redirect Test Cheat Sheet" and "CC BY-SA 4.0" in doc.license


def test_nist_glossary_parse():
    doc = nist.parse_glossary((FIXTURES / "glossary_term.html").read_text(encoding="utf-8"), "phishing",
                              "https://csrc.nist.gov/glossary/term/phishing")
    assert doc.doc_id == "nist:glossary:phishing" and doc.title == "NIST CSRC Glossary: phishing"
    text = doc.sections[0].text
    assert "fraudulent solicitation. (Source: NIST SP 800-12 Rev. 1)" in text
    assert "Official websites" not in text and text.count("\n- ") == 1


def test_nist_sp800_63b_chapters():
    url = "https://pages.nist.gov/800-63-4/sp800-63b.html"
    docs = nist.parse_sp800_63b((FIXTURES / "sp800_63b_sample.html").read_text(encoding="utf-8"), url,
                                short_name="NIST SP 800-63B-4")
    assert [d.doc_id for d in docs] == ["nist:sp800-63b-4:session-management",
                                        "nist:sp800-63b-4:threats-and-security-considerations"]   # Keywords skipped
    assert docs[0].source_url == url + "#sessmgmt"
    assert docs[0].title == "NIST SP 800-63B-4: Session Management"
    assert [s.heading for s in docs[0].sections] == ["Session Management", "Session Bindings"]


def test_nist_pdf(tmp_path, ctx, fake_fetcher):
    url = "https://nvlpubs.example.test/tn.pdf"
    fake_fetcher.add(url, make_pdf(["Phish Scale cues: urgency, brand impersonation, lookalike sender. " * 2] * 2),
                     "application/pdf")
    docs, report = nist.collect(ctx, {"name": "nist", "type": "nist", "pdfs": [
        {"url": url, "doc_id": "nist:tn-test", "title": "Test TN", "landing_url": "https://doi.org/x"},
        {"url": "https://x.test/off.pdf", "doc_id": "nist:off", "enabled": False}]})
    assert [d.doc_id for d in docs] == ["nist:tn-test"]
    doc = docs[0]
    assert doc.sections[0].page_start == 1 and doc.sections[1].page_start == 2
    assert doc.published == date(2025, 1, 15) and doc.source_url == "https://doi.org/x"
    assert fake_fetcher.requests == [url]                     # disabled PDF never requested


def test_manual_blocked_probe_and_dropin(tmp_path, ctx, fake_fetcher):
    fake_fetcher.blocked.add("https://www.cisa.gov/")
    root = tmp_path / "manual"
    folder = root / "cisa"
    folder.mkdir(parents=True)
    (folder / "guide.html").write_text((FIXTURES / "article.html").read_text(encoding="utf-8"), encoding="utf-8")
    (folder / "guide.pdf").write_bytes(make_pdf(["CISA style phishing guidance page one with enough text to be kept. " * 2]))
    (folder / "manifest.yaml").write_text(yaml.safe_dump({"documents": [
        {"file": "guide.html", "source_url": "https://www.cisa.gov/example-guidance", "title": "Guidance",
         "published": "2023-10-18", "tags": ["cisa"]},
        {"file": "guide.pdf", "source_url": "https://www.cisa.gov/example.pdf", "kb": "cti"},
        {"file": "../outside.html", "source_url": "https://x.test"},
        {"file": "guide.html"},
    ]}), encoding="utf-8")
    docs, report = manual.collect(ctx, {"name": "cisa", "type": "manual", "kb": "cyber",
                                        "probe_url": "https://www.cisa.gov/"}, manual_root=root)
    assert report.blocked and "403" in report.blocked[0]
    assert fake_fetcher.requests.count("https://www.cisa.gov/") == 1            # no retry with another identity
    assert [d.kb for d in docs] == ["cyber", "cti"]
    assert docs[0].title == "Guidance" and docs[0].published == date(2023, 10, 18)
    assert "T1566.002" in docs[0].attack_ids and "manual_dropin" in docs[0].tags
    assert docs[1].sections[0].page_start == 1
    assert len(report.errors) == 2                                              # traversal + missing source_url


def test_manual_without_manifest_notes(tmp_path, ctx):
    docs, report = manual.collect(ctx, {"name": "cisa_advisories", "type": "manual", "kb": "cti"},
                                  manual_root=tmp_path / "manual")
    assert docs == [] and any("manifest.yaml" in n for n in report.notes)
