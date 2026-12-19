import json
from datetime import date

from conftest import FIXTURES

from upig.kb.sources import attack, capec


# --------------------------------------------------------------------------- ATT&CK
def test_attack_allowlist_wildcard_and_filters(attack_bundle):
    docs, stats = attack.parse_bundle(attack_bundle, allowlist=["T1566*"], keyword_filter=False)
    assert [d.doc_id for d in docs] == ["attack:T1566", "attack:T1566.002"]
    assert stats["attack_version"] == "99.0"


def test_attack_revoked_deprecated_skipped_and_keyword_match(attack_bundle):
    docs, _ = attack.parse_bundle(attack_bundle, allowlist=[], keyword_filter=True, min_keyword_score=3)
    ids = {d.doc_id for d in docs}
    assert "attack:T1192" not in ids and "attack:T1999" not in ids      # revoked / deprecated
    assert "attack:T1561" not in ids                                       # irrelevant
    assert "attack:T1777" in ids                                           # keyword-matched
    assert next(d for d in docs if d.doc_id == "attack:T1777").extra["selected_by"] == "keyword"


def test_attack_document_content(attack_bundle):
    docs, _ = attack.parse_bundle(attack_bundle, allowlist=["T1566.002"], keyword_filter=False)
    doc = docs[0]
    assert doc.title == "T1566.002: Phishing: Spearphishing Link"
    assert doc.source_url == "https://attack.mitre.org/techniques/T1566/002"
    assert doc.attack_ids == ["T1566.002", "T1566"]
    assert doc.published == date(2020, 3, 2) and doc.modified == date(2025, 10, 24)
    sections = {s.heading: s.text for s in doc.sections}
    assert set(sections) == {"Description", "Detection", "Mitigations"}
    assert "(Citation" not in sections["Description"] and "leveraging User Execution" in sections["Description"]
    assert "Detection Strategy for Spearphishing Links" in sections["Detection"]
    assert "(Windows) Correlate email link clicks" in sections["Detection"]
    assert sections["Mitigations"] == "- M1017 User Training: Train users to identify suspicious links."
    assert "revoked relationship" not in doc.text
    assert doc.extra["tactics"] == ["initial-access"] and "ATT&CK" in doc.license


def test_attack_collect_reports_missing_allowlist(ctx, fake_fetcher):
    url = "https://example.test/enterprise-attack.json"
    fake_fetcher.add_file(url, "attack_bundle.json", "text/plain")
    docs, report = attack.collect(ctx, {"name": "mitre_attack", "type": "mitre_attack_stix", "url": url,
                                        "allowlist": ["T1566", "T1598"], "keyword_filter": False})
    assert [d.doc_id for d in docs] == ["attack:T1566"]
    assert report.kept == 1 and report.fetched == 1
    assert any("T1598" in n for n in report.notes)


# --------------------------------------------------------------------------- CAPEC
def test_capec_parse():
    data = (FIXTURES / "capec_sample.xml").read_bytes()
    docs, stats = capec.parse_capec(data, allowlist=[98], keyword_filter=True)
    ids = [d.doc_id for d in docs]
    assert ids == ["capec:98", "capec:630"]                 # deprecated 500, buffer overflow, GPS spoofing excluded
    assert stats["capec_version"] == "9.9"
    doc = docs[0]
    assert doc.title == "CAPEC-98: Phishing"
    assert doc.source_url == "https://capec.mitre.org/data/definitions/98.html"
    assert doc.attack_ids == ["T1566.002"] and doc.capec_ids == ["CAPEC-98"]
    sections = {s.heading: s.text for s in doc.sections}
    assert list(sections) == ["Description", "Extended Description", "Execution Flow", "Prerequisites",
                              "Consequences", "Mitigations", "Example Instances"]
    assert sections["Extended Description"] == "First paragraph.\nSecond paragraph."
    assert "- [Explore] [Obtain domain] Register a lookalike domain." in sections["Execution Flow"]
    assert "Techniques: Register a typosquatted domain." in sections["Execution Flow"]
    assert doc.published == date(2014, 6, 23) and doc.modified == date(2022, 9, 29)
    assert doc.extra["related_cwe"] == ["CWE-451"] and doc.extra["related_capec"] == ["CAPEC-407"]
    assert docs[1].extra["selected_by"] == "keyword"


def test_capec_xml_parser_does_not_resolve_entities():
    evil = b"""<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]>
    <Attack_Pattern_Catalog xmlns="http://capec.mitre.org/capec-3" Version="1"><Attack_Patterns>
    <Attack_Pattern ID="98" Name="Phishing" Status="Draft"><Description>&e;</Description></Attack_Pattern>
    </Attack_Patterns></Attack_Pattern_Catalog>"""
    docs, _ = capec.parse_capec(evil, allowlist=[98])
    assert "root:" not in json.dumps(docs[0].model_dump(mode="json"))
