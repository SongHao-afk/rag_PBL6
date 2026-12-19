import json

import pytest

from upig.kb.reputation import openphish, phishtank
from upig.kb.reputation.schema import ReputationMatch
from upig.kb.reputation.service import ReputationService
from upig.kb.reputation.store import ReputationStore, make_entry, normalize_url, registered_domain, split_url
from upig.kb.reputation.virustotal import PRIVACY_NOTE, url_id

# All URLs below are synthetic test values (reserved/example-style names), not feed data.


@pytest.mark.parametrize("raw,expected", [
    ("HTTP://Example.COM:80/Login?a=1#frag", "http://example.com/Login?a=1"),
    ("https://example.com:443", "https://example.com/"),
    ("https://example.com:8443/x", "https://example.com:8443/x"),
    ("example.com/path", "http://example.com/path"),
    ("https://bücher.example/", "https://xn--bcher-kva.example/"),
    ("http://user@evil.example/p", "http://user@evil.example/p"),
    ("http://[2001:db8::1]:80/", "http://[2001:db8::1]/"),
])
def test_normalize_url(raw, expected):
    assert normalize_url(raw) == expected


def test_normalize_rejects_hostless():
    with pytest.raises(ValueError):
        split_url("http:///nohost")


def test_registered_domain_private_suffixes_and_bare_suffix():
    assert registered_domain("x.blogspot.com") == "x.blogspot.com"
    assert registered_domain("a.b.github.io") == "b.github.io"
    assert registered_domain("login.secure.example.co.uk") == "example.co.uk"
    assert registered_domain("blogspot.com") == "" and registered_domain("co.uk") == ""
    assert registered_domain("192.0.2.7") == ""


@pytest.fixture
def store(tmp_path):
    s = ReputationStore(tmp_path / "rep.sqlite")
    s.ingest([
        make_entry("http://paypa1-login.example.com/signin?x=1", "openphish", first_seen="2025-01-01", last_seen="2025-01-02"),
        make_entry("https://victim.blogspot.com/fake", "openphish"),
        make_entry("https://evil.github.io/login", "phishtank", verified=True, target="Example Bank",
                   reference_url="https://phishtank.example/detail/1"),
        make_entry("https://docs.google.com/forms/d/abc/viewform", "openphish"),
        make_entry("http://192.0.2.7/bank/login.php", "openphish"),
    ])
    return s


def test_lookup_url_level(store):
    res = store.lookup("HTTP://PAYPA1-LOGIN.example.com:80/signin?x=1#top")
    assert res.listed and [(m.source, m.match_level) for m in res.matches] == [("openphish", "url")]
    assert res.matches[0].first_seen == "2025-01-01"
    assert res.feed_snapshot.keys() == {"openphish", "phishtank"}


def test_lookup_host_level(store):
    res = store.lookup("http://paypa1-login.example.com/other")
    assert [(m.source, m.match_level) for m in res.matches] == [("openphish", "host")]


def test_lookup_registered_domain_level(store):
    res = store.lookup("https://cdn.paypa1-login.example.com/")
    assert [m.match_level for m in res.matches] == ["registered_domain"]


def test_private_suffix_tenants_stay_distinct(store):
    assert not store.lookup("https://someoneelse.blogspot.com/").listed
    assert not store.lookup("https://other.github.io/").listed
    assert store.lookup("https://victim.blogspot.com/another").matches[0].match_level == "host"


def test_bare_public_suffix_never_matches(tmp_path):
    s = ReputationStore(tmp_path / "r.sqlite")
    s.ingest([make_entry("https://blogspot.com/phish", "openphish")])   # entry whose host IS a suffix
    assert s.lookup("https://blogspot.com/phish").listed                  # exact URL still matches
    assert not s.lookup("https://innocent.blogspot.com/").listed          # no domain-level hit via suffix


def test_shared_platform_only_exact_url(store):
    assert store.lookup("https://docs.google.com/forms/d/abc/viewform").listed
    res = store.lookup("https://docs.google.com/document/d/benign")
    assert not res.listed and any("shared" in n for n in res.notes)
    assert not store.lookup("https://mail.google.com/").listed


def test_ip_host_level_but_no_domain_level(store):
    assert store.lookup("http://192.0.2.7/other").matches[0].match_level == "host"
    assert not store.lookup("http://192.0.2.8/bank/login.php").listed


def test_ingest_upsert_replace_and_stats(store):
    assert store.stats()["entries"] == 5
    n = store.ingest([make_entry("http://new.example.net/a", "openphish")], replace_source="openphish")
    assert n == 1
    stats = store.stats()
    assert stats["by_source"] == {"openphish": 1, "phishtank": 1}
    assert set(store.feed_snapshot()) == {"openphish", "phishtank"}
    store.ingest([make_entry("http://new.example.net/a", "openphish", first_seen="2024-01-01", last_seen="2026-01-01")])
    m = store.lookup("http://new.example.net/a").matches[0]
    assert (m.first_seen, m.last_seen) == ("2024-01-01", "2026-01-01")


def test_openphish_parse():
    text = "# comment\nhttps://a.example.org/x\n\nnot a url\nhttps://a.example.org/x#dup\nhttp://b.example.org\n"
    entries, invalid = openphish.parse_feed(text, retrieved_at="2025-06-01T00:00:00+00:00")
    assert [e.url_norm for e in entries] == ["https://a.example.org/x", "http://b.example.org/"]
    assert invalid == 1 and entries[0].source == "openphish" and entries[0].first_seen.startswith("2025-06-01")


def test_phishtank_parse_and_offline_snapshot(tmp_path, settings):
    records = [{"phish_id": "1", "url": "https://bank-verify.example/login", "phish_detail_url": "https://phishtank.example/1",
                "submission_time": "2025-01-01T00:00:00+00:00", "verified": "yes", "verification_time": "2025-01-02T00:00:00+00:00",
                "target": "Example Bank"}, {"url": "::::"}]
    (tmp_path / "raw" / "phishtank").mkdir(parents=True)
    (tmp_path / "raw" / "phishtank" / "online-valid.json").write_text(json.dumps(records), encoding="utf-8")
    entries, meta = phishtank.fetch_entries(settings, raw_dir=tmp_path / "raw", offline=True)
    assert len(entries) == 1 and entries[0].verified is True and entries[0].target == "Example Bank"
    assert meta["invalid_records"] == 1
    with pytest.raises(RuntimeError):                       # online without a key: refused, no request made
        phishtank.fetch_entries(settings, raw_dir=tmp_path / "raw", offline=False)


class FakeVT:
    def __init__(self):
        self.calls = []

    def lookup(self, url):
        self.calls.append(url)
        return ReputationMatch(source="virustotal", match_level="url", label="malicious"), "VirusTotal: 3 malicious"


def test_service_local_only_by_default(settings, store):
    svc = ReputationService(settings, store=store)
    assert svc.available and not svc.vt_enabled
    res = svc.lookup("http://paypa1-login.example.com/signin?x=1")
    assert res.listed and "virustotal" not in res.sources_checked
    assert not any("virustotal.com" in n for n in res.notes)


def test_service_with_virustotal_adds_privacy_note(settings, store):
    vt = FakeVT()
    svc = ReputationService(settings, store=store, vt_client=vt)
    res = svc.lookup("https://unknown.example/")
    assert vt.calls == ["https://unknown.example/"]
    assert PRIVACY_NOTE in res.notes and "virustotal" in res.sources_checked
    assert [m.source for m in res.matches] == ["virustotal"]


def test_service_empty_store(settings):
    svc = ReputationService(settings)
    assert not svc.available
    assert any("empty" in n for n in svc.lookup("https://a.example/").notes)


def test_vt_url_id():
    assert url_id("http://example.com/") == "aHR0cDovL2V4YW1wbGUuY29tLw"
