"""CTI feeds, APWG reports and the collect orchestration (offline)."""
import json
from datetime import date

from conftest import FIXTURES, make_pdf

from upig.kb import collect
from upig.kb.sources import apwg, cti_feeds
from upig.kb.sources.base import CollectContext

FEED = "https://blog.example.test/feed/"
ARTICLE = "https://blog.example.test/2025/05/kit-lookalike/?utm_source=rss"


def _feed_cfg(**kw):
    cfg = {"name": "testblog", "type": "rss_feeds", "publisher": "Test", "license": "test licence",
           "feeds": [{"url": FEED}], "min_relevance": 2, "min_feed_body_chars": 200, "min_article_chars": 100}
    cfg.update(kw)
    return cfg


def test_rss_keyword_filter_feed_body_and_article_fetch(ctx, fake_fetcher):
    fake_fetcher.add_file(FEED, "feed.xml", "application/rss+xml")
    fake_fetcher.add_file(ARTICLE, "article.html")
    docs, report = cti_feeds.collect(ctx, _feed_cfg())
    by_title = {d.title: d for d in docs}
    assert set(by_title) == {"Kit Abuses Lookalike Login Pages", "Full-text phishing campaign post"}
    assert report.skipped == 1                                         # earnings post filtered out
    page_doc = by_title["Kit Abuses Lookalike Login Pages"]
    assert page_doc.source_url == "https://blog.example.test/2025/05/kit-lookalike/"   # tracking query dropped
    assert page_doc.published == date(2025, 5, 6) and page_doc.kb == "cti"
    assert page_doc.attack_ids == ["T1557", "T1566.002"] and page_doc.extra["text_from"] == "article_page"
    assert "Another unrelated post teaser" not in page_doc.text          # "Related articles" tail trimmed
    feed_doc = by_title["Full-text phishing campaign post"]
    assert feed_doc.extra["text_from"] == "feed" and "T1078.004" in feed_doc.attack_ids
    assert [s.heading for s in feed_doc.sections] == ["Overview", "Detection"]
    assert "https://blog.example.test/2025/03/fulltext/" not in fake_fetcher.requests  # body came from feed


def test_rss_topic_feed_is_trusted(ctx, fake_fetcher):
    fake_fetcher.add_file(FEED, "feed.xml", "application/rss+xml")
    fake_fetcher.add_file(ARTICLE, "article.html")
    fake_fetcher.add("https://blog.example.test/2025/04/earnings/", "<article><p>" + "Quarterly text. " * 60 + "</p></article>")
    docs, report = cti_feeds.collect(ctx, _feed_cfg(feeds=[{"url": FEED, "topic_feed": True}]))
    assert len(docs) == 3 and report.skipped == 0


def test_apwg_discover_orders_latest_first():
    found = apwg.discover((FIXTURES / "apwg_index.html").read_text(encoding="utf-8"))
    assert [(y, p) for y, _, p, _ in found] == [(2025, "Q1"), (2024, "Q4"), (2024, "Q3"), (2015, "Q1-Q3")]
    assert found[0][3] == "https://docs.apwg.org/reports/apwg_trends_report_q1_2025.pdf"


def test_apwg_collect(ctx, fake_fetcher):
    index = "https://apwg.example.test/trendsreports/"
    fake_fetcher.add_file(index, "apwg_index.html")
    for q, y in (("q1", 2025), ("q4", 2024)):
        fake_fetcher.add(f"https://docs.apwg.org/reports/apwg_trends_report_{q}_{y}.pdf",
                         make_pdf([f"Phishing activity trends {q} {y}: unique phishing sites observed. " * 3,
                                   "Page 2: most-targeted industry sectors and brands this quarter. " * 2]),
                         "application/pdf")
    docs, report = apwg.collect(ctx, {"name": "apwg", "type": "apwg_reports", "index_url": index, "latest": 2})
    assert [d.doc_id for d in docs] == ["cti:apwg:trends-q1-2025", "cti:apwg:trends-q4-2024"]
    assert docs[0].title == "APWG Phishing Activity Trends Report, Q1 2025"
    assert [s.page_start for s in docs[0].sections] == [1, 2]


def test_build_kb_sources_fail_independently_and_load_documents(settings, fake_fetcher):
    fake_fetcher.add_file("https://example.test/attack.json", "attack_bundle.json", "text/plain")
    fake_fetcher.blocked.add("https://www.cisa.gov/")
    config = {"cyber": [
        {"name": "broken_capec", "type": "capec_xml", "url": "https://example.test/missing.xml", "allowlist": [98]},
        {"name": "bogus", "type": "no_such_type"},
        {"name": "mitre_attack", "type": "mitre_attack_stix", "url": "https://example.test/attack.json",
         "allowlist": ["T1566*"], "keyword_filter": False},
        {"name": "cisa", "type": "manual", "probe_url": "https://www.cisa.gov/"},
        {"name": "off", "type": "owasp_cheatsheets", "enabled": False},
    ]}
    reports = collect.build_kb(settings, "cyber", config=config, ctx=CollectContext(fetcher=fake_fetcher))
    assert reports["mitre_attack"]["kept"] == 2
    assert reports["broken_capec"]["kept"] == 0 and reports["broken_capec"]["errors"]
    assert reports["bogus"]["errors"] and reports["cisa"]["blocked"]
    assert reports["off"]["notes"] == ["disabled in configs/sources.yaml"]
    out = settings.data_dir / "processed" / "cyber" / "mitre_attack.jsonl"
    assert out.exists() and len(out.read_text(encoding="utf-8").splitlines()) == 2
    docs = collect.load_documents(settings, "cyber")
    assert [d.doc_id for d in docs] == ["attack:T1566", "attack:T1566.002"]
    assert collect.load_documents(settings, "cti") == []
    report = json.loads(collect.report_path(settings).read_text(encoding="utf-8"))
    assert report["totals"] == {"cyber": 2, "cti": 0} and "mitre_attack" in report["sources"]


def test_offline_mode_uses_cache_only(settings, fake_fetcher):
    url = "https://example.test/attack.json"
    fake_fetcher.add_file(url, "attack_bundle.json", "text/plain")
    cfg = {"cyber": [{"name": "mitre_attack", "type": "mitre_attack_stix", "url": url, "allowlist": ["T1566"],
                      "keyword_filter": False}]}
    collect.build_kb(settings, "cyber", config=cfg, ctx=CollectContext(fetcher=fake_fetcher))
    del fake_fetcher.routes[url]                       # "network" gone; cached copy must be used
    reports = collect.build_kb(settings, "cyber", config=cfg, ctx=CollectContext(fetcher=fake_fetcher, offline=True))
    assert reports["mitre_attack"]["kept"] == 1 and fake_fetcher.requests == [url]
    empty = CollectContext(fetcher=type(fake_fetcher)(settings.data_dir / "raw2"), offline=True)
    reports = collect.build_kb(settings, "cyber", config=cfg, ctx=empty)
    assert reports["mitre_attack"]["kept"] == 0 and "not cached" in reports["mitre_attack"]["errors"][0]
    assert any("previous output kept" in n for n in reports["mitre_attack"]["notes"])
