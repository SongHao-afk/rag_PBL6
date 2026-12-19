import json
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

from upig.config import Settings
from upig.kb.brand.wikidata import BrandCollector, Seed, claim_values, commons_thumb, load_seeds, shared_domains

ROOT = Path(__file__).resolve().parents[3]


def stmt(value, rank="normal", ended=False, kind="string"):
    dv = {"value": {"id": value} if kind == "item" else value}
    st = {"rank": rank, "mainsnak": {"snaktype": "value", "datavalue": dv}}
    if ended:
        st["qualifiers"] = {"P582": [{}]}
    return st


def entity(qid, label, desc, sites=(), aliases=(), extra=None, wiki=True):
    claims = {"P856": [stmt(s) if isinstance(s, str) else stmt(**s) for s in sites]}
    claims.update(extra or {})
    return {"id": qid, "labels": {"en": {"value": label}}, "descriptions": {"en": {"value": desc}},
            "aliases": {"en": [{"value": a} for a in aliases]}, "claims": claims,
            "sitelinks": {"enwiki": {}} if wiki else {}}


class FakeClient:
    def __init__(self, ents, searches):
        self.ents, self.searches, self.calls = ents, searches, []

    def search(self, term, lang="en", limit=7):
        self.calls.append(("search", term, lang))
        return [{"id": q} for q in self.searches.get(term, [])]

    def entities(self, ids, props="labels|aliases|descriptions|claims|sitelinks"):
        return {i: self.ents[i] for i in ids if i in self.ents}

    def labels(self, ids):
        return {i: self.ents[i]["labels"]["en"]["value"] for i in ids if i in self.ents}


@pytest.fixture
def collector():
    ents = {
        "Q1": entity("Q1", "Examplepay", "online payment company", sites=[
            "https://www.examplepay.com/", {"value": "https://old-examplepay.net", "ended": True},
            {"value": "https://deprecated-examplepay.org", "rank": "deprecated"},
            "https://www.facebook.com/examplepay"],
            aliases=["Example Pay"], extra={"P17": [stmt("Q9", kind="item")], "P749": [stmt("Q8", kind="item")]}),
        "Q2": entity("Q2", "Examplepay", "1999 film", wiki=True),
        "Q3": entity("Q3", "Examplepay Wallet", "mobile wallet app", sites=["https://wallet.examplepay.io"]),
        "Q8": entity("Q8", "Example Holdings", "holding company"),
        "Q9": entity("Q9", "Vietnam", "country in Southeast Asia"),
        "Q77": entity("Q77", "Totally Different", "village"),
    }
    searches = {"Examplepay": ["Q2", "Q1"], "Examplepay Wallet": ["Q3"]}
    client = FakeClient(ents, searches)
    root = Path(tempfile.mkdtemp(prefix="upig-brandwd-"))
    settings = replace(Settings(), data_dir=root)
    return BrandCollector(settings, client=client), client, root


def test_resolution_scores_candidates_and_logs(collector):
    col, client, root = collector
    seed = Seed(id="examplepay", name="Examplepay", qid="Q77", kind="payment",
                related=[{"name": "Examplepay Wallet"}])
    brand = col.collect_one(seed)
    assert brand.wikidata_qid == "Q1"                      # pinned Q77 rejected (name mismatch), film rejected
    domains = {d.domain for d in brand.official_domains}
    assert domains == {"examplepay.com", "examplepay.io", "wallet.examplepay.io"}
    assert "facebook.com" not in domains                   # platform page is not the brand's domain
    assert brand.country == "Vietnam" and brand.organization == "Example Holdings"
    assert "https://www.wikidata.org/wiki/Q1" in brand.verification_sources
    assert all(d.source.startswith("wikidata:") and d.source_url.startswith("https://www.wikidata.org/wiki/")
               for d in brand.official_domains)
    log = [json.loads(line) for line in (root / "brand" / "resolution_log.jsonl").read_text(encoding="utf-8").splitlines()]
    methods = [r["method"] for r in log]
    assert methods[0] == "pinned_rejected" and "search" in methods
    first_search = next(r for r in log if r["method"] == "search")
    assert first_search["qid"] == "Q1" and len(first_search["candidates"]) == 2


def test_unresolvable_seed_returns_none(collector):
    col, _, _ = collector
    brands, report = col.collect([Seed(id="nothing", name="Nothing Here")])
    assert brands == [] and report["unresolved"] == ["nothing"]


def test_claim_values_skip_deprecated_and_ended():
    ent = entity("Q1", "x", "y", sites=[{"value": "a", "rank": "preferred"}, "b", {"value": "c", "ended": True},
                                        {"value": "d", "rank": "deprecated"}])
    assert claim_values(ent, "P856") == ["a", "b"]


def test_shared_domains_flagged():
    from upig.kb.brand.schema import Brand, OfficialDomain
    a = Brand(brand_id="a", name="A", official_domains=[OfficialDomain(domain="x.com", source="t")])
    b = Brand(brand_id="b", name="B", official_domains=[OfficialDomain(domain="x.com", source="t")])
    assert shared_domains([a, b]) == {"x.com": ["a", "b"]}


def test_seed_file_is_valid():
    seeds = load_seeds(ROOT / "configs" / "brands_seed.yaml")
    assert 60 <= len(seeds) <= 100
    for s in seeds:
        assert s.id and s.name and s.kind
        assert not s.qid or s.qid.startswith("Q")
        for extra in s.extra_domains:
            assert extra.get("source_url"), s.id


def test_commons_thumb_url():
    assert commons_thumb("PayPal.svg") == \
        "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/PayPal.svg/512px-PayPal.svg.png"
