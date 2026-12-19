import json
import tempfile
from pathlib import Path

import pytest

from upig.kb.brand.repository import BrandRepository, open_existing
from upig.kb.brand.schema import Brand, OfficialDomain

FIXTURE = Path(__file__).parent / "brand_fixtures" / "brands.json"


@pytest.fixture
def tmp_path():
    # local replacement for pytest's tmp_path (the shared pytest temp root may be unwritable here)
    with tempfile.TemporaryDirectory(prefix="upig-brand-", ignore_cleanup_errors=True) as d:
        yield Path(d)


def fixture_brands():
    return [Brand.model_validate(b) for b in json.loads(FIXTURE.read_text(encoding="utf-8"))]


def test_round_trip_and_lookup(tmp_path):
    repo = BrandRepository(tmp_path / "brands.sqlite")
    repo.replace_all(fixture_brands())
    paypal = repo.get("paypal")
    assert paypal.name == "PayPal" and paypal.wikidata_qid == "Q483959"
    assert {d.domain for d in paypal.official_domains} == {"paypal.com", "paypal.me"}
    assert [b.brand_id for b, _ in repo.find_by_domain("www.paypal.com")] == ["paypal"]
    assert [d for _, d in repo.find_by_domain("paypal.com")] == ["paypal.com"]
    assert repo.find_by_domain("paypal.com.evil.net") == []
    assert repo.get("missing") is None
    assert "paypal" in repo.aliases()["paypal"]


def test_public_suffix_domain_is_dropped(tmp_path):
    repo = BrandRepository(tmp_path / "b.sqlite")
    repo.replace_all(fixture_brands())
    domains = {d.domain for d in repo.get("dichvucong").official_domains}
    assert domains == {"dichvucong.gov.vn"}
    assert repo.find_by_domain("anything.gov.vn") == []


def test_rebuild_is_idempotent(tmp_path):
    path = tmp_path / "b.sqlite"
    repo = BrandRepository(path)
    repo.replace_all(fixture_brands())
    first = repo.stats()
    repo.replace_all(fixture_brands())
    second = repo.stats()
    assert {k: v for k, v in first.items() if k != "built_at"} == {k: v for k, v in second.items() if k != "built_at"}
    assert first["brands"] == 10 and first["brands_with_domains"] == 9


def test_upsert_replaces_brand_rows(tmp_path):
    repo = BrandRepository(tmp_path / "b.sqlite")
    repo.upsert(Brand(brand_id="x", name="Xbrand", official_domains=[OfficialDomain(domain="old.com", source="t")]))
    repo.upsert(Brand(brand_id="x", name="Xbrand", official_domains=[OfficialDomain(domain="New.COM.", source="t")]))
    assert repo.find_by_domain("old.com") == []
    assert repo.find_by_domain("new.com")[0][0].brand_id == "x"
    assert repo.count() == 1


def test_open_existing(tmp_path):
    assert open_existing(tmp_path / "none.sqlite") is None
    empty = tmp_path / "empty.sqlite"
    BrandRepository(empty).close()
    assert open_existing(empty) is None
