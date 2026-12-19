import json
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

from upig.config import Settings
from upig.kb.brand.logo import LogoMatch
from upig.kb.brand.repository import BrandRepository
from upig.kb.brand.schema import Brand
from upig.kb.brand.verifier import BrandVerifier

FIXTURE = Path(__file__).parent / "brand_fixtures" / "brands.json"
AFFIRMATIVE = {"content_claim", "combosquat", "brand_in_subdomain", "typosquat", "homoglyph", "tld_swap", "logo_match"}


@pytest.fixture(scope="module")
def settings():
    root = Path(tempfile.mkdtemp(prefix="upig-brandkb-"))
    return replace(Settings(), data_dir=root, brand_db_path=root / "brand" / "brands.sqlite", brand_lookup_enabled=False)


@pytest.fixture(scope="module")
def verifier(settings):
    repo = BrandRepository(":memory:")
    repo.replace_all([Brand.model_validate(b) for b in json.loads(FIXTURE.read_text(encoding="utf-8"))])
    return BrandVerifier(settings, repository=repo)


@pytest.mark.parametrize("url,status,brand,signal", [
    ("https://paypal.com/signin", "OFFICIAL_DOMAIN", "paypal", "exact_domain"),
    ("https://www.paypal.com/", "OFFICIAL_DOMAIN", "paypal", "official_subdomain"),
    ("http://paypa1.com/login", "SUSPECTED_IMPERSONATION", "paypal", "typosquat"),
    ("https://" + "pаypal".encode("idna").decode() + ".com/", "SUSPECTED_IMPERSONATION", "paypal", "homoglyph"),
    ("https://paypal-secure-login.com/", "SUSPECTED_IMPERSONATION", "paypal", "combosquat"),
    ("https://login.paypal.com.evil.net/", "SUSPECTED_IMPERSONATION", "paypal", "brand_in_subdomain"),
    ("https://paypal.co/", "SUSPECTED_IMPERSONATION", "paypal", "tld_swap"),
    ("https://shopee-verify.blogspot.com/", "SUSPECTED_IMPERSONATION", "shopee", "combosquat"),
])
def test_status_policy(verifier, url, status, brand, signal):
    result = verifier.verify(url)
    assert result.status == status, result
    assert result.matched_brand == brand
    assert signal in {s.type for s in result.signals}
    assert result.domain_in_official_list == (status == "OFFICIAL_DOMAIN")
    if status == "SUSPECTED_IMPERSONATION":
        assert result.official_domains and result.typosquatting_score >= 0.0


def test_non_brand_domain(verifier):
    r = verifier.verify("https://random-shop.net/cart")
    assert r.status == "NO_BRAND_DETECTED" and r.matched_brand is None and r.typosquatting_score == 0.0


def test_non_official_domain_without_affirmative_signal_is_never_impersonation(verifier):
    for url, title in [("https://myapp-store.com", "Welcome"), ("https://news.example", "How to report PayPal phishing scams"),
                       ("https://phase.com", None), ("https://paypal.de", None), ("https://bakery.example", "Apple pie")]:
        r = verifier.verify(url, title=title)
        assert r.status != "SUSPECTED_IMPERSONATION", (url, r)
        assert not any(s.type in AFFIRMATIVE and s.score >= 0.6 for s in r.signals)


def test_content_claim_on_unrelated_domain(verifier):
    r = verifier.verify("https://secure-check.example/", title="Đăng nhập PayPal", text="Xác minh tài khoản PayPal")
    assert r.status == "SUSPECTED_IMPERSONATION" and r.matched_brand == "paypal"
    assert r.signals[0].type == "content_claim"


def test_content_claim_on_official_domain_stays_official(verifier):
    r = verifier.verify("https://www.paypal.com/vn/home", title="PayPal | Log in")
    assert r.status == "OFFICIAL_DOMAIN"


def test_brand_without_official_domains_is_only_mentioned(verifier):
    r = verifier.verify("https://zentra-login.example", title="Zentrabank Online")
    assert r.status == "BRAND_MENTIONED_UNVERIFIED" and r.matched_brand == "nodomain"


def test_sources_and_official_list(verifier):
    r = verifier.verify("https://paypa1.com")
    assert "https://www.wikidata.org/wiki/Q483959" in r.sources
    assert set(r.official_domains) == {"paypal.com", "paypal.me"}


def test_user_content_host_note(verifier):
    r = verifier.verify("https://docs.google.com/forms/d/e/x/viewform", title="Microsoft 365 sign in")
    assert r.status == "OFFICIAL_DOMAIN" and r.matched_brand == "google"
    assert any("user-generated" in n for n in r.notes)


def test_unavailable_when_db_missing(settings):
    v = BrandVerifier(settings)
    assert not v.available
    assert v.verify("https://paypal.com").status == "UNAVAILABLE"


class FakeLogo:
    available = True

    def __init__(self, brand_id):
        self.brand_id = brand_id
        self.calls = []

    def match_regions(self, screenshot_path, regions):
        self.calls.append((screenshot_path, regions))
        return [LogoMatch(region_id=regions[0]["region_id"], brand_id=self.brand_id, logo_file="x__0.png",
                          good_matches=40, inliers=25, inlier_ratio=0.62, score=0.83)]


def test_logo_match_signal_carries_region(settings):
    repo = BrandRepository(":memory:")
    repo.replace_all([Brand.model_validate(b) for b in json.loads(FIXTURE.read_text(encoding="utf-8"))])
    logo = FakeLogo("microsoft")
    v = BrandVerifier(settings, repository=repo, logo_matcher=logo)
    regions = [{"region_id": "cam_r1", "bbox_xyxy_original": [0, 0, 120, 60]}]
    r = v.verify("https://unrelated-host.example/", screenshot_path="shot.png", cam_regions=regions)
    assert r.status == "SUSPECTED_IMPERSONATION" and r.matched_brand == "microsoft"
    sig = next(s for s in r.signals if s.type == "logo_match")
    assert sig.detail["region_id"] == "cam_r1"
    # no regions -> matcher not called, no logo signal
    r2 = v.verify("https://unrelated-host.example/")
    assert r2.status == "NO_BRAND_DETECTED" and len(logo.calls) == 1


class FakeExternal:
    def __init__(self, payload):
        self.payload = payload

    def lookup(self, url):
        return dict(self.payload)


def test_external_lookup_never_overrides_official(settings):
    repo = BrandRepository(":memory:")
    repo.replace_all([Brand.model_validate(b) for b in json.loads(FIXTURE.read_text(encoding="utf-8"))])
    ext = FakeExternal({"status": "SUSPECTED_IMPERSONATION", "brand_name": "PayPal", "official_domains": ["paypal.com"],
                        "sources": ["https://example.org/x"]})
    v = BrandVerifier(settings, repository=repo, external=ext)
    official = v.verify("https://www.paypal.com")
    assert official.status == "OFFICIAL_DOMAIN" and official.external_lookup["status"] == "SUSPECTED_IMPERSONATION"
    other = v.verify("https://random-shop.net")
    assert other.status == "SUSPECTED_IMPERSONATION"
    assert any(s.type == "external_lookup" for s in other.signals)
    assert any("external Brand Lookup" in n for n in other.notes)
