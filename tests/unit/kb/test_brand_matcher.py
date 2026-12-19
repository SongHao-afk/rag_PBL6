import json
from pathlib import Path

import pytest

from upig.kb.brand.matcher import (BrandIndex, damerau_levenshtein, fold, hostname_from_url, is_suffix_only,
                                   registered_domain, skeleton, to_unicode_host)
from upig.kb.brand.schema import Brand

FIXTURE = Path(__file__).parent / "brand_fixtures" / "brands.json"


@pytest.fixture(scope="module")
def index():
    brands = [Brand.model_validate(b) for b in json.loads(FIXTURE.read_text(encoding="utf-8"))]
    return BrandIndex(brands)


def types(signals, brand_id=None):
    return {s.type for s in signals if brand_id is None or s.brand_id == brand_id}


@pytest.mark.parametrize("host,expected", [
    ("www.paypal.com", "paypal.com"),
    ("login.paypal.com.evil.net", "evil.net"),
    ("x.blogspot.com", "x.blogspot.com"),          # private PSL suffix
    ("a.b.github.io", "b.github.io"),
    ("dichvucong.gov.vn", "dichvucong.gov.vn"),
    ("online.vietcombank.com.vn", "vietcombank.com.vn"),
    ("192.168.1.10", "192.168.1.10"),
    ("PAYPAL.COM.", "paypal.com"),
])
def test_registered_domain(host, expected):
    assert registered_domain(host) == expected


def test_public_suffix_is_never_a_domain():
    assert is_suffix_only("gov.vn") and is_suffix_only("blogspot.com") and is_suffix_only("com.vn")
    assert not is_suffix_only("dichvucong.gov.vn")


def test_normalization_helpers():
    assert fold("Ngân hàng Đông Á") == "ngan hang dong a"
    assert skeleton("paypa1") == skeleton("paypal")
    assert skeleton("rnicrosoft") == skeleton("microsoft")
    assert skeleton("pаypal") == skeleton("paypal")          # Cyrillic a
    assert to_unicode_host("xn--pypal-4ve.com") == "pаypal.com"
    assert damerau_levenshtein("paypal", "papyal") == 1           # transposition
    assert damerau_levenshtein("paypal", "paypall") == 1
    assert hostname_from_url("HTTPS://User:pw@WWW.PayPal.com:443/x?y#z") == "www.paypal.com"
    assert hostname_from_url("paypal.com/login") == "paypal.com"


def test_official_exact_and_subdomain(index):
    (entry, domain, kind), = index.official_matches("paypal.com")
    assert entry.brand.brand_id == "paypal" and kind == "exact_domain"
    (entry, domain, kind), = index.official_matches("www.paypal.com")
    assert kind == "official_subdomain" and domain == "paypal.com"
    assert index.official_matches("paypal.com.evil.net") == []


def test_public_suffix_seed_is_ignored(index):
    # a bad seed listing "gov.vn" must not make every *.gov.vn host official
    assert index.official_matches("scam-portal.gov.vn") == []
    assert index.official_matches("dichvucong.gov.vn")[0][0].brand.brand_id == "dichvucong"


def test_typosquat_digit_substitution(index):
    sigs = index.host_signals("paypa1.com")
    assert "typosquat" in types(sigs, "paypal")
    assert max(s.score for s in sigs if s.brand_id == "paypal") >= 0.85


def test_typosquat_edit_distance(index):
    assert "typosquat" in types(index.host_signals("paypall.com"), "paypal")
    assert "typosquat" in types(index.host_signals("micrsoft.com"), "microsoft")      # len 9 -> distance <= 2
    assert "typosquat" in types(index.host_signals("rnicrosoft.com"), "microsoft")


def test_homoglyph_punycode(index):
    puny = "pаypal".encode("idna").decode()
    assert puny.startswith("xn--")
    sigs = index.host_signals(puny + ".com")
    hg = [s for s in sigs if s.type == "homoglyph" and s.brand_id == "paypal"]
    assert hg and hg[0].score >= 0.9 and hg[0].detail["punycode"]


def test_combosquat(index):
    sigs = index.host_signals("paypal-secure-login.com")
    assert "combosquat" in types(sigs, "paypal")
    assert "combosquat" in types(index.host_signals("securepaypalverify.com"), "paypal")
    assert "combosquat" in types(index.host_signals("vietcombank-xacthuc.com"), "vietcombank")


def test_short_acronym_combosquat_requires_affixes(index):
    assert "combosquat" in types(index.host_signals("dhl-tracking.com"), "dhl")
    assert "combosquat" in types(index.host_signals("dhlparcel.net"), "dhl")
    assert "combosquat" not in types(index.host_signals("dhl-and-friends.com"), "dhl")
    assert not types(index.host_signals("vcbs.com"), "vietcombank")


def test_brand_in_subdomain(index):
    sigs = index.host_signals("login.paypal.com.evil.net")
    sub = [s for s in sigs if s.type == "brand_in_subdomain" and s.brand_id == "paypal"]
    assert sub and sub[0].score >= 0.85
    assert "brand_in_subdomain" in types(index.host_signals("paypal.account-check.net"), "paypal")


def test_tld_swap(index):
    sigs = index.host_signals("paypal.co")
    swap = [s for s in sigs if s.type == "tld_swap" and s.brand_id == "paypal"]
    assert swap and swap[0].score >= 0.7
    # ordinary ccTLD variants of a big brand are often legitimate -> weak
    weak = [s for s in index.host_signals("paypal.de") if s.type == "tld_swap"]
    assert weak and weak[0].score < 0.6


def test_private_suffix_blogspot(index):
    sigs = index.host_signals("shopee-verify.blogspot.com")
    assert "combosquat" in types(sigs, "shopee")
    assert index.official_matches("shopee-verify.blogspot.com") == []


@pytest.mark.parametrize("host", ["myapp.com", "app-store.net", "pineapple-farm.com", "snapple.com", "happy.com",
                                  "chaser.org", "applied-science.edu", "random-shop.net", "example.org"])
def test_short_or_embedded_tokens_do_not_fire(index, host):
    strong = [s for s in index.host_signals(host) if s.score >= 0.6]
    assert strong == [], (host, strong)


def test_short_brand_one_edit_is_weak(index):
    sigs = [s for s in index.host_signals("phase.com") if s.brand_id == "chase"]
    assert all(s.score < 0.6 for s in sigs)


def test_content_claims(index):
    sigs = index.content_signals("Đăng nhập PayPal", None)
    assert sigs and sigs[0].brand_id == "paypal" and sigs[0].score >= 0.6
    weak = index.content_signals("How to report PayPal phishing scams", None)
    assert weak and weak[0].score < 0.6
    viet = index.content_signals("Ngân hàng TMCP Ngoại thương Việt Nam - Internet Banking", None)
    assert viet and viet[0].brand_id == "vietcombank"
    assert index.content_signals("We sell pineapples and apps", "apply now") == []


def test_common_word_brand_mention_is_weak(index):
    sigs = [s for s in index.content_signals(None, "Fresh apple pie recipes for the season") if s.brand_id == "apple"]
    assert all(s.score < 0.6 for s in sigs)


def test_scores_are_bounded(index):
    for host in ["paypa1.com", "paypal-secure-login.com", "login.paypal.com.evil.net", "paypal.co",
                 "pаypal".encode("idna").decode() + ".com"]:
        for s in index.host_signals(host):
            assert 0.0 <= s.score <= 1.0
