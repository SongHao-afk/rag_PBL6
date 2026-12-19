"""KB2 brand schema and the brand-verification result contract used by XAI/RAG/LLM.

Policy (kept from the U-PIG v3 Brand Lookup adapter): a domain that is missing from a brand's
official list is NEVER impersonation by itself. ``SUSPECTED_IMPERSONATION`` additionally needs
an affirmative brand signal (brand claimed in page content, brand token in the hostname, or a
lookalike/typosquatted/homoglyph registered domain) and a brand with known official domains.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BrandStatus = Literal[
    "OFFICIAL_DOMAIN",            # registered domain is in the brand's verified official list
    "SUSPECTED_IMPERSONATION",    # affirmative brand signal + non-official domain
    "BRAND_MENTIONED_UNVERIFIED", # brand signal exists but evidence is weak/ambiguous
    "NO_BRAND_DETECTED",          # no known brand signal found
    "UNAVAILABLE",                # brand KB missing / lookup failed
]
SignalType = Literal[
    "exact_domain",               # host/registered domain equals an official domain
    "official_subdomain",         # host is a subdomain of an official domain
    "typosquat",                  # small edit distance to an official registered domain label
    "homoglyph",                  # confusable-skeleton equal to an official label but raw label differs
    "tld_swap",                   # same label as an official domain under another suffix
    "combosquat",                 # brand token embedded in a longer hostname label (paypal-login)
    "brand_in_subdomain",         # brand token as a subdomain label of an unrelated domain
    "content_claim",              # brand alias in page title / visible text / form labels
    "logo_match",                 # verified visual logo match on a screenshot region
    "external_lookup",            # opinion from the external Brand Lookup service (v3 adapter)
]


class OfficialDomain(BaseModel):
    domain: str                    # registered domain or host, lowercase IDNA (e.g. "paypal.com")
    source: str                    # "wikidata:P856" | "manual" | ...
    source_url: str = ""           # verification source (Wikidata item URL, official doc page)


class Brand(BaseModel):
    brand_id: str                  # stable slug, e.g. "paypal"
    name: str
    organization: str = ""
    aliases: list[str] = Field(default_factory=list)
    official_domains: list[OfficialDomain] = Field(default_factory=list)
    logo_urls: list[str] = Field(default_factory=list)
    description: str = ""
    wikidata_qid: str = ""
    industry: str = ""
    country: str = ""
    verification_sources: list[str] = Field(default_factory=list)
    updated_at: str = ""


class BrandSignal(BaseModel):
    signal_id: str                 # e.g. "brand:typosquat:paypal"
    type: SignalType
    brand_id: str
    brand_name: str
    observed: str                  # sanitized observed value (domain label / short text token)
    matched: str = ""              # official domain / alias it matched
    score: float = 0.0             # strength in [0,1]
    detail: dict = Field(default_factory=dict)   # e.g. {"edit_distance": 1, "field": "title"}


class BrandVerification(BaseModel):
    """Result of verifying whether a site belongs to the brand it presents. Never changes the U-PIG label."""

    status: BrandStatus
    hostname: str
    registered_domain: str
    matched_brand: str | None = None          # brand_id of the best candidate
    matched_brand_name: str | None = None
    domain_in_official_list: bool = False
    typosquatting_score: float = 0.0          # max lookalike strength over brands, [0,1]
    signals: list[BrandSignal] = Field(default_factory=list)
    official_domains: list[str] = Field(default_factory=list)  # of the matched brand
    sources: list[str] = Field(default_factory=list)           # verification source URLs
    external_lookup: dict | None = None       # normalized v3 adapter result, if enabled
    policy: str = ("A non-official domain alone is never treated as impersonation; an affirmative "
                   "brand signal is required. Brand verification never changes the classifier label.")
    notes: list[str] = Field(default_factory=list)
