"""Collector plumbing shared by every source: fetch context, offline mode, per-source report."""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field

from ..http import FetchBlocked, FetchResult, PoliteFetcher
from ..schema import utc_now

log = logging.getLogger(__name__)

# Phishing-domain vocabulary used for relevance filtering of broad sources (feeds, ATT&CK, CAPEC).
PHISHING_KEYWORDS = (
    r"phish", r"spearphish", r"smish", r"vish", r"quishing", r"credential harvest", r"credential phish",
    r"credential theft", r"steal(?:ing)? credentials", r"fake login", r"login page", r"sign-in page",
    r"impersonat", r"lookalike", r"look-alike", r"typosquat", r"homoglyph", r"homograph", r"punycode",
    r"brand abuse", r"adversary-in-the-middle", r"\baitm\b", r"phishing kit", r"phishing-as-a-service",
    r"\bphaas\b", r"social engineering", r"malicious link", r"malicious url", r"open redirect",
    r"business email compromise", r"\bbec\b", r"session cookie", r"mfa fatigue", r"consent phishing",
    r"device code", r"web portal capture", r"pharming", r"spoofed (?:site|domain|website|page)",
)
PHISHING_RE = re.compile("|".join(PHISHING_KEYWORDS), re.I)


class OfflineMiss(RuntimeError):
    """``--offline`` was requested but the resource is not cached yet."""


@dataclass
class SourceReport:
    source: str
    kb: str
    type: str
    fetched: int = 0
    kept: int = 0
    skipped: int = 0
    sections: int = 0
    blocked: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=utc_now)
    finished_at: str = ""

    def finish(self, documents) -> "SourceReport":
        self.kept = len(documents)
        self.sections = sum(len(d.sections) for d in documents)
        self.finished_at = utc_now()
        return self

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CollectContext:
    fetcher: PoliteFetcher
    offline: bool = False
    refresh: bool = False
    limit: int | None = None

    def fetch(self, source: str, url: str, *, suffix: str = "", refresh: bool = False,
              accept: str = "*/*") -> FetchResult:
        """Fetch with cache. ``refresh`` (or ``--refresh``) re-downloads when online."""
        if self.offline:
            hit = self.fetcher.cached(source, url)
            if hit is None:
                raise OfflineMiss(f"not cached: {url}")
            return hit
        use_cache = not (refresh or self.refresh)
        try:
            return self.fetcher.fetch(source, url, suffix=suffix, accept=accept, use_cache=use_cache)
        except FetchBlocked:
            raise
        except Exception as exc:
            # A refresh that fails on a transient/network error falls back to the last good copy.
            hit = None if use_cache else self.fetcher.cached(source, url)
            if hit is None:
                raise
            log.warning("[%s] refresh failed (%s); using cached copy from %s", source, exc, hit.retrieved_at)
            return hit

    def try_fetch(self, report: SourceReport, source: str, url: str, **kw) -> FetchResult | None:
        """Fetch, recording blocks/errors in ``report`` instead of raising."""
        try:
            result = self.fetch(source, url, **kw)
            report.fetched += 1
            return result
        except FetchBlocked as exc:
            report.blocked.append(f"{url}: {exc}")
            log.warning("[%s] blocked: %s", source, exc)
        except OfflineMiss as exc:
            report.errors.append(str(exc))
        except Exception as exc:                               # network / HTTP / size errors
            report.errors.append(f"{url}: {type(exc).__name__}: {str(exc)[:200]}")
            log.warning("[%s] fetch failed %s: %s", source, url, exc)
        return None


def tags_for(text: str, base: list[str] | None = None) -> list[str]:
    """Topic tags from text (deterministic keyword rules, used for filtering/diagnostics)."""
    rules = {
        "phishing": r"phish",
        "credential_harvesting": r"credential (?:harvest|theft|phish|collection)|steal(?:ing)? credentials|fake login|web portal capture",
        "brand_impersonation": r"impersonat|brand|masquerad|lookalike|look-alike",
        "typosquatting": r"typosquat|homoglyph|homograph|punycode|lookalike domain|soundsquat|bitsquat",
        "malicious_redirect": r"redirect",
        "social_engineering": r"social engineering|pretext",
        "aitm": r"adversary-in-the-middle|\baitm\b|session cookie",
        "mfa": r"multi-factor|multifactor|\bmfa\b|phishing-resistant",
        "authentication_forms": r"login form|password field|sign-in|authentication form|login page",
    }
    found = list(base or [])
    low = (text or "").lower()
    for tag, pattern in rules.items():
        if re.search(pattern, low) and tag not in found:
            found.append(tag)
    return found
