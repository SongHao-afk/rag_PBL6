"""Brand verification: does the site belong to the brand it presents?

Combines the local brand KB (exact domain, lookalike, combosquat, subdomain and content signals),
optional visual logo verification on Grad-CAM regions, and the optional external Brand Lookup
service reused from U-PIG v3. The result is *external verification evidence* for the explainer;
it never changes the U-PIG label.

Status policy:
* OFFICIAL_DOMAIN — host/registered domain is in a brand's verified official list (always wins
  over every other signal, including the external service's opinion);
* SUSPECTED_IMPERSONATION — an affirmative signal (score >= AFFIRMATIVE_MIN of type content_claim,
  combosquat, brand_in_subdomain, typosquat, homoglyph, tld_swap or logo_match) for a brand that
  has known official domains, on a domain that is not official for it;
* BRAND_MENTIONED_UNVERIFIED — only weak or ambiguous brand signals;
* NO_BRAND_DETECTED — nothing found; UNAVAILABLE — brand KB missing.
A domain missing from an official list is never impersonation by itself: Wikidata (P856) lists
only primary websites, so many legitimate secondary domains are absent.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .matcher import (AFFIRMATIVE_MIN, AFFIRMATIVE_TYPES, LOOKALIKE_TYPES, BrandIndex, hostname_from_url,
                      registered_domain, to_ascii_host)
from .repository import BrandRepository, open_existing
from .schema import Brand, BrandSignal, BrandVerification

log = logging.getLogger(__name__)
CORROBORATION_BONUS = 0.1
# Official infrastructure that serves user-generated content: OFFICIAL_DOMAIN there says who runs
# the host, not that the page itself is legitimate (phishing kits are often hosted on these).
USER_CONTENT_HOSTS = {
    "docs.google.com", "sites.google.com", "drive.google.com", "forms.gle", "storage.googleapis.com",
    "firebasestorage.googleapis.com", "script.google.com", "forms.office.com", "forms.microsoft.com",
    "onedrive.live.com", "1drv.ms", "sharepoint.com", "dropbox.com", "www.dropbox.com",
    "dl.dropboxusercontent.com", "github.com", "gist.github.com", "raw.githubusercontent.com",
    "notion.so", "notion.site", "linktr.ee", "t.me", "telegra.ph", "bit.ly", "tinyurl.com",
}


class BrandVerifier:
    def __init__(self, settings, repository: BrandRepository | None = None, external=None, logo_matcher=None):
        self.settings = settings
        self.repository = repository if repository is not None else open_existing(settings.brand_db_path)
        if external is None and getattr(settings, "brand_lookup_enabled", False):
            from .external_lookup import ExternalBrandLookup
            external = ExternalBrandLookup(settings)
        self.external = external
        if logo_matcher is None:
            from .logo import LogoMatcher
            candidate = LogoMatcher(Path(settings.data_dir) / "brand" / "logos")
            logo_matcher = candidate if candidate.available else None
        self.logo_matcher = logo_matcher
        self.index: BrandIndex | None = None
        self.reload()

    def reload(self) -> None:
        brands = self.repository.all_brands() if self.repository is not None else []
        self.index = BrandIndex(brands) if brands else None

    @property
    def available(self) -> bool:
        return self.index is not None and len(self.index) > 0

    # ------------------------------------------------------------------ main entry
    def verify(self, url: str, *, title: str | None = None, text: str | None = None,
               screenshot_path: str | None = None, cam_regions: list[dict] | None = None) -> BrandVerification:
        host = to_ascii_host(hostname_from_url(url))
        reg = registered_domain(host)
        if not self.available:
            result = BrandVerification(status="UNAVAILABLE", hostname=host, registered_domain=reg,
                                       notes=["Brand knowledge base is not built (run scripts/build_brand_kb.py)."])
            return self._with_external(result, url)
        if not host:
            return BrandVerification(status="UNAVAILABLE", hostname="", registered_domain="",
                                     notes=["URL has no hostname."])
        index = self.index
        official = index.official_matches(host)
        official_ids = {entry.brand.brand_id for entry, _, _ in official}
        signals: list[BrandSignal] = []
        for entry, domain, kind in official:
            signals.append(BrandSignal(
                signal_id=f"brand:{kind}:{entry.brand.brand_id}", type=kind, brand_id=entry.brand.brand_id,
                brand_name=entry.brand.name, observed=host, matched=domain, score=1.0,
                detail={"source": self._domain_source(entry.brand, domain)}))
        signals += index.host_signals(host, exclude=official_ids)
        signals += index.content_signals(title, text, exclude=set())
        signals += self._logo_signals(screenshot_path, cam_regions)
        notes: list[str] = []
        if host.replace(".", "").isdigit() or ":" in host:
            notes.append("Host is an IP address; no registrable domain to compare with official domains.")

        if official:
            entry, domain, _ = max(official, key=lambda t: len(t[1]))
            brand = entry.brand
            other = [s for s in signals if s.brand_id != brand.brand_id and s.score >= AFFIRMATIVE_MIN
                     and s.type in AFFIRMATIVE_TYPES]
            if other:
                notes.append("The official site of one brand also mentions other brands: "
                             + ", ".join(sorted({s.brand_name for s in other})) + " (informational only).")
            if host in USER_CONTENT_HOSTS or reg in USER_CONTENT_HOSTS:
                notes.append(f"{host} serves user-generated content: the host belongs to {brand.name}, "
                             "but that does not vouch for this particular page.")
            result = BrandVerification(
                status="OFFICIAL_DOMAIN", hostname=host, registered_domain=reg,
                matched_brand=brand.brand_id, matched_brand_name=brand.name, domain_in_official_list=True,
                typosquatting_score=0.0, signals=self._sorted(signals),
                official_domains=[d.domain for d in brand.official_domains],
                sources=self._sources(brand), notes=notes)
            return self._with_external(result, url)

        best_id, best_score, affirmative = self._best_brand(signals)
        typo = max((s.score for s in signals if s.type in LOOKALIKE_TYPES), default=0.0)
        if best_id is None:
            result = BrandVerification(status="NO_BRAND_DETECTED", hostname=host, registered_domain=reg,
                                       typosquatting_score=round(typo, 4), signals=self._sorted(signals), notes=notes)
            return self._with_external(result, url)
        brand = index.by_id[best_id].brand
        has_official = bool(index.by_id[best_id].official)
        if affirmative and has_official:
            status = "SUSPECTED_IMPERSONATION"
            notes.append("Affirmative brand signal on a domain outside the brand's verified official list. "
                         "Brands also operate domains missing from Wikidata, so verify before concluding.")
        else:
            status = "BRAND_MENTIONED_UNVERIFIED"
            if affirmative and not has_official:
                notes.append("Brand has no verified official domain in the KB; cannot compare domains.")
            else:
                notes.append("Only weak or ambiguous brand signals (e.g. informational mention, short-name "
                             "edit distance, country-code TLD variant).")
        result = BrandVerification(
            status=status, hostname=host, registered_domain=reg, matched_brand=brand.brand_id,
            matched_brand_name=brand.name, domain_in_official_list=False,
            typosquatting_score=round(typo, 4), signals=self._sorted(signals),
            official_domains=[d.domain for d in brand.official_domains],
            sources=self._sources(brand), notes=notes + [f"best brand aggregate score={best_score:.2f}"])
        return self._with_external(result, url)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _sorted(signals: list[BrandSignal]) -> list[BrandSignal]:
        return sorted(signals, key=lambda s: s.score, reverse=True)[:20]

    @staticmethod
    def _best_brand(signals: list[BrandSignal]) -> tuple[str | None, float, bool]:
        per: dict[str, list[BrandSignal]] = {}
        for s in signals:
            if s.type in AFFIRMATIVE_TYPES or s.type == "external_lookup":
                per.setdefault(s.brand_id, []).append(s)
        if not per:
            return None, 0.0, False
        best = (None, -1.0, False)
        for bid, items in per.items():
            top = max(s.score for s in items)
            kinds = {s.type for s in items}
            agg = min(1.0, top + CORROBORATION_BONUS * (len(kinds) - 1))
            affirmative = any(s.score >= AFFIRMATIVE_MIN and s.type in AFFIRMATIVE_TYPES for s in items) or \
                (agg >= AFFIRMATIVE_MIN and len(kinds & AFFIRMATIVE_TYPES) >= 2)
            if (affirmative, agg) > (best[2], best[1]):
                best = (bid, agg, affirmative)
        return best

    @staticmethod
    def _domain_source(brand: Brand, domain: str) -> str:
        for od in brand.official_domains:
            if od.domain == domain:
                return od.source_url or od.source
        return ""

    @staticmethod
    def _sources(brand: Brand) -> list[str]:
        out = []
        if brand.wikidata_qid:
            out.append(f"https://www.wikidata.org/wiki/{brand.wikidata_qid}")
        out += [s for s in brand.verification_sources if s]
        out += [od.source_url for od in brand.official_domains if od.source_url]
        return list(dict.fromkeys(out))[:10]

    def _logo_signals(self, screenshot_path, cam_regions) -> list[BrandSignal]:
        if not self.logo_matcher or not screenshot_path or not cam_regions:
            return []
        out = []
        try:
            matches = self.logo_matcher.match_regions(screenshot_path, cam_regions)
        except Exception as exc:
            log.warning("Logo matching failed (%s)", type(exc).__name__)
            return []
        for m in matches:
            entry = self.index.by_id.get(m.brand_id) if self.index else None
            if entry is None:
                continue
            out.append(BrandSignal(
                signal_id=f"brand:logo_match:{m.brand_id}:{m.region_id}", type="logo_match",
                brand_id=m.brand_id, brand_name=entry.brand.name, observed=f"screenshot region {m.region_id}",
                matched=m.logo_file, score=max(AFFIRMATIVE_MIN, m.score),
                detail={"region_id": m.region_id, "inliers": m.inliers, "good_matches": m.good_matches,
                        "inlier_ratio": m.inlier_ratio, "method": "ORB+RANSAC"}))
        return out

    def _with_external(self, result: BrandVerification, url: str) -> BrandVerification:
        if self.external is None:
            return result
        try:
            ext = self.external.lookup(url)
        except Exception as exc:  # the adapter already swallows errors; be defensive anyway
            log.warning("External brand lookup unavailable (%s)", type(exc).__name__)
            ext = {"status": "UNAVAILABLE"}
        result.external_lookup = ext
        status = (ext or {}).get("status")
        name = (ext or {}).get("brand_name")
        if status in ("SUSPECTED_IMPERSONATION", "BRAND_IDENTIFIED", "OFFICIAL_DOMAIN") and name:
            bid = self._brand_id_for_name(name) or "external"
            score = {"SUSPECTED_IMPERSONATION": 0.7, "BRAND_IDENTIFIED": 0.4, "OFFICIAL_DOMAIN": 0.4}[status]
            result.signals.append(BrandSignal(
                signal_id=f"brand:external_lookup:{bid}", type="external_lookup", brand_id=bid,
                brand_name=str(name)[:200], observed=result.hostname, matched=status, score=score,
                detail={"service_status": status, "service_confidence": ext.get("confidence"),
                        "domain_in_official_list": ext.get("domain_in_official_list")}))
            if (result.status in ("NO_BRAND_DETECTED", "BRAND_MENTIONED_UNVERIFIED")
                    and status == "SUSPECTED_IMPERSONATION" and ext.get("official_domains")):
                result.status = "SUSPECTED_IMPERSONATION"
                result.matched_brand = result.matched_brand or bid
                result.matched_brand_name = result.matched_brand_name or str(name)[:200]
                result.notes.append("Status raised by the external Brand Lookup service's opinion "
                                    "(not by the local brand KB).")
            result.sources = list(dict.fromkeys(result.sources + list(ext.get("sources") or [])))[:12]
        return result

    def _brand_id_for_name(self, name: str) -> str | None:
        from .matcher import compact

        if not self.index:
            return None
        key = compact(name)
        for entry in self.index.entries:
            if key and (key in entry.tokens or key == compact(entry.brand.name)):
                return entry.brand.brand_id
        return None
