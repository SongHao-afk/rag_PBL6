"""Wikidata collector for KB2 (brands).

For each seed: resolve the Wikidata item (pinned QID, sanity-checked; otherwise
``wbsearchentities`` + candidate scoring), then read label, aliases (en+vi), description,
P856 official website(s), P154 logo, P1448 official name, P17 country, P452 industry and
P749 parent organisation with ``wbgetentities``. Every resolution decision, with its candidate
list, is appended to ``{data_dir}/brand/resolution_log.jsonl`` for human review.

Wikimedia etiquette: honest User-Agent from settings (contact only via ``KB_HTTP_CONTACT``),
``maxlag=5``, >= ``http_min_interval_s`` between requests, batched ids, raw responses cached under
``{data_dir}/raw/wikidata/`` so the KB can be rebuilt offline (``--offline``).
The action API under ``/w/api.php`` is the documented programmatic interface (API:Etiquette,
Wikimedia User-Agent policy); robots.txt there targets crawlers of rendered pages, so the fetcher
is created with ``respect_robots=False`` for this one endpoint only. Logos are downloaded (opt-in)
from ``upload.wikimedia.org``, which robots.txt allows.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urlsplit

import yaml

from ..http import FetchBlocked, PoliteFetcher
from ..schema import utc_now
from .matcher import compact, is_suffix_only, registered_domain, to_ascii_host
from .schema import Brand, OfficialDomain

log = logging.getLogger(__name__)
API = "https://www.wikidata.org/w/api.php"
SOURCE = "wikidata"
LANGS = ("en", "vi")
ANON_MIN_INTERVAL_S = 6.5

KIND_KEYWORDS = {
    "tech": ["company", "corporation", "technology", "software", "internet", "web", "multinational", "conglomerate", "service", "portal"],
    "software": ["software", "company", "service", "platform", "application", "corporation"],
    "bank": ["bank", "banking", "financial", "ngân hàng", "holding"],
    "payment": ["payment", "financial", "company", "fintech", "wallet", "card", "ví", "thanh toán", "service", "app"],
    "crypto": ["cryptocurrency", "exchange", "wallet", "blockchain", "bitcoin", "company", "software"],
    "ecommerce": ["e-commerce", "ecommerce", "online", "retail", "marketplace", "company", "shopping", "thương mại", "retailer"],
    "social": ["social", "messaging", "network", "service", "app", "instant", "website", "platform", "company", "chat"],
    "logistics": ["courier", "logistics", "delivery", "postal", "post", "package", "shipping", "company", "bưu", "operator", "service"],
    "telecom": ["telecommunication", "telecom", "mobile", "operator", "carrier", "network", "company", "viễn thông", "conglomerate", "corporation"],
    "streaming": ["streaming", "video", "music", "service", "company", "website", "media", "platform"],
    "games": ["video game", "game", "digital distribution", "platform", "service", "company", "storefront"],
    "travel": ["travel", "booking", "hotel", "lodging", "accommodation", "website", "company", "rental", "agency", "marketplace"],
    "airline": ["airline", "carrier", "hãng hàng không"],
    "utility": ["electric", "electricity", "power", "utility", "group", "corporation", "company", "điện"],
    "government": ["government", "portal", "agency", "ministry", "public", "service", "application", "website", "cơ quan", "app", "identity", "social insurance", "tax"],
}
# Well-known hosting/social platforms: a P856 on these belongs to the platform, not to the brand.
PLATFORM_DOMAINS = {
    "facebook.com", "fb.com", "twitter.com", "x.com", "instagram.com", "youtube.com", "youtu.be",
    "linkedin.com", "tiktok.com", "google.com", "blogspot.com", "wordpress.com", "medium.com",
    "github.com", "zalo.me", "t.me", "telegram.me", "apple.com", "play.google.com", "wikipedia.org",
    "wix.com", "wixsite.com", "weebly.com", "tumblr.com", "pinterest.com", "vk.com", "linktr.ee",
}


@dataclass
class Seed:
    id: str
    name: str
    qid: str = ""
    search: str = ""
    kind: str = "tech"
    lang: str = "en"
    aliases: list[str] = field(default_factory=list)
    related: list[dict] = field(default_factory=list)
    extra_domains: list[dict] = field(default_factory=list)


def load_seeds(path: str | Path) -> list[Seed]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    seeds = []
    for item in data.get("brands", []):
        seeds.append(Seed(**{k: v for k, v in item.items() if k in Seed.__dataclass_fields__}))
    ids = [s.id for s in seeds]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate brand ids in seeds: {sorted(dupes)}")
    return seeds


class OfflineMiss(RuntimeError):
    """--offline and the response is not cached."""


class WikidataClient:
    def __init__(self, settings, *, offline: bool = False, fetcher: PoliteFetcher | None = None):
        self.offline = offline
        # Wikimedia API rate limits: clients identified only by IP (no contact in the User-Agent)
        # get ~10 requests/minute; a compliant User-Agent with contact info gets ~200/minute.
        interval = max(1.0, float(settings.http_min_interval_s))
        if not getattr(settings, "http_contact", ""):
            interval = max(interval, ANON_MIN_INTERVAL_S)
            if not offline:
                log.info("KB_HTTP_CONTACT not set: pacing Wikidata requests at %.1fs (anonymous rate tier). "
                         "Set KB_HTTP_CONTACT to a project URL or contact address to be identifiable.", interval)
        self.fetcher = fetcher or PoliteFetcher(
            Path(settings.data_dir) / "raw", settings.user_agent,
            min_interval_s=interval, timeout_s=settings.http_timeout_s,
            max_bytes=20 * 1024 * 1024, respect_robots=False)
        self._entities: dict[str, dict] = {}

    def _fetch(self, url: str, use_cache: bool):
        """Fetch with the same identity; on HTTP 429 wait (>= 5 s, exponential) and retry, as Wikimedia asks."""
        for attempt in range(5):
            try:
                return self.fetcher.fetch(SOURCE, url, suffix=".json", use_cache=use_cache, accept="application/json")
            except FetchBlocked as exc:
                if "HTTP 429" not in str(exc) or attempt == 4:
                    raise
                wait = min(120, 10 * 2 ** attempt)
                log.info("Wikidata rate limit (429); waiting %ss before retrying", wait)
                time.sleep(wait)
        raise RuntimeError("unreachable")

    def _api(self, params: dict) -> dict:
        base = dict(params, format="json", formatversion="2")
        url_lag = API + "?" + urlencode(sorted({**base, "maxlag": "5"}.items()))
        url_plain = API + "?" + urlencode(sorted(base.items()))
        if self.offline:
            for url in (url_lag, url_plain):
                hit = self.fetcher.cached(SOURCE, url)
                if hit:
                    data = json.loads(hit.read_text())
                    if not data.get("error"):
                        return data
            raise OfflineMiss(url_lag)
        url, use_cache = url_lag, True
        for attempt in range(6):
            res = self._fetch(url, use_cache)
            data = json.loads(res.read_text())
            error = data.get("error") or {}
            if error.get("code") == "maxlag":
                if error.get("type") == "wikibase-queryservice" and url == url_lag:
                    # On Wikidata, maxlag also reports Query Service update lag in order to slow down
                    # *editing* bots. A read-only lookup adds nothing to that backlog, so retry once
                    # without maxlag; database replication lag still makes us back off.
                    log.info("Wikidata query-service lag %.0fs; read-only request retried without maxlag",
                             float(error.get("lag") or 0))
                    url, use_cache = url_plain, True
                    continue
                wait = min(60, 5 * (attempt + 1))
                log.info("Wikidata maxlag (%s); waiting %ss", error.get("type", "db"), wait)
                time.sleep(wait)
                use_cache = False  # overwrite the cached error response
                continue
            if error:
                raise RuntimeError(f"Wikidata API error {error.get('code')}: {str(error.get('info', ''))[:200]}")
            return data
        raise RuntimeError("Wikidata maxlag persisted")

    def search(self, term: str, lang: str = "en", limit: int = 7) -> list[dict]:
        data = self._api({"action": "wbsearchentities", "search": term, "language": lang,
                          "uselang": lang, "type": "item", "limit": str(limit)})
        return data.get("search", [])

    def entities(self, ids: list[str], props: str = "labels|aliases|descriptions|claims|sitelinks") -> dict[str, dict]:
        want = [i for i in dict.fromkeys(ids) if i and (i, props) not in self._entities]
        for start in range(0, len(want), 50):
            chunk = want[start:start + 50]
            data = self._api({"action": "wbgetentities", "ids": "|".join(sorted(chunk)), "props": props,
                              "languages": "|".join(LANGS), "sitefilter": "enwiki|viwiki"})
            for qid, ent in (data.get("entities") or {}).items():
                self._entities[(qid, props)] = ent
                if ent.get("redirects"):
                    self._entities[(ent["redirects"].get("from", qid), props)] = ent
        return {i: self._entities.get((i, props)) for i in ids if self._entities.get((i, props))}

    def labels(self, ids: list[str]) -> dict[str, str]:
        out = {}
        for qid, ent in self.entities(ids, props="labels").items():
            out[qid] = label_of(ent)
        return out


# --- entity helpers ----------------------------------------------------------------------
def label_of(ent: dict, langs=LANGS) -> str:
    labels = ent.get("labels") or {}
    for lang in langs:
        if lang in labels:
            return labels[lang]["value"]
    return next((v["value"] for v in labels.values()), "")


def description_of(ent: dict) -> str:
    descs = ent.get("descriptions") or {}
    for lang in LANGS:
        if lang in descs:
            return descs[lang]["value"]
    return ""


def aliases_of(ent: dict) -> list[str]:
    out = []
    for lang in LANGS:
        out += [a["value"] for a in (ent.get("aliases") or {}).get(lang, [])]
    return list(dict.fromkeys(out))


def claim_values(ent: dict, prop: str) -> list:
    """Values of non-deprecated statements, preferred-rank first, without end time (P582)."""
    stmts = (ent.get("claims") or {}).get(prop, [])
    good = []
    for st in stmts:
        if st.get("rank") == "deprecated":
            continue
        if "P582" in (st.get("qualifiers") or {}):
            continue  # ended (e.g. former website)
        snak = st.get("mainsnak") or {}
        if snak.get("snaktype") != "value":
            continue
        value = snak.get("datavalue", {}).get("value")
        if isinstance(value, dict) and "id" in value:
            value = value["id"]
        elif isinstance(value, dict) and "text" in value:
            value = value["text"]
        good.append((0 if st.get("rank") == "preferred" else 1, value))
    return [v for _, v in sorted(good, key=lambda t: t[0])]


def commons_filepath(filename: str) -> str:
    return "https://commons.wikimedia.org/wiki/Special:FilePath/" + quote(filename.replace(" ", "_"))


def commons_thumb(filename: str, width: int = 512) -> str:
    name = filename.replace(" ", "_")
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()
    base = f"https://upload.wikimedia.org/wikipedia/commons/thumb/{digest[0]}/{digest[:2]}/{quote(name)}/{width}px-{quote(name)}"
    return base + (".png" if not name.lower().endswith(".png") else "")


def website_domain(url: str) -> str:
    try:
        host = urlsplit(url.strip()).hostname or ""
    except ValueError:
        return ""
    return to_ascii_host(host.lower().rstrip("."))


def _names_match(seed: Seed, ent: dict) -> bool:
    want = {compact(n) for n in [seed.name, seed.search] + list(seed.aliases) if n}
    want = {w for w in want if w}
    have = {compact(label_of(ent, (lang,))) for lang in LANGS} | {compact(a) for a in aliases_of(ent)}
    have.discard("")
    for w in want:
        for h in have:
            if w == h or (len(w) >= 4 and (w in h or h in w)):
                return True
    return False


def _token_overlap(label: str, token: str) -> bool:
    if len(label) < 3 or len(token) < 3:
        return False
    return label == token or (min(len(label), len(token)) >= 4 and (label in token or token in label))


def score_candidate(seed: Seed, ent: dict) -> tuple[float, list[str]]:
    reasons = []
    score = 0.0
    label = label_of(ent)
    if _names_match(seed, ent):
        score += 2.0
        reasons.append("name_match")
    if compact(label) == compact(seed.name):
        score += 1.0
        reasons.append("exact_label")
    desc = description_of(ent).lower()
    keywords = KIND_KEYWORDS.get(seed.kind, [])
    if any(k in desc for k in keywords):
        score += 1.5
        reasons.append("kind_keyword")
    if any(w in desc for w in ("disambiguation", "wikimedia", "family name", "given name", "film", "album", "song",
                               "television series", "novel", "village", "commune", "river", "species")):
        score -= 3.0
        reasons.append("non_org_description")
    sites = claim_values(ent, "P856")
    if sites:
        score += 1.0
        reasons.append("has_P856")
        tokens = {compact(seed.name)} | {compact(a) for a in seed.aliases} | {compact(label)}
        for site in sites:
            label_part = registered_domain(website_domain(str(site))).split(".")[0]
            if any(_token_overlap(label_part, t) for t in tokens):
                score += 1.0
                reasons.append("domain_matches_name")
                break
    if (ent.get("sitelinks") or {}):
        score += 0.5
        reasons.append("has_wikipedia")
    return score, reasons


# --- collector ---------------------------------------------------------------------------
class BrandCollector:
    MIN_SCORE = 4.0

    def __init__(self, settings, *, offline: bool = False, client: WikidataClient | None = None,
                 log_path: str | Path | None = None):
        self.settings = settings
        self.client = client or WikidataClient(settings, offline=offline)
        self.log_path = Path(log_path) if log_path else Path(settings.data_dir) / "brand" / "resolution_log.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, record: dict) -> None:
        record = {"logged_at": utc_now(), **record}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _related_seed(seed: Seed, rel: dict) -> Seed:
        return Seed(id=f"{seed.id}__{compact(rel['name'])}", name=rel["name"], qid=rel.get("qid", ""),
                    search=rel.get("search", ""), kind=rel.get("kind", seed.kind), lang=seed.lang)

    def _pinned_ok(self, seed: Seed) -> dict | None:
        if not seed.qid:
            return None
        ent = self.client.entities([seed.qid]).get(seed.qid)
        return ent if ent and not ent.get("missing") and _names_match(seed, ent) else None

    def _search_hits(self, seed: Seed) -> list[str]:
        term = seed.search or seed.name
        langs = [seed.lang] + [lang for lang in ("en", "vi") if lang != seed.lang]
        hits: list[dict] = []
        for lang in langs:
            hits += self.client.search(term, lang)
            if hits and lang == seed.lang and len(hits) >= 3:
                break
        return list(dict.fromkeys(h["id"] for h in hits))[:10]

    def prefetch(self, seeds: list[Seed], report: dict) -> None:
        """Batch network access: pinned items, then all searches, then all candidates (50 per call)."""
        items = []
        for seed in seeds:
            items.append(seed)
            items += [self._related_seed(seed, rel) for rel in seed.related or []]
        try:
            self.client.entities([i.qid for i in items if i.qid])
        except (FetchBlocked, OfflineMiss) as exc:
            report["errors"].append({"seed": "*prefetch*", "error": str(exc)[:200]})
            return
        ids: list[str] = []
        for item in items:
            try:
                if self._pinned_ok(item) is None:
                    ids += self._search_hits(item)
            except (FetchBlocked, OfflineMiss) as exc:
                report["errors"].append({"seed": item.id, "error": f"search: {str(exc)[:160]}"})
        try:
            self.client.entities(ids)
        except (FetchBlocked, OfflineMiss) as exc:
            report["errors"].append({"seed": "*prefetch*", "error": str(exc)[:200]})

    def resolve(self, seed: Seed | dict) -> tuple[str, dict | None]:
        """Return (qid, entity) or ("", None); every decision is logged."""
        if isinstance(seed, dict):
            seed = Seed(**{"id": seed.get("id", compact(seed["name"])), **{k: v for k, v in seed.items() if k != "id"}})
        if seed.qid:
            ent = self._pinned_ok(seed)
            if ent is not None:
                self._log({"seed": seed.id, "name": seed.name, "method": "pinned", "qid": ent.get("id", seed.qid),
                           "label": label_of(ent), "description": description_of(ent)})
                return ent.get("id", seed.qid), ent
            raw = self.client.entities([seed.qid]).get(seed.qid)
            self._log({"seed": seed.id, "name": seed.name, "method": "pinned_rejected", "qid": seed.qid,
                       "label": label_of(raw) if raw else None,
                       "reason": "missing" if not raw or raw.get("missing") else "label/alias mismatch"})
        term = seed.search or seed.name
        ids = self._search_hits(seed)
        ents = self.client.entities(ids) if ids else {}
        scored = []
        for qid in ids:
            ent = ents.get(qid)
            if not ent:
                continue
            score, reasons = score_candidate(seed, ent)
            scored.append({"qid": qid, "label": label_of(ent), "description": description_of(ent)[:160],
                           "score": round(score, 2), "reasons": reasons})
        scored.sort(key=lambda c: c["score"], reverse=True)
        best = scored[0] if scored else None
        ok = best is not None and best["score"] >= self.MIN_SCORE
        ambiguous = ok and len(scored) > 1 and scored[1]["score"] >= best["score"] - 0.25
        self._log({"seed": seed.id, "name": seed.name, "method": "search", "term": term,
                   "qid": best["qid"] if ok else None, "accepted": ok, "ambiguous": bool(ambiguous),
                   "candidates": scored[:7]})
        if not ok:
            return "", None
        return best["qid"], ents[best["qid"]]

    def resolve_all(self, seed: Seed) -> tuple[str, dict | None, list[tuple[str, dict, str]]]:
        qid, ent = self.resolve(seed)
        related = []
        if ent:
            for rel in seed.related or []:
                rqid, rent = self.resolve(self._related_seed(seed, rel))
                if rent:
                    related.append((rqid, rent, rel["name"]))
        return qid, ent, related

    def collect(self, seeds: list[Seed]) -> tuple[list[Brand], dict]:
        brands: list[Brand] = []
        report = {"seeded": len(seeds), "resolved": 0, "unresolved": [], "skipped_platform_domains": [],
                  "errors": []}
        self.prefetch(seeds, report)
        resolved: dict[str, tuple] = {}
        for seed in seeds:
            try:
                resolved[seed.id] = self.resolve_all(seed)
            except FetchBlocked as exc:
                report["errors"].append({"seed": seed.id, "error": f"blocked: {exc}"[:200]})
            except OfflineMiss as exc:
                report["errors"].append({"seed": seed.id, "error": f"offline cache miss: {str(exc)[:120]}"})
        refs = []
        for qid, ent, _ in resolved.values():
            if ent:
                refs += [r for p in ("P17", "P452", "P749") for r in claim_values(ent, p)]
        try:
            self.client.labels([r for r in refs if isinstance(r, str) and r.startswith("Q")])
        except (FetchBlocked, OfflineMiss) as exc:
            report["errors"].append({"seed": "*labels*", "error": str(exc)[:200]})
        for seed in seeds:
            qid, ent, related = resolved.get(seed.id, ("", None, []))
            brand = None
            if ent:
                try:
                    brand = self.build(seed, qid, ent, related, report)
                except (FetchBlocked, OfflineMiss) as exc:
                    report["errors"].append({"seed": seed.id, "error": f"build: {str(exc)[:160]}"})
            if brand is None:
                report["unresolved"].append(seed.id)
                continue
            report["resolved"] += 1
            brands.append(brand)
        report["shared_domains"] = shared_domains(brands)
        return brands, report

    def collect_one(self, seed: Seed, report: dict | None = None) -> Brand | None:
        report = report if report is not None else {"skipped_platform_domains": []}
        qid, ent, related = self.resolve_all(seed)
        return self.build(seed, qid, ent, related, report) if ent else None

    def build(self, seed: Seed, qid: str, ent: dict, related: list[tuple[str, dict, str]], report: dict) -> Brand:
        retrieved = utc_now()
        item_url = f"https://www.wikidata.org/wiki/{qid}"
        label = label_of(ent) or seed.name
        aliases = list(dict.fromkeys([seed.name] + list(seed.aliases) + aliases_of(ent)
                                     + [str(v) for v in claim_values(ent, "P1448")]))
        tokens = {compact(seed.name), compact(label)} | {compact(a) for a in seed.aliases}
        domains: list[OfficialDomain] = []
        self._add_sites(domains, ent, qid, label, tokens, seed, report)
        related_qids = []
        for rqid, rent, rname in related:
            related_qids.append(rqid)
            rlabel = label_of(rent) or rname
            aliases.append(rlabel)
            self._add_sites(domains, rent, rqid, rlabel, tokens | {compact(rlabel)}, seed, report)
        for extra in seed.extra_domains or []:
            if not extra.get("source_url"):
                log.warning("Ignoring extra domain without source_url for %s", seed.id)
                continue
            domains.append(OfficialDomain(domain=extra["domain"].lower(), source="manual",
                                          source_url=extra["source_url"]))
        refs = claim_values(ent, "P17") + claim_values(ent, "P452") + claim_values(ent, "P749")
        names = self.client.labels([r for r in refs if isinstance(r, str) and r.startswith("Q")])
        country = ", ".join(names.get(q, "") for q in claim_values(ent, "P17")[:2] if names.get(q))
        industry = ", ".join(names.get(q, "") for q in claim_values(ent, "P452")[:3] if names.get(q))
        parent = next((names.get(q, "") for q in claim_values(ent, "P749") if names.get(q)), "")
        logos = [commons_filepath(str(f)) for f in claim_values(ent, "P154")[:2]]
        sources = [item_url] + [f"https://www.wikidata.org/wiki/{q}" for q in related_qids]
        return Brand(
            brand_id=seed.id, name=seed.name, organization=parent or label,
            aliases=[a for a in dict.fromkeys(aliases) if a and a != seed.name][:40],
            official_domains=_dedupe(domains), logo_urls=logos, description=description_of(ent)[:300],
            wikidata_qid=qid, industry=industry, country=country, verification_sources=sources,
            updated_at=retrieved)

    def _add_sites(self, domains, ent, qid, label, tokens, seed, report) -> None:
        item_url = f"https://www.wikidata.org/wiki/{qid}"
        for site in claim_values(ent, "P856"):
            domain = website_domain(str(site))
            if not domain or is_suffix_only(domain):
                continue
            reg = registered_domain(domain)
            reg_label = reg.split(".")[0]
            own_platform = any(_token_overlap(reg_label, t) for t in tokens)
            if (reg in PLATFORM_DOMAINS or domain in PLATFORM_DOMAINS) and not own_platform:
                report.setdefault("skipped_platform_domains", []).append({"seed": seed.id, "qid": qid, "url": str(site)})
                continue
            # registrable domain owned by the brand; keep the exact host too when it is a subdomain
            for d in dict.fromkeys([reg, domain]):
                domains.append(OfficialDomain(domain=d, source=f"wikidata:{qid} P856 ({label})"[:120],
                                              source_url=item_url))
        return None


def _dedupe(domains: list[OfficialDomain]) -> list[OfficialDomain]:
    seen: dict[str, OfficialDomain] = {}
    for od in domains:
        d = od.domain.lower().strip(".")
        if d.startswith("www.") and d[4:] in seen:
            continue
        if d not in seen:
            seen[d] = OfficialDomain(domain=d, source=od.source, source_url=od.source_url)
    return [od for d, od in seen.items() if not (d.startswith("www.") and d[4:] in seen)]


def shared_domains(brands: list[Brand]) -> dict[str, list[str]]:
    owners: dict[str, list[str]] = {}
    for b in brands:
        for od in b.official_domains:
            owners.setdefault(od.domain, []).append(b.brand_id)
    return {d: ids for d, ids in owners.items() if len(set(ids)) > 1}


def download_logos(settings, brands: list[Brand], *, fetcher: PoliteFetcher | None = None,
                   max_per_brand: int = 1) -> dict:
    """Opt-in: cache P154 logos (PNG thumbnails) under {data_dir}/brand/logos/ for local verification only."""
    logo_dir = Path(settings.data_dir) / "brand" / "logos"
    logo_dir.mkdir(parents=True, exist_ok=True)
    fetcher = fetcher or PoliteFetcher(Path(settings.data_dir) / "raw", settings.user_agent,
                                       min_interval_s=max(1.0, float(settings.http_min_interval_s)),
                                       timeout_s=settings.http_timeout_s, max_bytes=5 * 1024 * 1024)
    done, failed = 0, []
    for brand in brands:
        for n, url in enumerate(brand.logo_urls[:max_per_brand]):
            filename = unquote(re.sub(r"^.*/Special:FilePath/", "", url))
            thumb = commons_thumb(filename)
            try:
                res = fetcher.fetch("wikimedia_logos", thumb, suffix=".png", accept="image/png,image/*")
            except Exception as exc:
                failed.append({"brand": brand.brand_id, "file": filename, "error": type(exc).__name__})
                continue
            if not res.content_type.startswith("image/"):
                failed.append({"brand": brand.brand_id, "file": filename, "error": res.content_type})
                continue
            (logo_dir / f"{brand.brand_id}__{n}.png").write_bytes(res.read_bytes())
            done += 1
    (logo_dir / "README.txt").write_text(
        "Brand logos from Wikimedia Commons (Wikidata P154). Trademarks of their owners; cached only for\n"
        "local visual verification of Grad-CAM regions. Do not redistribute.\n", encoding="utf-8")
    return {"downloaded": done, "failed": failed}
