"""Brand matching: exact/official domains, typosquatting, homoglyphs, TLD swaps, combosquatting,
brand-in-subdomain and content claims.

All inputs (hostname, page title, visible text) are untrusted webpage data. They are only
normalized and compared against the brand KB; nothing here fetches anything.

Signal strengths are heuristic scores in [0, 1]. A signal with ``score >= AFFIRMATIVE_MIN``
counts as an *affirmative* brand signal for the verifier's status policy; weaker signals only
produce ``BRAND_MENTIONED_UNVERIFIED``. Background: typosquatting/combosquatting taxonomy from
Kintis et al., "Hiding in Plain Sight: A Longitudinal Study of Combosquatting Abuse" (CCS 2017)
and Szurdi et al., "The Long 'Taile' of Typosquatting Domain Names" (USENIX Security 2014);
confusable skeletons follow the idea of Unicode TS #39 (subset, not the full table).
"""
from __future__ import annotations

import ipaddress
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import urlsplit

import tldextract

from .schema import Brand, BrandSignal

AFFIRMATIVE_MIN = 0.6
# Bundled Public Suffix List only (no network), private suffixes included so that
# x.blogspot.com / x.github.io are distinct registrable names.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)

# --- confusables -------------------------------------------------------------------------
_CONFUSABLE_CHARS = {
    # Cyrillic
    "а": "a", "в": "b", "е": "e", "ё": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p",
    "с": "c", "т": "t", "у": "y", "х": "x", "і": "i", "ї": "i", "ј": "j", "ԁ": "d", "ѕ": "s",
    "ԛ": "q", "ԝ": "w", "һ": "h", "ӏ": "l", "ɡ": "g", "ь": "b", "п": "n", "г": "r", "ѵ": "v",
    # Greek
    "α": "a", "β": "b", "γ": "y", "δ": "d", "ε": "e", "η": "n", "ι": "i", "κ": "k", "μ": "u",
    "ν": "v", "ο": "o", "ρ": "p", "σ": "o", "τ": "t", "υ": "u", "χ": "x", "ω": "w", "ϲ": "c",
    # Latin variants and IPA
    "ı": "i", "ɩ": "i", "ł": "l", "ƚ": "l", "ø": "o", "ɵ": "o", "đ": "d", "ð": "d", "ħ": "h",
    "ŧ": "t", "ß": "ss", "æ": "ae", "œ": "oe", "ɑ": "a", "ʋ": "v", "ɢ": "g", "ʀ": "r",
    # digit / symbol swaps commonly used in typosquats
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "9": "g", "@": "a",
    "$": "s", "|": "l", "!": "i",
    # letters that collapse into the same skeleton
    "i": "l",
}
_CONFUSABLE_SEQS = (("rn", "m"), ("vv", "w"), ("cl", "d"), ("nn", "m"))

# Generic words never used alone as brand tokens (avoid "pay", "bank", "mail" false hits).
STOP_TOKENS = {
    "bank", "mail", "login", "online", "group", "global", "about", "home", "shop", "store",
    "cloud", "support", "service", "services", "secure", "account", "official", "company",
    "corporation", "limited", "holdings", "international", "network", "digital", "mobile",
    "money", "wallet", "music", "video", "games", "news", "live", "office", "team", "web",
    "app", "apps", "the", "inc", "corp", "ltd", "jsc", "co", "pay", "post", "express",
    "airlines", "bank of", "commercial", "joint", "stock", "vietnam", "viet nam",
}
# Brand names that are also ordinary words: content mentions are weak evidence for them.
COMMON_WORD_BRANDS = {
    "apple", "amazon", "chase", "visa", "steam", "orange", "target", "zoom", "discord", "line",
    "signal", "ledger", "kraken", "edge", "outlook", "office", "teams", "prime", "grab", "uber",
    "meta", "x", "booking", "stripe", "square", "shell", "kraken", "tiki", "grab", "venmo",
}
# Words that commonly accompany a brand token in combosquatting names.
AFFIX_WORDS = {
    "secure", "security", "login", "log", "signin", "sign", "verify", "verification",
    "account", "accounts", "my", "support", "update", "service", "services", "online", "help",
    "helpdesk", "auth", "authentication", "web", "app", "official", "wallet", "pay", "payment",
    "payments", "bank", "banking", "mail", "id", "cloud", "customer", "client", "center",
    "centre", "portal", "access", "confirm", "alert", "notice", "info", "team", "recovery",
    "recover", "unlock", "billing", "invoice", "refund", "reward", "rewards", "gift", "promo",
    "bonus", "free", "prize", "ebank", "ibank", "net", "card", "user", "vn", "us", "uk",
    "home", "live", "now", "go", "get", "check", "safe", "protect", "member", "members",
    "profile", "page", "site", "store", "shop", "hub", "desk", "care", "connect", "sso",
    "2fa", "otp", "code", "token", "claim", "airdrop", "dapp", "sync", "restore", "validate",
    "validation", "appeal", "review", "case", "ticket", "delivery", "track", "tracking",
    "parcel", "shipment", "express", "plus", "prime", "business", "inc", "corp", "group",
    "global", "online", "system", "systems", "server", "secured", "ssl", "https", "www",
    "dangnhap", "xacthuc", "xacminh", "taikhoan", "hotro", "khuyenmai", "nhanqua", "uudai",
}
# ccTLDs that are disproportionately used in abuse; other ccTLD swaps are only weak signals
# because large brands legitimately run country-code domains absent from Wikidata.
ABUSED_CCTLDS = {"co", "io", "me", "cc", "tk", "ml", "ga", "cf", "gq", "ly", "ws", "to", "su", "pw", "cm"}
INFORMATIONAL_TITLE = re.compile(
    r"\b(how to|report|reporting|scam|scams|phishing|fraud|warning|alert|news|review|vs\.?|"
    r"guide|tutorial|beware|fake|cảnh báo|lừa đảo|giả mạo|hướng dẫn|tin tức|nhận biết)\b",
    re.IGNORECASE,
)


# --- normalization -----------------------------------------------------------------------
def registered_domain(host: str) -> str:
    """Registrable domain (eTLD+1) using the bundled PSL incl. private suffixes; IPs returned as-is."""
    host = (host or "").strip().lower().rstrip(".")
    if not host:
        return ""
    try:
        ipaddress.ip_address(host.strip("[]"))
        return host.strip("[]")
    except ValueError:
        pass
    ext = _EXTRACT(host)
    return ext.top_domain_under_public_suffix or host


def split_host(host: str) -> tuple[str, str, str]:
    """(subdomain, registrable label, public suffix)."""
    ext = _EXTRACT((host or "").lower().rstrip("."))
    return ext.subdomain, ext.domain, ext.suffix


def is_suffix_only(domain: str) -> bool:
    """True for a bare public suffix such as ``gov.vn`` or ``blogspot.com`` (never a brand domain)."""
    ext = _EXTRACT((domain or "").lower().strip(".").lstrip("*."))
    return not ext.domain or not ext.suffix


def hostname_from_url(url: str) -> str:
    value = (url or "").strip()
    if "://" not in value:
        value = "https://" + value
    try:
        host = (urlsplit(value).hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return ""
    return host


def to_ascii_host(host: str) -> str:
    try:
        return host.encode("idna").decode("ascii").lower()
    except (UnicodeError, ValueError):
        return host.lower()


def to_unicode_label(label: str) -> str:
    if label.startswith("xn--"):
        try:
            return label.encode("ascii").decode("idna")
        except (UnicodeError, ValueError):
            return label
    return label


def to_unicode_host(host: str) -> str:
    return ".".join(to_unicode_label(p) for p in (host or "").split("."))


def fold(text: str) -> str:
    """NFKC + casefold + strip diacritics (Vietnamese "Ngân hàng" -> "ngan hang")."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = text.replace("đ", "d")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def compact(text: str) -> str:
    """Alias form comparable to a hostname label: folded, alphanumerics only."""
    return re.sub(r"[^0-9a-z]", "", fold(text).replace("&", "and"))


@lru_cache(maxsize=65536)
def skeleton(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").casefold()
    s = "".join(_CONFUSABLE_CHARS.get(c, c) for c in s)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    s = re.sub(r"[^0-9a-z]", "", s)
    s = "".join(_CONFUSABLE_CHARS.get(c, c) for c in s)  # digits left after NFKD
    for seq, rep in _CONFUSABLE_SEQS:
        s = s.replace(seq, rep)
    return s


def has_non_ascii(text: str) -> bool:
    return any(ord(c) > 127 for c in text)


def damerau_levenshtein(a: str, b: str, max_distance: int | None = None) -> int:
    """Optimal-string-alignment distance (adjacent transpositions count as one edit)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if max_distance is not None and abs(la - lb) > max_distance:
        return max_distance + 1
    prev2: list[int] | None = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[lb]


def fuzzy_threshold(length: int) -> int:
    if length < 4:
        return 0
    return 1 if length <= 7 else 2


def sanitize_observed(text: str, limit: int = 120) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()[:limit]


# --- index -------------------------------------------------------------------------------
@dataclass
class BrandEntry:
    brand: Brand
    official: set[str] = field(default_factory=set)          # registered domains / hosts
    labels: set[str] = field(default_factory=set)            # distinctive official labels (lookalike targets)
    tokens: set[str] = field(default_factory=set)            # compact name/alias tokens for hostname matching
    phrases: list[str] = field(default_factory=list)         # folded aliases for content matching
    short_tokens: set[str] = field(default_factory=set)      # 3-char acronyms (DHL, UPS, ACB): exact use only
    acronyms: set[str] = field(default_factory=set)          # original-case acronyms for content matching


def _distinctive(label: str, tokens: set[str]) -> bool:
    if len(label) < 4 or label in STOP_TOKENS or label.isdigit():
        return False
    return any(label == t or (len(t) >= 4 and (t in label or label in t)) for t in tokens)


def build_entry(brand: Brand) -> BrandEntry:
    entry = BrandEntry(brand=brand)
    names = [brand.name] + list(brand.aliases)
    for i, name in enumerate(names):
        token = compact(name)
        min_len = 4 if i == 0 else 5
        if len(token) >= min_len and token not in STOP_TOKENS and not token.isdigit():
            entry.tokens.add(token)
        stripped = name.strip()
        if len(token) == 3 and token not in STOP_TOKENS and re.fullmatch(r"[A-Z0-9&]{3}", stripped):
            entry.short_tokens.add(token)
            entry.acronyms.add(stripped)
        phrase = re.sub(r"\s+", " ", fold(name)).strip()
        if len(phrase.replace(" ", "")) >= 4 and phrase not in STOP_TOKENS and not phrase.isdigit():
            entry.phrases.append(phrase)
    for od in brand.official_domains:
        domain = od.domain.lower().strip(".")
        if not domain or is_suffix_only(domain):
            continue
        entry.official.add(domain)
        reg = registered_domain(domain)
        entry.official.add(reg)
        label = split_host(reg)[1]
        if _distinctive(label, entry.tokens) or (not entry.tokens and len(label) >= 4):
            entry.labels.add(label)
        elif len(label) == 3 and label in entry.short_tokens:
            entry.short_tokens.add(label)
    # an official label equal to the compact brand name is also a strong token
    for label in list(entry.labels):
        if len(label) >= 4:
            entry.tokens.add(label)
    entry.phrases = sorted(set(entry.phrases), key=len, reverse=True)
    return entry


class BrandIndex:
    def __init__(self, brands: list[Brand]):
        self.entries = [build_entry(b) for b in brands]
        self.by_id = {e.brand.brand_id: e for e in self.entries}

    def __len__(self) -> int:
        return len(self.entries)

    # ------------------------------------------------------------------ official
    def official_matches(self, host: str) -> list[tuple[BrandEntry, str, str]]:
        """[(entry, matched_domain, 'exact_domain'|'official_subdomain')] for hosts in an official list."""
        host = to_ascii_host(host)
        reg = registered_domain(host)
        candidates = []
        parts = host.split(".")
        for i in range(len(parts) - 1):
            cand = ".".join(parts[i:])
            if is_suffix_only(cand):
                break
            candidates.append(cand)
            if cand == reg:
                break
        out = []
        for entry in self.entries:
            for cand in candidates:
                if cand in entry.official:
                    kind = "exact_domain" if host == cand else "official_subdomain"
                    out.append((entry, cand, kind))
                    break
        return out

    # ------------------------------------------------------------------ hostname signals
    def host_signals(self, host: str, *, exclude: set[str] = frozenset()) -> list[BrandSignal]:
        ascii_host = to_ascii_host(host)
        reg = registered_domain(ascii_host)
        sub, label_ascii, suffix = split_host(ascii_host)
        label = to_unicode_label(label_ascii)
        signals: list[BrandSignal] = []
        if not label or not suffix:
            return signals                     # IP address or unparseable host
        sub_labels = [to_unicode_label(p) for p in sub.split(".") if p] if sub else []
        for entry in self.entries:
            bid = entry.brand.brand_id
            if bid in exclude:
                continue
            signals += self._lookalike(entry, label, reg, suffix)
            signals += self._combosquat(entry, label, reg)
            signals += self._subdomain(entry, sub, sub_labels, reg)
        return signals

    def _sig(self, entry: BrandEntry, kind: str, observed: str, matched: str, score: float, **detail) -> BrandSignal:
        return BrandSignal(
            signal_id=f"brand:{kind}:{entry.brand.brand_id}", type=kind, brand_id=entry.brand.brand_id,
            brand_name=entry.brand.name, observed=sanitize_observed(observed), matched=matched,
            score=round(float(score), 4), detail=detail)

    def _lookalike(self, entry: BrandEntry, label: str, reg: str, suffix: str) -> list[BrandSignal]:
        out = []
        best: BrandSignal | None = None
        targets = entry.labels | {t for t in entry.tokens if len(t) >= 5}
        label_ascii = to_ascii_host(label)
        for target in targets:
            if label == target:
                if reg in entry.official:
                    continue
                last = suffix.rsplit(".", 1)[-1]
                is_cc = len(last) == 2
                strong = (not is_cc) or last in ABUSED_CCTLDS
                # an alias that is not an official domain label, or a dictionary word, is ambiguous
                if target not in entry.labels or target in COMMON_WORD_BRANDS:
                    strong = False
                official_examples = sorted(d for d in entry.official if split_host(d)[1] == target)[:3]
                sig = self._sig(entry, "tld_swap", reg, ", ".join(official_examples) or target,
                                0.75 if strong else 0.45, suffix=suffix,
                                country_code_suffix=is_cc, ambiguous=not strong)
            elif skeleton(label) == skeleton(target) and fuzzy_threshold(len(target)) > 0:
                if has_non_ascii(label):
                    sig = self._sig(entry, "homoglyph", f"{label_ascii} ({label})", target, 0.95,
                                    technique="unicode_confusable", punycode=label_ascii.startswith("xn--") or "xn--" in label_ascii)
                else:
                    sig = self._sig(entry, "typosquat", label, target, 0.9,
                                    technique="character_substitution",
                                    edit_distance=damerau_levenshtein(label, target))
            else:
                thr = fuzzy_threshold(len(target))
                if thr == 0 or has_non_ascii(label):
                    continue
                d = damerau_levenshtein(label, target, thr)
                if not 0 < d <= thr:
                    d2 = damerau_levenshtein(skeleton(label), skeleton(target), thr)
                    if not 0 < d2 <= thr:
                        continue
                    d = d2
                score = max(0.0, 1.0 - d / max(len(target), 1))
                if len(target) <= 5:
                    # Short names have many innocent one-edit neighbours (chase/phase): weak alone.
                    score = min(score, 0.55)
                sig = self._sig(entry, "typosquat", label, target, min(0.88, score),
                                technique="edit_distance", edit_distance=d, short_target=len(target) <= 5)
            if best is None or sig.score > best.score:
                best = sig
        if best is not None:
            out.append(best)
        return out

    def _combosquat(self, entry: BrandEntry, label: str, reg: str) -> list[BrandSignal]:
        if reg in entry.official:
            return []
        best: BrandSignal | None = None
        parts = [p for p in re.split(r"[-_]", label) if p]
        for token in entry.tokens:
            if label == token or len(token) < 4:
                continue
            score = 0.0
            detail: dict = {}
            if len(parts) > 1:
                for part in parts:
                    if part == token:
                        score, detail = max(score, 0.8), {"technique": "hyphenated_token"}
                    elif skeleton(part) == skeleton(token):
                        score, detail = max(score, 0.8), {"technique": "hyphenated_confusable_token"}
                    else:
                        thr = fuzzy_threshold(len(token))
                        if thr and not has_non_ascii(part) and 0 < damerau_levenshtein(part, token, thr) <= thr:
                            score, detail = max(score, 0.7), {"technique": "hyphenated_typo_token"}
            for part in parts:
                if score >= 0.75:
                    break
                if part == token or token not in part:
                    continue
                start = part.find(token)
                prefix, rest = part[:start], part[start + len(token):]
                if _affix_only(prefix) and _affix_only(rest):
                    score, detail = max(score, 0.75), {"technique": "concatenated_affix", "prefix": prefix, "suffix": rest}
                elif not prefix and rest and len(token) >= 5:
                    score, detail = max(score, 0.5), {"technique": "concatenated_prefix", "suffix": rest}
            if score > 0 and (best is None or score > best.score):
                best = self._sig(entry, "combosquat", label, token, score, **detail)
        # 3-character acronyms (dhl, ups, acb): exact token only, every other part an affix word
        for token in entry.short_tokens:
            if label == token:
                continue
            score, detail = 0.0, {}
            if len(parts) > 1 and token in parts and all(p == token or p in AFFIX_WORDS or p.isdigit() for p in parts):
                score, detail = 0.7, {"technique": "hyphenated_acronym"}
            elif len(parts) == 1 and label.startswith(token) and _affix_only(label[3:]) and label[3:]:
                score, detail = 0.6, {"technique": "concatenated_acronym_affix", "suffix": label[3:]}
            elif len(parts) == 1 and label.endswith(token) and _affix_only(label[:-3]) and label[:-3]:
                score, detail = 0.6, {"technique": "concatenated_affix_acronym", "prefix": label[:-3]}
            if score > 0 and (best is None or score > best.score):
                best = self._sig(entry, "combosquat", label, token, score, short_acronym=True, **detail)
        return [best] if best else []

    def _subdomain(self, entry: BrandEntry, sub: str, sub_labels: list[str], reg: str) -> list[BrandSignal]:
        if not sub or reg in entry.official:
            return []
        best: BrandSignal | None = None
        for domain in entry.official:
            if is_suffix_only(domain) or "." not in domain:
                continue
            if sub == domain or sub.endswith("." + domain) or ("." + domain + ".") in ("." + sub + "."):
                best = self._sig(entry, "brand_in_subdomain", f"{sub}.{reg}", domain, 0.9,
                                 technique="embedded_official_domain")
                break
        if best is None:
            for part in sub_labels:
                if part in ("www", "m", "mail"):
                    continue
                pieces = [p for p in re.split(r"[-_]", part) if p]
                for token in entry.tokens:
                    if len(token) < 4:
                        continue
                    if part == token or skeleton(part) == skeleton(token):
                        cand = self._sig(entry, "brand_in_subdomain", f"{sub}.{reg}", token, 0.75,
                                         technique="brand_label")
                    elif token in pieces:
                        cand = self._sig(entry, "brand_in_subdomain", f"{sub}.{reg}", token, 0.65,
                                         technique="brand_token_in_label")
                    else:
                        continue
                    if best is None or cand.score > best.score:
                        best = cand
                if best is None and part in entry.short_tokens:
                    best = self._sig(entry, "brand_in_subdomain", f"{sub}.{reg}", part, 0.65,
                                     technique="acronym_label", short_acronym=True)
        return [best] if best else []

    # ------------------------------------------------------------------ content
    def content_signals(self, title: str | None, text: str | None, *, exclude: set[str] = frozenset()) -> list[BrandSignal]:
        title_f = fold(title or "")[:500]
        text_f = fold(text or "")[:4000]
        informational = bool(INFORMATIONAL_TITLE.search(title or "")) or bool(INFORMATIONAL_TITLE.search(title_f))
        out = []
        for entry in self.entries:
            if entry.brand.brand_id in exclude:
                continue
            best: BrandSignal | None = None
            for phrase in entry.phrases:
                pattern = re.compile(r"(?<![0-9a-z])" + re.escape(phrase) + r"(?![0-9a-z])")
                common = phrase in COMMON_WORD_BRANDS
                for field_name, value in (("title", title_f), ("text", text_f)):
                    if not value or not pattern.search(value):
                        continue
                    score = 0.7 if field_name == "title" else 0.45
                    if field_name == "title" and informational:
                        score = 0.4
                    if common:
                        score *= 0.6
                    if best is None or score > best.score:
                        best = self._sig(entry, "content_claim", phrase, entry.brand.name, score,
                                         field=field_name, informational_context=informational and field_name == "title",
                                         common_word_brand=common)
            for acronym in entry.acronyms:
                pattern = re.compile(r"(?<![0-9A-Za-z])" + re.escape(acronym) + r"(?![0-9A-Za-z])")
                for field_name, value in (("title", title or ""), ("text", text or "")):
                    if value and pattern.search(value[:4000]):
                        # acronyms collide with ordinary abbreviations (UPS battery): weak alone
                        score = 0.5 if field_name == "title" and not informational else 0.35
                        if best is None or score > best.score:
                            best = self._sig(entry, "content_claim", acronym, entry.brand.name, score,
                                             field=field_name, acronym=True)
            if best:
                out.append(best)
        return out


def _affix_only(text: str) -> bool:
    """True if text is empty or a concatenation of known affix words (greedy segmentation)."""
    if not text:
        return True
    n = len(text)
    ok = [False] * (n + 1)
    ok[0] = True
    for i in range(1, n + 1):
        for j in range(max(0, i - 16), i):
            if ok[j] and text[j:i] in AFFIX_WORDS:
                ok[i] = True
                break
    return ok[n]


LOOKALIKE_TYPES = {"typosquat", "homoglyph", "tld_swap", "combosquat"}
AFFIRMATIVE_TYPES = {"content_claim", "combosquat", "brand_in_subdomain", "typosquat", "homoglyph",
                     "tld_swap", "logo_match"}
