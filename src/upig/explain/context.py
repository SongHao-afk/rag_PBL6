"""Read a finished v7 scan. Keep page-controlled strings out of prompts and responses."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import requests

from upig.config import ROOT, Settings

NODES = ("HOST", "PATH", "HTML", "IMAGE")
RELATIONS = {a + "_" + b for a in NODES for b in NODES if a != b}
SIGNS = frozenset("""
    cross_form wallet payment_info credentials account_threat messaging investment prize urgency
    brand_mismatch ip_host punycode free_hosting odd_tld public_org official_brand vn_domain contact org_content
""".split())
# Labels describe measurements, not verdicts. Do not interpret the mere presence of a
# script, password input, etc. as evidence that it was used to steal anything.
FEATURES = {
    "has_cross_host_action": "form submits to another host",
    "n_form_http": "{} forms submitting over HTTP",
    "n_form_external": "{} external form destinations",
    "n_password_inputs": "{} password fields",
    "n_payment_inputs": "{} payment fields",
    "n_email_inputs": "{} email fields",
    "n_tel_inputs": "{} telephone fields",
    "host_is_ip": "IP address as hostname",
    "has_punycode": "punycode in hostname",
    "n_js_redirects": "{} JavaScript redirects",
    "n_obfuscated_js": "{} obfuscated scripts",
    "n_meta_refresh": "{} meta refresh tags",
    "n_iframes": "{} embedded frames",
    "n_hidden_inputs": "{} hidden form fields",
    "n_external_scripts": "{} third-party JavaScript files",
    "n_external_links": "{} outbound links",
    "num_subdomains": "{} subdomains",
    "path_depth": "{} URL path segments",
    "n_forms": "{} forms",
    "has_encoded_chars": "encoded URL characters",
    "num_digits": "{} digits in URL",
    "has_https": "HTTPS",
    "len_host": "{} characters in hostname",
}
# Plain English for each sign, in the words consumer and security guides use. Internal codes such as "odd tld" or
# "cross form" never appear in documents, so they must not reach the encoder, the reranker or the LLM.
SIGN_TEXT = {
    "cross_form": "form sends the information you enter to another website",
    "wallet": "asks for a crypto wallet or its recovery phrase",
    "payment_info": "asks for card or identity details",
    "credentials": "asks for a login password",
    "account_threat": "says there is a problem with your account",
    "messaging": "moves the conversation to a messaging app",
    "investment": "promises investment profits",
    "prize": "promises a prize or gift",
    "urgency": "pressures you to act immediately",
    "brand_mismatch": "uses a well-known company name on an unofficial web address",
    "ip_host": "web address is a numeric IP address",
    "punycode": "web address uses lookalike characters",
    "free_hosting": "site hosted on a free website builder",
    "odd_tld": "uncommon domain ending often used by scammers",
    "public_org": "government or education domain",
    "official_brand": "official web address of the brand",
    "vn_domain": "Vietnamese .vn domain",
    "contact": "shows contact and legal information",
    "org_content": "describes the organization's activities",
}
# The backend's questions in Vietnamese, for the Vietnamese guides. The reranker scores a sentence far higher against a
# question in its own language: "...dẫn dụ vào các OTT ... như Telegram, Viber, WhatsApp" scored 0.38 against "Scammers
# ask you to move the conversation to WhatsApp or Telegram" and 0.72 against the Vietnamese line below.
GOALS_VI = {
    "cross_form": "Trang web giả gửi thông tin cá nhân bạn nhập cho kẻ lừa đảo",
    "wallet": "Không chia sẻ cụm từ khôi phục hay khoá riêng tư của ví tiền số; kẻ gian dùng nó để lấy tiền của bạn",
    "payment_info": "Kẻ lừa đảo hỏi số thẻ, tài khoản ngân hàng hoặc giấy tờ tuỳ thân để lấy tiền hoặc mạo danh bạn",
    "credentials": "Trang web giả mạo trang đăng nhập để lấy tên đăng nhập, mật khẩu và mã OTP bạn nhập",
    "account_threat": "Tin nhắn lừa đảo báo tài khoản của bạn có vấn đề, sắp bị khoá và bắt bạn xác minh thông tin",
    "messaging": "Kẻ lừa đảo dụ bạn chuyển sang nhắn tin qua Zalo, Telegram hoặc WhatsApp",
    "investment": "Lừa đảo đầu tư hứa lợi nhuận cao, ít rủi ro, thường dùng tiền ảo",
    "prize": "Lừa đảo báo trúng thưởng, tặng quà rồi bắt nộp phí hoặc khai thông tin cá nhân để nhận",
    "urgency": "Kẻ lừa đảo hối thúc bạn làm ngay để bạn không kịp suy nghĩ",
    "brand_mismatch": "Kẻ lừa đảo tạo trang web giả mang tên ngân hàng hoặc công ty nổi tiếng trong địa chỉ trang",
    "ip_host": "Đường link lừa đảo dùng địa chỉ IP thay cho tên miền",
    "punycode": "Tên miền giả dùng ký tự trông giống chữ thật để bắt chước trang web chính thức",
    "free_hosting": "Trang lừa đảo đặt trên dịch vụ tạo web hoặc lưu trữ miễn phí",
}
# Worded like the guides' own lead-ins ("... nạn nhân cần phải:"). "Liên hệ ngay lập tức với ngân hàng ... dừng mọi giao
# dịch." scored 0.87 against this line and 0.41 against "Cần làm gì khi đã lỡ đưa mật khẩu, mã OTP, số thẻ cho kẻ lừa đảo".
ADVICE_VI = {
    "PHISHING": "Nạn nhân cần làm gì khi bị lừa đảo chuyển tiền hoặc lộ mật khẩu, mã OTP, số thẻ",
    "BENIGN": "Kiểm tra kỹ địa chỉ trang web trước khi nhập mật khẩu hoặc thông tin cá nhân",
}
# A quote for a sign must mention its subject (English or Vietnamese). The reranker alone accepted "scammers say there
# is a problem with your account" for "scammers move you to WhatsApp or Telegram".
TOPICS = {
    "credentials": r"password|passcode|log.?in|sign.?in|user.?name|credential|authenticat|one.time|\botp\b|mật khẩu|đăng nhập|"
                   r"mã xác thực",
    "cross_form": r"\bforms?\b|submit|web ?sites?\b|web pages?\b|fake sites?\b|gathered|harvest|biểu mẫu|trang web|"
                  r"trang giả",
    "payment_info": r"card|payment|bank account|billing|\bcvv\b|identity|social security|số thẻ|thanh toán|"
                    r"tài khoản ngân hàng|căn cước|giấy tờ",
    "account_threat": r"account|suspend|locked|verify|verification|confirm|tài khoản|khóa|khoá|xác minh|xác nhận",
    "messaging": r"whatsapp|telegram|messaging app|zalo|viber|signal app|chat app|group chat|ứng dụng nhắn tin|"
                 r"nhắn tin qua|chat ott|ứng dụng chat",
    "wallet": r"wallet|seed|recovery phrase|private key|crypto|bitcoin|\bví\b|tiền số|tiền ảo|tiền điện tử",
    "investment": r"invest|profit|returns?\b|crypto|đầu tư|lợi nhuận|sinh lời",
    "prize": r"prize|\bwon\b|\bwin|lottery|sweepstakes|gift|reward|giveaway|trúng thưởng|quà",
    "urgency": r"urgent|immediately|right away|act now|act fast|pressure|hurry|deadline|gấp|ngay lập tức|khẩn",
    "brand_mismatch": r"compan|brand|business|organi[sz]ation|web address|\burl|domain|impersonat|imitat|look like|"
                      r"giả mạo|thương hiệu|tên miền|địa chỉ",
    "ip_host": r"\bip\b|numbers|domain|địa chỉ ip",
    "punycode": r"look.?alike|similar|characters|homograph|punycode|domain|ký tự",
    "free_hosting": r"free|hosting|website builder|miễn phí",
    "odd_tld": r"domain|top.level|\btld|web address|tên miền|đuôi",
}
ADVICE_TOPIC = {
    "PHISHING": r"\b(?:report|chang|contact|call|freez|reset|cancel|disput|tell)\w*|báo cáo|trình báo|tố giác|báo công an|"
                r"đổi mật khẩu|liên hệ|gọi|khóa thẻ|khoá thẻ",
    "BENIGN": r"address|\burl|web ?site|domain|link|https|đường link|địa chỉ|tên miền",
}
# Measurements that belong to a sign, so a sign's search uses its own evidence instead of the strongest overall.
RELATED = {
    "credentials": ("n_password_inputs", "n_email_inputs", "has_cross_host_action", "n_form_http", "has_https"),
    "cross_form": ("has_cross_host_action", "n_form_external", "n_password_inputs", "n_email_inputs", "n_form_http"),
    "payment_info": ("n_payment_inputs", "n_tel_inputs", "has_cross_host_action", "has_https"),
    "account_threat": ("n_password_inputs", "n_email_inputs"),
    "messaging": ("n_external_links",),
    "wallet": ("n_password_inputs", "n_hidden_inputs"),
    "prize": ("n_tel_inputs",),
    "urgency": ("n_js_redirects", "n_meta_refresh"),
    "brand_mismatch": ("num_subdomains", "has_punycode", "len_host"),
    "ip_host": ("host_is_ip",),
    "punycode": ("has_punycode",),
    "free_hosting": ("num_subdomains",),
    "odd_tld": ("num_subdomains", "len_host"),
}
ADVICE_RELATED = ("credentials", "payment_info", "wallet", "cross_form", "n_password_inputs", "n_payment_inputs")
FEATURES_VI = {
    "has_cross_host_action": "biểu mẫu gửi dữ liệu sang máy chủ khác",
    "n_form_http": "{} biểu mẫu gửi qua HTTP không mã hoá",
    "n_form_external": "{} biểu mẫu gửi sang máy chủ khác",
    "n_password_inputs": "{} ô mật khẩu", "n_payment_inputs": "{} ô thanh toán", "n_email_inputs": "{} ô email",
    "n_tel_inputs": "{} ô số điện thoại", "host_is_ip": "địa chỉ là dãy số IP", "has_punycode": "tên miền dùng Punycode",
    "n_js_redirects": "{} lần chuyển hướng bằng JavaScript", "n_obfuscated_js": "{} đoạn mã bị làm rối",
    "n_meta_refresh": "{} thẻ tự chuyển trang", "n_iframes": "{} khung nhúng", "n_hidden_inputs": "{} ô ẩn",
    "n_external_scripts": "{} tệp JavaScript từ bên ngoài", "n_external_links": "{} liên kết ra ngoài",
    "num_subdomains": "{} tên miền phụ", "path_depth": "{} đoạn đường dẫn", "n_forms": "{} biểu mẫu",
    "has_encoded_chars": "ký tự mã hoá trong địa chỉ", "num_digits": "{} chữ số trong địa chỉ",
    "has_https": "địa chỉ không dùng HTTPS", "len_host": "tên miền dài {} ký tự",
}
TERMS_VI = {
    "one-time password": "mã OTP", "password": "mật khẩu", "login": "đăng nhập", "banking": "ngân hàng",
    "payment card": "số thẻ", "wallet recovery phrase": "cụm từ khôi phục ví", "cryptocurrency": "tiền số",
    "money transfer": "chuyển tiền", "account verification": "xác minh tài khoản",
    "account suspension": "khoá tài khoản",
}
# Only vocabulary matches are kept. Even a sign's title or a field name can contain
# arbitrary HTML, personal information, a token or instructions for a model.
TERMS = {
    "one-time password": r"otp|one.time password|mã xác thực",
    "password": r"password|mật khẩu",
    "login": r"login|sign.in|đăng nhập",
    "banking": r"bank(ing)?|ngân hàng",
    "payment card": r"credit card|số thẻ|cvv",
    "wallet recovery phrase": r"seed phrase|recovery phrase|cụm từ khôi phục",
    "cryptocurrency": r"usdt|bitcoin|btc|crypto",
    "money transfer": r"chuyển khoản|chuyển tiền|wire transfer",
    "Telegram": "telegram", "WhatsApp": "whatsapp", "Zalo": "zalo",
    "account verification": r"verify|verification|xác minh",
    "account suspension": r"suspended|khóa tài khoản|khoá tài khoản",
}


@dataclass
class Scan:
    label: str
    facts: dict[str, str]
    signals: dict
    terms: dict[str, list[str]] = field(default_factory=dict)    # sign -> vocabulary seen in its parts
    values: dict[str, float] = field(default_factory=dict)       # feature -> measured value

    def observed_vi(self, keys: list[str]) -> str | None:
        """What this page showed for these signs and measurements, in Vietnamese. No LLM, no page text."""
        words, parts = [], []
        for k in keys:
            for term in self.terms.get(k, []):
                vi = TERMS_VI.get(term) or ("tên " + term.split(" (")[0] if " (" in term else term)
                if vi not in words:
                    words.append(vi)
        if words:
            parts.append("nhắc tới " + ", ".join(words[:4]))
        for k in keys:
            if k not in FEATURES_VI or k not in self.facts or (k == "has_https" and self.values.get(k, 0) > 0):
                continue
            text = FEATURES_VI[k]
            if "{}" in text:
                text = "có " + text.format(round(self.values.get(k, 0)))
            parts.append(text)
        return "Trên trang này: " + "; ".join(parts[:4]) + "." if parts else None

    def measurements_vi(self) -> dict[str, str]:
        descriptions = {
            "n_email_inputs": "ô email", "n_password_inputs": "ô mật khẩu", "n_payment_inputs": "ô thanh toán",
            "n_form_external": "biểu mẫu gửi sang máy chủ khác", "n_js_redirects": "lần chuyển hướng bằng JavaScript",
            "num_subdomains": "tên miền phụ", "path_depth": "đoạn đường dẫn", "num_digits": "chữ số trong địa chỉ",
            "n_external_scripts": "tệp JavaScript từ bên ngoài", "n_external_links": "liên kết ra ngoài",
        }
        return {k: f"{self.facts[k].split()[0]} {v}" for k, v in descriptions.items() if k in self.facts}

    def summary(self) -> str:
        """Render the actual prediction and signed attributions without asking an LLM to do math."""
        p, t = self.signals["probability"], self.signals["threshold"]
        text = "Mô hình cảnh báo lừa đảo" if self.label == "PHISHING" else "Mô hình chưa phát hiện lừa đảo"
        if p is not None and t is not None:
            text += f" (điểm {p:.1%}, ngưỡng {t:.1%})".replace(".", ",")
        parts = [text + "."]
        details = list(self.measurements_vi().values())
        if details:
            parts.append("Lần quét ghi nhận " + ", ".join(details[:4]) + ".")
        if "has_cross_host_action" in self.facts and "n_form_external" not in self.facts:
            parts.append("Biểu mẫu có địa chỉ nhận dữ liệu ở máy chủ khác.")
        if "has_punycode" in self.facts:
            parts.append("Tên miền có sử dụng Punycode.")
        names = {"HOST": "Tên miền", "PATH": "Đường dẫn", "HTML": "Nội dung trang", "IMAGE": "Ảnh chụp"}
        nodes = self.signals["nodes"]
        for sign, direction in ((1, "tăng"), (-1, "giảm")):
            key = max(nodes, key=lambda k: sign * nodes[k], default=None)
            if key and sign * nodes[key] >= 0.005:
                parts.append(f"{names[key]} góp phần {direction} điểm nghi ngờ (Shapley {nodes[key]:+.2f}).")
        changed = self.signals["screenshot_changed_decision"]
        if changed is not None and "IMAGE" in nodes:
            parts.append("Ảnh chụp làm thay đổi kết luận." if changed else "Ảnh chụp không làm thay đổi kết luận.")
        return " ".join(parts)


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and -1e9 < value < 1e9:
        return round(value, 6)
    return None


def _rows(value):
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


@lru_cache(maxsize=4)
def _brand_terms(configs: Path) -> dict[str, str]:
    """Read local KB2 seed names and aliases only. No online brand lookup."""
    from upig.kb.brand.wikidata import load_seeds

    path = configs / "brands_seed.yaml"
    if not path.is_file():
        return {}
    return {alias.casefold(): f"{seed.name} ({seed.kind})" for seed in load_seeds(path)
            for alias in [seed.name, seed.id, *seed.aliases] if isinstance(alias, str) and len(alias) >= 3}


def extract_scan(result: dict, configs: Path = ROOT / "configs") -> Scan | None:
    xai = result.get("xai")
    label = result.get("prediction")
    if label not in ("BENIGN", "PHISHING") or not isinstance(xai, dict) or xai.get("status") != "OK":
        return None
    facts, signs, ig, found, values = {}, {}, {}, {}, {}
    for sign in _rows((xai.get("signs") or {}).get("signs")):
        code = sign.get("code")
        if code not in SIGNS:
            continue
        signs[code] = {"used": sign.get("used") is True, "effect": _number(sign.get("effect"))}
        text = " ".join(str(p.get("text", ""))[:200] for p in _rows(sign.get("pieces"))[:6])
        terms = [word for word, pattern in TERMS.items() if re.search(rf"\b(?:{pattern})\b", text, re.I)]
        if code in ("brand_mismatch", "official_brand"):
            names = _brand_terms(configs)
            tokens = re.findall(r"[^\W_]+", text.casefold())
            terms = list(dict.fromkeys(names[t] for t in tokens if t in names))[:2] + terms
        found[code] = terms[:4]
        facts[code] = ", ".join([SIGN_TEXT[code], *terms[:4]])

    features = _rows(xai.get("features")) or _rows(xai.get("top_features"))
    features = {f["feature"]: f for f in features if f.get("feature") in FEATURES}
    for key, template in FEATURES.items():
        f = features.get(key, {})
        value = _number(f.get("value"))
        if value is None or value < 0 or ((result.get("features_used") or {}).get("html") is False
                                          and key.startswith(("n_", "has_cross"))):
            continue
        if round(value) > 0:
            description = "URL uses HTTPS" if key == "has_https" else template.format(round(value))
            if round(value) == 1 and "{}" in template:
                description = re.sub(r"(field|file|script|link|form|frame|subdomain|digit|tag|redirect|segment|destination|character)s\b",
                                     r"\1", description)
            facts[key] = description
        elif key == "has_https":
            facts[key] = "URL without HTTPS"
        else:
            continue
        values[key] = value
        if xai.get("ig_quality_ok") is not False and _number(f.get("ig")) is not None:
            ig[key] = _number(f["ig"])
    if not facts:
        return None
    # Keep the signed scores separate. Shapley and IG are not additive with the image adjustment.
    decision = xai.get("decision") or {}
    signals = {
        "probability": _number(result.get("phishing_probability")),
        "threshold": _number(result.get("threshold")),
        "signs": signs, "ig": ig,
        "nodes": {n["node"]: _number(n.get("shapley")) for n in _rows(xai.get("nodes"))
                  if n.get("node") in NODES and _number(n.get("shapley")) is not None},
        "relations": {r["relation"]: _number(r.get("shapley")) for r in _rows(xai.get("relations"))
                      if r.get("relation") in RELATIONS
                      and _number(r.get("shapley")) is not None},
        "visual_adjustment_logit": _number(decision.get("visual_adjustment_logit")),
        "screenshot_changed_decision": decision.get("screenshot_changed_decision")
        if isinstance(decision.get("screenshot_changed_decision"), bool) else None,
    }
    return Scan(label, facts, signals, found, values)


def load_scan(settings: Settings, case_id: str) -> Scan | None:
    """Fetch /scans/{id} only. Waiting for /explanation would block on our own reply."""
    if not re.fullmatch(r"[0-9a-f]{32}", case_id):
        return None
    try:
        base = urlsplit(settings.scan_base_url)
        if (base.scheme not in ("http", "https") or not base.hostname or base.username is not None
                or base.query or base.fragment):
            return None
        headers = {"X-API-Key": settings.scan_api_key} if settings.scan_api_key else {}
        r = requests.get(f"{settings.scan_base_url.rstrip('/')}/api/v1/scans/{case_id}",
                         headers=headers, timeout=(2, 5), allow_redirects=False)
        if r.status_code != 200:
            return None
        body = r.json()
        if body.get("scan_id") != case_id or body.get("status") != "completed":
            return None
        return extract_scan(body.get("result") or {}, settings.configs_dir)
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        return None
