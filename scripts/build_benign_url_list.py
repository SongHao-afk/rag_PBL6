"""Gom danh sách URL benign để crawler của backend chụp (1440x900).

Chỉ đọc danh sách công khai, robots.txt, sitemap và trang chủ (để lấy link). Không chụp trang,
không gửi form. Kết quả: một CSV các URL theo 5 nhóm và bảng đếm số URL/domain thật của từng nhóm.

Nhóm:
  shopping  - thương mại điện tử VN: danh sách tự chọn + UT1 'shopping' lọc .vn; trang con từ sitemap/link trang chủ
  education - trường học VN (Wikidata + Hipo university-domains-list) + học trực tuyến; cổng SV qua Cert Spotter
  brand     - trang đăng nhập/tài khoản/trợ giúp thật của thương hiệu hay bị giả mạo + ngân hàng, ví VN
  popular   - website .vn phổ biến khác từ Tranco (bỏ cờ bạc, người lớn), trang con từ link trang chủ
  social    - trang đăng nhập/đăng ký/trợ giúp của mạng xã hội + fanpage lấy từ footer các site ở trên

Ví dụ:
  python -I scripts/build_benign_url_list.py --out data/crawl_lists --pilot      # thử nhanh vài domain mỗi nhóm
  python -I scripts/build_benign_url_list.py --out data/crawl_lists              # chạy đầy đủ
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import random
import re
import sys
import threading
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import robotparser
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests
import tldextract
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (compatible; pbl6-url-list/0.1; research)"
EXT = tldextract.TLDExtract(suffix_list_urls=())  # dùng danh sách hậu tố đóng gói sẵn, không tải mạng
PER_DOMAIN_CAP = 150        # tối đa URL mỗi domain đăng ký trong danh sách cuối
DISCOVER_LIMIT = 1000       # dừng tìm khi một domain đã có ngần này URL
HOST_INTERVAL = 1.0         # giây giữa hai request tới cùng host
MAX_URL_LEN = 300           # giống giới hạn URL của PBL6
SEED = 42

SHOPPING_SEEDS = """
tiki.vn shopee.vn lazada.vn sendo.vn thegioididong.com dienmayxanh.com bachhoaxanh.com cellphones.com.vn
fptshop.com.vn hoanghamobile.com nguyenkim.com mediamart.vn pico.vn phongvu.vn gearvn.com anphatpc.com.vn
hacom.vn hasaki.vn guardian.com.vn concung.com kidsplaza.vn bibomart.com.vn fahasa.com winmart.vn
cooponline.vn pharmacity.vn nhathuoclongchau.com.vn nhathuocankhang.com vascara.com juno.vn canifa.com
routine.vn yame.vn coolmate.me bitis.com.vn pnj.com.vn thegioiskinfood.com hnammobile.com didongviet.vn
viettelstore.vn chotot.com muaban.net dienmaycholon.vn hc.com.vn websosanh.vn vinpearl.com vietjetair.com
vietnamairlines.com traveloka.com mytour.vn ivivu.com vexere.com grab.com be.com.vn baemin.vn
""".split()

ELEARNING_SEEDS = """
olm.vn hocmai.vn vietjack.com hoc247.net loigiaihay.com tuyensinh247.com vndoc.com moon.vn onluyen.vn
k12online.vn vnedu.vn smas.edu.vn hocvalam.vn azota.vn shub.edu.vn edu.viettel.vn coursera.org edx.org
khanacademy.org udemy.com duolingo.com quizlet.com classroom.google.com moodle.org
""".split()

BRAND_SEEDS = {
    "microsoft": ["https://login.microsoftonline.com/", "https://login.live.com/", "https://outlook.live.com/owa/",
                  "https://www.office.com/", "https://account.microsoft.com/", "https://www.microsoft.com/"],
    "google": ["https://accounts.google.com/", "https://myaccount.google.com/", "https://mail.google.com/",
               "https://drive.google.com/", "https://www.google.com/"],
    "apple": ["https://appleid.apple.com/", "https://www.icloud.com/", "https://www.apple.com/"],
    "paypal": ["https://www.paypal.com/signin", "https://www.paypal.com/"],
    "amazon": ["https://www.amazon.com/", "https://www.amazon.com/ap/signin"],
    "netflix": ["https://www.netflix.com/login", "https://www.netflix.com/"],
    "adobe": ["https://account.adobe.com/", "https://www.adobe.com/"],
    "dropbox": ["https://www.dropbox.com/login", "https://www.dropbox.com/"],
    "docusign": ["https://account.docusign.com/", "https://www.docusign.com/"],
    "linkedin": ["https://www.linkedin.com/login", "https://www.linkedin.com/"],
    "dhl": ["https://www.dhl.com/vn-en/home.html", "https://www.dhl.com/"],
    "fedex": ["https://www.fedex.com/"], "ups": ["https://www.ups.com/"], "usps": ["https://www.usps.com/"],
    "chase": ["https://www.chase.com/"], "wellsfargo": ["https://www.wellsfargo.com/"],
    "bankofamerica": ["https://www.bankofamerica.com/"], "steam": ["https://store.steampowered.com/login/"],
    "binance": ["https://www.binance.com/"], "coinbase": ["https://www.coinbase.com/"],
    "whatsapp": ["https://web.whatsapp.com/", "https://www.whatsapp.com/"], "telegram": ["https://web.telegram.org/", "https://telegram.org/"],
    "yahoo": ["https://login.yahoo.com/", "https://www.yahoo.com/"], "aol": ["https://login.aol.com/"],
    "dhl_vn": ["https://www.dhl.com/vn-vi/home.html"], "zoom": ["https://zoom.us/signin", "https://zoom.us/"],
    "spotify": ["https://accounts.spotify.com/login", "https://www.spotify.com/"],
    "vietcombank": ["https://www.vietcombank.com.vn/", "https://vcbdigibank.vietcombank.com.vn/"],
    "techcombank": ["https://techcombank.com/"], "mbbank": ["https://www.mbbank.com.vn/", "https://online.mbbank.com.vn/"],
    "vpbank": ["https://www.vpbank.com.vn/"], "acb": ["https://acb.com.vn/", "https://online.acb.com.vn/"],
    "bidv": ["https://bidv.com.vn/"], "vietinbank": ["https://www.vietinbank.vn/", "https://ipay.vietinbank.vn/"],
    "agribank": ["https://www.agribank.com.vn/"], "tpbank": ["https://tpb.vn/", "https://ebank.tpb.vn/"],
    "sacombank": ["https://www.sacombank.com.vn/"], "shb": ["https://www.shb.com.vn/"], "hdbank": ["https://hdbank.com.vn/"],
    "vib": ["https://www.vib.com.vn/"], "msb": ["https://www.msb.com.vn/"], "ocb": ["https://ocb.com.vn/"],
    "seabank": ["https://www.seabank.com.vn/"], "eximbank": ["https://eximbank.com.vn/"], "lpbank": ["https://lpbank.com.vn/"],
    "namabank": ["https://www.namabank.com.vn/"], "abbank": ["https://www.abbank.vn/"], "pvcombank": ["https://www.pvcombank.com.vn/"],
    "momo": ["https://momo.vn/"], "zalopay": ["https://zalopay.vn/"], "vnpay": ["https://vnpay.vn/"],
    "viettelmoney": ["https://viettelmoney.vn/"], "vnpost": ["https://vnpost.vn/"], "evn": ["https://www.evn.com.vn/"],
    "dichvucong": ["https://dichvucong.gov.vn/"], "thue": ["https://thuedientu.gdt.gov.vn/"], "bhxh": ["https://baohiemxahoi.gov.vn/"],
}

SOCIAL_SEEDS = {
    "facebook.com": ["https://www.facebook.com/", "https://www.facebook.com/login/", "https://www.facebook.com/r.php",
                     "https://www.facebook.com/help/", "https://www.facebook.com/recover/initiate/"],
    "instagram.com": ["https://www.instagram.com/", "https://www.instagram.com/accounts/login/",
                      "https://www.instagram.com/accounts/emailsignup/", "https://help.instagram.com/"],
    "tiktok.com": ["https://www.tiktok.com/", "https://www.tiktok.com/login", "https://www.tiktok.com/signup",
                   "https://support.tiktok.com/vi"],
    "youtube.com": ["https://www.youtube.com/", "https://www.youtube.com/feed/trending"],
    "x.com": ["https://x.com/", "https://x.com/i/flow/login", "https://help.x.com/"],
    "zalo.me": ["https://zalo.me/", "https://chat.zalo.me/", "https://id.zalo.me/"],
    "linkedin.com": ["https://www.linkedin.com/signup"], "threads.net": ["https://www.threads.net/"],
    "messenger.com": ["https://www.messenger.com/"], "pinterest.com": ["https://www.pinterest.com/"],
    "reddit.com": ["https://www.reddit.com/login/"], "discord.com": ["https://discord.com/login"],
}
SOCIAL_DOMAINS = {"facebook.com", "fb.com", "instagram.com", "tiktok.com", "youtube.com", "x.com", "twitter.com",
                  "linkedin.com", "zalo.me", "threads.net", "pinterest.com"}

FREE_HOSTS = {"blogspot.com", "wordpress.com", "github.io", "weebly.com", "wixsite.com", "wix.com", "firebaseapp.com",
              "web.app", "pages.dev", "vercel.app", "netlify.app", "glitch.me", "000webhostapp.com", "sites.google.com",
              "forms.gle", "docs.google.com", "bit.ly", "tinyurl.com", "linktr.ee", "notion.site", "carrd.co",
              "webflow.io", "herokuapp.com", "azurewebsites.net", "blob.core.windows.net", "r2.dev", "ipfs.io"}
BAD_DOMAIN_RE = re.compile(r"(bet|casino|nhacai|nha-cai|baccarat|nohu|no-hu|taixiu|tai-xiu|xocdia|xoc-dia|keonha|soikeo|"
                           r"soi-keo|lode|lo-de|slot|poker|sex|porn|jav|xxx|phimheo|vlxx|18\+|cado|danhbai|game-bai|gamebai|"
                           r"\d{2,}win|win\d{2,}|\d{2,}vip|vip\d{2,}|\d{2,}club|club\d{2,}|okvip|kubet|w88|fun88|fb88|v9bet)", re.I)
SKIP_EXT = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".zip", ".rar", ".apk", ".exe", ".doc", ".docx",
            ".xls", ".xlsx", ".ppt", ".pptx", ".mp4", ".mp3", ".xml", ".gz", ".json", ".css", ".js", ".ico")
SKIP_PATH_RE = re.compile(r"(logout|log-out|signout|sign-out|dang-xuat|unsubscribe|/cart/add|add-to-cart|/print/|"
                          r"/feed/?$|/rss|/wp-json|/wp-admin|/cdn-cgi/|\?replytocom=)", re.I)
TRACKING_RE = re.compile(r"^(utm_[a-z]+|scm|spm|gclid|fbclid|ref|ref_src|from|src|trk|trackingId|_ga|mc_cid|mc_eid|itm_[a-z]+)=", re.I)
LOGIN_RE = re.compile(r"(login|log-in|signin|sign-in|sign_in|dang-nhap|dangnhap|đăng nhập|account|tai-khoan|tài khoản|"
                      r"register|signup|sign-up|dang-ky|đăng ký|member|thanh-vien|sso|portal|ebank|ibank|digibank|"
                      r"internet banking|ngân hàng điện tử|online banking|password|forgot|quen-mat-khau)", re.I)
HELP_RE = re.compile(r"(help|support|ho-tro|hỗ trợ|faq|cau-hoi|contact|lien-he|security|bao-mat|privacy)", re.I)
PORTAL_RE = re.compile(r"^(sv|sinhvien|student|students|daotao|dt|pdt|qldt\d*|qlht|lms|elearning|e-learning|moodle|"
                       r"portal|cong|sso|cas|login|tuyensinh|thuvien|lib|library|online|hoctap|dkhp|dangky|ums|"
                       r"edu|courses?|classroom|ctsv|ktx)$", re.I)


def reg_domain(host: str) -> str:
    e = EXT(host or "")
    return f"{e.domain}.{e.suffix}".lower() if e.suffix else (host or "").lower()


def clean_url(u: str, base: str | None = None) -> str | None:
    try:
        u = urljoin(base, u.strip()) if base else u.strip()
        p = urlsplit(u)
    except ValueError:
        return None
    if p.scheme not in ("http", "https") or not p.hostname:
        return None
    path = p.path or "/"
    if path.lower().endswith(SKIP_EXT) or SKIP_PATH_RE.search(u):
        return None
    query = "&".join(kv for kv in p.query.split("&") if kv and not TRACKING_RE.match(kv))
    out = urlunsplit((p.scheme, p.hostname.lower() + (f":{p.port}" if p.port else ""), path, query, ""))
    return out if len(out) <= MAX_URL_LEN else None


class Net:
    """requests có giãn cách theo host, giới hạn dung lượng đọc, giải nén gzip có giới hạn."""

    def __init__(self):
        self.local = threading.local()
        self.lock = threading.Lock()
        self.last = defaultdict(float)
        self.host_locks = defaultdict(threading.Lock)
        self.stats = Counter()

    def session(self):
        if not hasattr(self.local, "s"):
            s = requests.Session()
            s.headers.update({"User-Agent": UA, "Accept-Language": "vi,en;q=0.8"})
            self.local.s = s
        return self.local.s

    def get(self, url, max_bytes=2_000_000, timeout=(8, 20)):
        host = urlsplit(url).hostname or ""
        with self.lock:
            hl = self.host_locks[host]
        with hl:
            wait = self.last[host] + HOST_INTERVAL - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.session().get(url, timeout=timeout, stream=True, allow_redirects=True)
                data = bytearray()
                for chunk in r.iter_content(65536):
                    data.extend(chunk)
                    if len(data) >= max_bytes:
                        break
                r.close()
                self.stats["ok" if r.status_code < 400 else f"http_{r.status_code}"] += 1
                body = bytes(data)
                if body[:2] == b"\x1f\x8b":
                    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    body = d.decompress(body, max_bytes * 8)
                return r.status_code, r.url, body
            except requests.RequestException as exc:
                self.stats[type(exc).__name__] += 1
                return None, url, b""
            finally:
                self.last[host] = time.time()


NET = Net()
ROBOTS: dict[str, tuple[robotparser.RobotFileParser | None, list[str]]] = {}
ROBOTS_LOCK = threading.Lock()


def robots_for(scheme_host: str):
    with ROBOTS_LOCK:
        if scheme_host in ROBOTS:
            return ROBOTS[scheme_host]
    status, _, body = NET.get(scheme_host + "/robots.txt", max_bytes=500_000)
    rp, maps = None, []
    if status and status < 400 and body:
        text = body.decode("utf-8", "replace")
        if "<html" not in text[:500].lower():
            rp = robotparser.RobotFileParser()
            rp.parse(text.splitlines())
            maps = list(rp.site_maps() or [])
    with ROBOTS_LOCK:
        ROBOTS[scheme_host] = (rp, maps)
    return rp, maps


def allowed(url: str) -> bool:
    p = urlsplit(url)
    rp, _ = robots_for(f"{p.scheme}://{p.netloc}")
    return True if rp is None else rp.can_fetch("*", url)


LOC_RE = re.compile(rb"<loc>\s*([^<\s]+)\s*</loc>", re.I)


def sitemap_pages(start_host: str, want_domain: str, limit: int, rng: random.Random, prefer: re.Pattern | None = None,
                  max_docs: int = 12):
    """Trang con từ sitemap: đi qua sitemap index (lấy mẫu tối đa 4 sitemap con mỗi tầng, sâu 3 tầng)."""
    _, maps = robots_for(start_host)
    queue = list(maps) or [start_host + "/sitemap.xml", start_host + "/sitemap_index.xml"]
    seen, pages, info = set(), [], {"sitemaps": len(maps), "children_listed": 0, "docs_read": 0}
    depth = {u: 0 for u in queue}
    while queue and len(pages) < limit and info["docs_read"] < max_docs:
        sm = queue.pop(0)
        if sm in seen:
            continue
        seen.add(sm)
        status, _, body = NET.get(sm, max_bytes=4_000_000, timeout=(8, 30))
        info["docs_read"] += 1
        if not status or status >= 400 or not body:
            continue
        locs = [x.decode("utf-8", "replace").replace("&amp;", "&") for x in LOC_RE.findall(body)]
        if b"<sitemapindex" in body[:2000].lower() or (locs and all(l.split("?")[0].endswith((".xml", ".xml.gz")) for l in locs[:20])):
            info["children_listed"] += len(locs)
            if depth[sm] >= 3:
                continue
            pick = [l for l in locs if prefer and prefer.search(l)] if prefer else []
            rest = [l for l in locs if l not in pick]
            rng.shuffle(rest)
            for child in (pick[:2] + rest)[:4]:
                if child not in depth:
                    depth[child] = depth[sm] + 1
                    queue.append(child)
            continue
        for l in locs:
            u = clean_url(l)
            if u and reg_domain(urlsplit(u).hostname) == want_domain:
                pages.append(u)
                if len(pages) >= limit:
                    break
    return pages, info


def homepage_links(url: str):
    """(url_cuối, link cùng domain, link mạng xã hội, link đăng nhập) từ trang chủ."""
    status, final, body = NET.get(url, max_bytes=2_000_000)
    if not status or status >= 400 or not body:
        return None, [], [], []
    try:
        soup = BeautifulSoup(body, "lxml")
    except Exception:
        return final, [], [], []
    dom = reg_domain(urlsplit(final).hostname)
    same, social, login = [], [], []
    for a in soup.find_all("a", href=True, limit=3000):
        u = clean_url(a["href"], final)
        if not u:
            continue
        d = reg_domain(urlsplit(u).hostname)
        text = " ".join(a.get_text(" ", strip=True).split())[:80]
        if d == dom:
            same.append(u)
            if LOGIN_RE.search(u) or LOGIN_RE.search(text):
                login.append(u)
        elif d in SOCIAL_DOMAINS and urlsplit(u).path.strip("/"):
            social.append(u)
    return final, same, social, login


def stratified_sample(urls, k, rng, must=()):
    """Lấy tối đa k URL, ưu tiên URL bắt buộc, rồi trải đều theo đoạn path đầu tiên."""
    out, seen = [], set()
    for u in list(must) + []:
        if u not in seen and len(out) < k:
            out.append(u); seen.add(u)
    buckets = defaultdict(list)
    for u in urls:
        if u not in seen:
            seg = (urlsplit(u).path.strip("/").split("/") or [""])[0][:30]
            buckets[seg].append(u)
    for b in buckets.values():
        rng.shuffle(b)
    keys = list(buckets)
    rng.shuffle(keys)
    while len(out) < k and keys:
        for key in list(keys):
            if buckets[key]:
                u = buckets[key].pop()
                if u not in seen:
                    out.append(u); seen.add(u)
                    if len(out) >= k:
                        break
            else:
                keys.remove(key)
    return out


def collect_site(group, source, seed_urls, rng, *, prefer=None, cert_spotter=None, keep_kinds=None, max_pages=None,
                 sitemap_docs=12):
    """Thu URL cho một site (một domain đăng ký). Trả về dict kết quả."""
    first = seed_urls[0]
    p = urlsplit(first)
    dom = reg_domain(p.hostname)
    res = {"group": group, "source": source, "domain": dom, "discovered": 0, "urls": [], "social": [], "alive": False,
           "sitemap_children": 0, "portals": 0, "note": ""}
    found = {}  # url -> kind
    for s in seed_urls:
        final, same, social, login = homepage_links(s)
        if final:
            res["alive"] = True
            if reg_domain(urlsplit(final).hostname) == dom:
                found.setdefault(clean_url(final) or s, "seed")
            for u in login:
                found.setdefault(u, "login")
            for u in same:
                found.setdefault(u, "link")
            res["social"].extend(social)
    if not res["alive"]:
        res["note"] = "không vào được trang"
        return res
    if cert_spotter is not None:
        for host in cert_spotter(dom):
            sub = host[: -len(dom) - 1] if host.endswith("." + dom) else ""
            first_label = sub.split(".")[0] if sub else ""
            if first_label and PORTAL_RE.match(first_label):
                status, final, _ = NET.get(f"https://{host}/", max_bytes=200_000, timeout=(6, 12))
                if status and status < 500 and reg_domain(urlsplit(final).hostname) == dom:
                    u = clean_url(final)
                    if u:
                        found.setdefault(u, "portal")
                        res["portals"] += 1
    enough = max_pages is not None and len(found) >= 3 * max_pages
    if sitemap_docs > 0 and not enough:
        sm_pages, info = sitemap_pages(f"{p.scheme}://{p.netloc}", dom, DISCOVER_LIMIT, rng, prefer, sitemap_docs)
        res["sitemap_children"] = info["children_listed"]
        for u in sm_pages:
            found.setdefault(u, "sitemap")
    if keep_kinds:
        found = {u: k for u, k in found.items() if k in keep_kinds or (k in ("link", "sitemap") and (LOGIN_RE.search(u) or HELP_RE.search(u)))}
    res["discovered"] = len(found)
    must = [u for u, k in found.items() if k in ("seed", "login", "portal")]
    cap = min(PER_DOMAIN_CAP, max_pages or PER_DOMAIN_CAP)
    chosen = stratified_sample(list(found), cap, rng, must=must)
    res["urls"] = [(u, found[u]) for u in chosen]
    return res


class CertSpotter:
    def __init__(self, max_queries):
        self.lock, self.left, self.disabled, self.calls = threading.Lock(), max_queries, False, 0
        self.cache: dict[str, list[str]] = {}

    def __call__(self, domain):
        with self.lock:
            if domain in self.cache:
                return []  # đã dùng cho site khác cùng domain, không tính lại cổng
            self.cache[domain] = []
            if self.disabled or self.left <= 0:
                return []
            self.left -= 1
            self.calls += 1
            time.sleep(1.5)
            try:
                r = requests.get("https://api.certspotter.com/v1/issuances",
                                 params={"domain": domain, "include_subdomains": "true", "expand": "dns_names"},
                                 headers={"User-Agent": UA}, timeout=30)
            except requests.RequestException:
                return []
            if r.status_code == 429:
                self.disabled = True
                print(f"  [Cert Spotter] hết hạn mức sau {self.calls} lần gọi, bỏ qua phần còn lại", flush=True)
                return []
            if r.status_code != 200:
                return []
            try:
                rows = r.json()
            except ValueError:
                return []
        return sorted({n.lower().lstrip("*.") for row in rows for n in row.get("dns_names", []) if n.lower().endswith(domain)})


def fetch_text(url, max_bytes=20_000_000):
    status, _, body = NET.get(url, max_bytes=max_bytes, timeout=(10, 60))
    if not status or status >= 400:
        raise RuntimeError(f"không tải được {url} ({status})")
    return body


def load_sources(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    src = {}
    ut1 = "https://raw.githubusercontent.com/olbat/ut1-blacklists/master/blacklists/{}/domains"
    for cat in ("shopping", "gambling"):
        src[f"ut1_{cat}"] = set(fetch_text(ut1.format(cat)).decode("utf-8", "replace").split())
    src["openphish"] = {urlsplit(l.strip()).hostname for l in fetch_text("https://openphish.com/feed.txt").decode().splitlines() if l.strip()}
    tranco_zip = work / "tranco_top1m.csv.zip"
    if not tranco_zip.exists():
        tranco_zip.write_bytes(fetch_text("https://tranco-list.eu/top-1m.csv.zip", max_bytes=30_000_000))
    with zipfile.ZipFile(tranco_zip) as z:
        name = z.namelist()[0]
        rows = z.read(name).decode("utf-8", "replace").splitlines()
    src["tranco_vn"] = [r.split(",", 1)[1].strip().lower() for r in rows if "," in r and EXT(r.split(",", 1)[1]).suffix.endswith("vn")]
    q = "SELECT DISTINCT ?site WHERE { ?item wdt:P31/wdt:P279* wd:Q38723; wdt:P17 wd:Q881; wdt:P856 ?site. }"
    r = requests.get("https://query.wikidata.org/sparql", params={"query": q},
                     headers={"User-Agent": UA, "Accept": "application/sparql-results+json"}, timeout=90)
    r.raise_for_status()
    src["wikidata_edu"] = sorted({(urlsplit(b["site"]["value"]).hostname or "").lower() for b in r.json()["results"]["bindings"]} - {""})
    hipo = json.loads(fetch_text("https://raw.githubusercontent.com/Hipo/university-domains-list/master/world_universities_and_domains.json"))
    src["hipo_vn"] = sorted({d.lower() for x in hipo if x.get("country") in ("Viet Nam", "Vietnam") for d in x.get("domains", [])})
    return src


def free_host(host):
    return host in FREE_HOSTS or any(host.endswith("." + f) for f in FREE_HOSTS)


def bad_domain(dom, src, curated=False):
    if free_host(dom) or dom in src["openphish"]:
        return True
    return False if curated else bool(BAD_DOMAIN_RE.search(dom) or dom in src["ut1_gambling"])


def bad_url(u, src):
    host = urlsplit(u).hostname or ""
    return free_host(host) or host in src["openphish"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/crawl_lists")
    ap.add_argument("--pilot", action="store_true", help="chỉ vài domain mỗi nhóm để thử code")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--popular", type=int, default=500, help="số domain .vn từ Tranco cho nhóm popular")
    ap.add_argument("--ut1-shopping", type=int, default=150, help="số domain .vn từ UT1 shopping thêm vào nhóm shopping")
    ap.add_argument("--cert-spotter", type=int, default=120, help="tối đa số lần gọi Cert Spotter")
    args = ap.parse_args()
    out = Path(args.out)
    rng = random.Random(SEED)
    t0 = time.time()
    print("Tải danh sách nguồn...", flush=True)
    src = load_sources(out / "_sources")
    print({k: len(v) for k, v in src.items()}, flush=True)

    tasks = []  # (group, source, seed_urls, kwargs)
    shop = list(dict.fromkeys(SHOPPING_SEEDS))
    ut1_vn = sorted(d for d in src["ut1_shopping"] if EXT(d).suffix.endswith("vn") and not bad_domain(reg_domain(d), src))
    rng.shuffle(ut1_vn)
    shop_extra = [d for d in ut1_vn if reg_domain(d) not in {reg_domain(s) for s in shop}][: args.ut1_shopping]
    for d in shop:
        tasks.append(("shopping", "seed", [f"https://{d}/"], {"prefer": re.compile(r"cate|categor|danh-muc|product|san-pham", re.I)}))
    for d in shop_extra:
        tasks.append(("shopping", "ut1", [f"https://{d}/"], {"max_pages": 60, "sitemap_docs": 4}))
    cert = CertSpotter(args.cert_spotter)
    edu_hosts = list(dict.fromkeys(src["wikidata_edu"] + src["hipo_vn"]))
    seen_edu = set()
    for h in edu_hosts:
        dom = reg_domain(h)
        key = h if dom in ("udn.vn", "edu.vn") else dom
        if key in seen_edu:
            continue
        seen_edu.add(key)
        tasks.append(("education", "wikidata+hipo", [f"https://{h}/"], {"cert_spotter": cert, "max_pages": 40, "sitemap_docs": 3}))
    for d in ELEARNING_SEEDS:
        tasks.append(("education", "elearning", [f"https://{d}/"], {"max_pages": 60, "sitemap_docs": 4}))
    for brand, urls in BRAND_SEEDS.items():
        by_dom = defaultdict(list)
        for u in urls:
            by_dom[reg_domain(urlsplit(u).hostname)].append(u)
        for dom, us in by_dom.items():
            tasks.append(("brand", brand, us, {"keep_kinds": ("seed", "login", "portal"), "max_pages": 40, "sitemap_docs": 3}))
    used = {reg_domain(urlsplit(t[2][0]).hostname) for t in tasks}
    popular = []
    for d in src["tranco_vn"]:
        dom = reg_domain(d)
        if dom in used or bad_domain(dom, src) or dom in popular:
            continue
        popular.append(dom)
        if len(popular) >= args.popular:
            break
    for d in popular:
        tasks.append(("popular", "tranco", [f"https://{d}/"], {"max_pages": 6, "sitemap_docs": 2}))
    if args.pilot:
        per = defaultdict(int)
        keep = []
        for t in tasks:
            if per[t[0]] < 3:
                keep.append(t); per[t[0]] += 1
        tasks = keep
        cert.left = 3
    print(f"{len(tasks)} site cần thu ({Counter(t[0] for t in tasks)})", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(collect_site, g, s, seeds, random.Random(f"{SEED}-{seeds[0]}"), **kw): (g, seeds[0])
                for g, s, seeds, kw in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            g, seed = futs[f]
            try:
                results.append(f.result())
            except Exception as exc:
                results.append({"group": g, "source": "error", "domain": reg_domain(urlsplit(seed).hostname), "discovered": 0,
                                "urls": [], "social": [], "alive": False, "sitemap_children": 0, "portals": 0,
                                "note": f"lỗi {type(exc).__name__}"})
            if i % 25 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} site | {time.time() - t0:.0f}s | request: {dict(NET.stats.most_common(5))}", flush=True)

    # Nhóm social: trang vào cố định + fanpage/kênh lấy từ footer các site ở trên
    social_rows = []
    for dom, urls in SOCIAL_SEEDS.items():
        social_rows += [(u, "seed", dom) for u in urls]
    harvested = defaultdict(set)
    for r in results:
        for u in r["social"]:
            c = clean_url(u)
            if c:
                harvested[reg_domain(urlsplit(c).hostname)].add(c)
    for dom, us in harvested.items():
        for u in stratified_sample(sorted(us), PER_DOMAIN_CAP, rng):
            social_rows.append((u, "footer", dom))

    rows, seen = [], set()
    excluded = 0
    for r in results:
        curated = r["group"] == "brand" or r["source"] in ("seed", "elearning")
        if bad_domain(r["domain"], src, curated):
            r["note"] = (r["note"] + " loại: domain xấu").strip()
            excluded += 1
            continue
        for u, kind in r["urls"]:
            if bad_url(u, src):
                continue
            if u not in seen:
                seen.add(u)
                rows.append({"url": u, "group": r["group"], "source": r["source"], "kind": kind, "domain": r["domain"],
                             "host": urlsplit(u).hostname})
    per_dom = Counter(x["domain"] for x in rows)
    for u, kind, dom in social_rows:
        if u not in seen and per_dom[dom] < PER_DOMAIN_CAP and not bad_url(u, src):
            seen.add(u); per_dom[dom] += 1
            rows.append({"url": u, "group": "social", "source": "social", "kind": kind, "domain": dom, "host": urlsplit(u).hostname})

    print("Kiểm tra robots.txt cho từng URL...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        flags = list(ex.map(lambda x: allowed(x["url"]), rows))
    blocked = sum(1 for f in flags if not f)
    rows = [x for x, f in zip(rows, flags) if f]

    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M")
    name = f"benign_urls_{'pilot_' if args.pilot else ''}{stamp}.csv"
    with open(out / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["url", "group", "source", "kind", "domain", "host"])
        w.writeheader(); w.writerows(rows)

    print("\n================ KẾT QUẢ ================")
    print(f"file: {out / name}  | thời gian {time.time() - t0:.0f}s | URL bị robots.txt chặn đã bỏ: {blocked}")
    hdr = f"{'nhóm':10s} {'site thử':>8s} {'vào được':>8s} {'có URL':>7s} {'URL tìm thấy':>12s} {'URL trong danh sách':>19s} {'domain':>7s}"
    print(hdr)
    by_group = defaultdict(list)
    for r in results:
        by_group[r["group"]].append(r)
    final_by_group = Counter(x["group"] for x in rows)
    dom_by_group = defaultdict(set)
    for x in rows:
        dom_by_group[x["group"]].add(x["domain"])
    for g in ("shopping", "education", "brand", "popular"):
        rs = by_group.get(g, [])
        print(f"{g:10s} {len(rs):8d} {sum(r['alive'] for r in rs):8d} {sum(1 for r in rs if r['urls']):7d} "
              f"{sum(r['discovered'] for r in rs):12d} {final_by_group[g]:19d} {len(dom_by_group[g]):7d}")
    print(f"{'social':10s} {'':8s} {'':8s} {'':7s} {sum(len(v) for v in harvested.values()) + sum(len(v) for v in SOCIAL_SEEDS.values()):12d} "
          f"{final_by_group['social']:19d} {len(dom_by_group['social']):7d}")
    print(f"{'TỔNG':10s} {'':8s} {'':8s} {'':7s} {'':12s} {len(rows):19d} {len({x['domain'] for x in rows}):7d}")
    print("\nchi tiết thêm:")
    edu = by_group.get("education", [])
    print(f"  cổng SV/đào tạo tìm qua Cert Spotter: {sum(r['portals'] for r in edu)} (gọi {cert.calls} lần)")
    print(f"  loại theo kind: {dict(Counter(x['kind'] for x in rows))}")
    print(f"  site không vào được: {sum(1 for r in results if not r['alive'])} / {len(results)} | site bị loại vì domain xấu: {excluded}")
    print(f"  domain nhiều URL nhất: {per_dom.most_common(8)}")
    summary = {"file": str(out / name), "rows": len(rows), "by_group": dict(final_by_group),
               "domains_by_group": {g: len(v) for g, v in dom_by_group.items()}, "robots_blocked": blocked,
               "sites": [{k: r[k] for k in ("group", "source", "domain", "alive", "discovered", "sitemap_children", "portals", "note")}
                         | {"kept": len(r["urls"])} for r in results]}
    (out / name.replace(".csv", "_summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
