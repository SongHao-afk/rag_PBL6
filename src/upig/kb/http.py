"""Polite, cached HTTP fetcher for knowledge-base collection.

Rules it enforces (do not weaken them):
* honest User-Agent (configurable contact), no browser impersonation;
* robots.txt is honoured; a disallowed or bot-protected (401/403/429) resource is recorded as
  ``blocked`` and never retried with other identities -- use the manual drop-in folder instead;
* per-host minimum interval, bounded retries for transient 5xx/timeouts, size cap;
* every response is cached under ``data/raw/<source>/`` with a provenance sidecar
  (URL, final URL, status, sha256, retrieval time) so the index can be rebuilt offline.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import urllib.robotparser
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

import requests

from .schema import utc_now

log = logging.getLogger(__name__)
TRANSIENT = {408, 500, 502, 503, 504}
BLOCKED = {401, 403, 429, 451}


class FetchBlocked(RuntimeError):
    """The site refused automated access (robots.txt or HTTP 401/403/429/451)."""


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int
    content_type: str
    sha256: str
    retrieved_at: str
    path: str                     # cached raw file
    from_cache: bool = False

    def read_bytes(self) -> bytes:
        return Path(self.path).read_bytes()

    def read_text(self, encoding: str = "utf-8") -> str:
        return self.read_bytes().decode(encoding, errors="replace")


class PoliteFetcher:
    def __init__(self, raw_dir: Path, user_agent: str, *, min_interval_s: float = 1.0,
                 timeout_s: float = 30.0, max_bytes: int = 120 * 1024 * 1024, retries: int = 2,
                 respect_robots: bool = True, session: requests.Session | None = None):
        self.raw_dir = Path(raw_dir)
        self.user_agent = user_agent
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self.max_bytes = max_bytes
        self.retries = retries
        self.respect_robots = respect_robots
        self.session = session or requests.Session()
        self.session.trust_env = False
        self.session.headers.update({"User-Agent": user_agent, "Accept-Language": "en-US,en;q=0.8"})
        self._last: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _key(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]

    def _paths(self, source: str, url: str, suffix: str) -> tuple[Path, Path]:
        folder = self.raw_dir / source
        key = self._key(url)
        return folder / f"{key}{suffix}", folder / f"{key}.meta.json"

    def _wait(self, host: str) -> None:
        with self._lock:
            delta = time.monotonic() - self._last.get(host, 0.0)
            if delta < self.min_interval_s:
                time.sleep(self.min_interval_s - delta)
            self._last[host] = time.monotonic()

    def allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            parser = urllib.robotparser.RobotFileParser()
            try:
                resp = self.session.get(origin + "/robots.txt", timeout=self.timeout_s)
                if resp.status_code == 200:
                    parser.parse(resp.text.splitlines())
                    self._robots[origin] = parser
                else:
                    self._robots[origin] = None       # no robots.txt -> allowed
            except requests.RequestException:
                self._robots[origin] = None
        parser = self._robots[origin]
        return True if parser is None else parser.can_fetch(self.user_agent, url)

    # ------------------------------------------------------------------ API
    def cached(self, source: str, url: str) -> FetchResult | None:
        folder = self.raw_dir / source
        meta = folder / f"{self._key(url)}.meta.json"
        if not meta.is_file():
            return None
        data = json.loads(meta.read_text(encoding="utf-8"))
        if not Path(data["path"]).is_file():
            return None
        data["from_cache"] = True
        return FetchResult(**data)

    def fetch(self, source: str, url: str, *, suffix: str = "", use_cache: bool = True,
              accept: str = "*/*") -> FetchResult:
        if use_cache and (hit := self.cached(source, url)):
            return hit
        if not self.allowed(url):
            raise FetchBlocked(f"robots.txt disallows {url}")
        host = urlsplit(url).netloc
        attempt = 0
        while True:
            self._wait(host)
            try:
                with self.session.get(url, timeout=self.timeout_s, stream=True,
                                      headers={"Accept": accept}, allow_redirects=True) as resp:
                    if resp.status_code in BLOCKED:
                        raise FetchBlocked(f"HTTP {resp.status_code} for {url}")
                    if resp.status_code in TRANSIENT and attempt < self.retries:
                        attempt += 1
                        time.sleep(2 ** attempt)
                        continue
                    resp.raise_for_status()
                    buf = bytearray()
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        buf.extend(chunk)
                        if len(buf) > self.max_bytes:
                            raise ValueError(f"Response larger than {self.max_bytes} bytes: {url}")
                    content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                    final_url = resp.url
                    status = resp.status_code
                break
            except (requests.Timeout, requests.ConnectionError):
                if attempt >= self.retries:
                    raise
                attempt += 1
                time.sleep(2 ** attempt)
        raw_path, meta_path = self._paths(source, url, suffix or _suffix_for(content_type))
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(bytes(buf))
        result = FetchResult(url=url, final_url=final_url, status=status, content_type=content_type,
                             sha256=hashlib.sha256(buf).hexdigest(), retrieved_at=utc_now(),
                             path=str(raw_path))
        meta_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        return result


def _suffix_for(content_type: str) -> str:
    return {
        "application/json": ".json", "application/xml": ".xml", "text/xml": ".xml",
        "application/pdf": ".pdf", "text/markdown": ".md", "text/plain": ".txt",
        "application/rss+xml": ".xml", "application/atom+xml": ".xml", "application/zip": ".zip",
    }.get(content_type, ".html")
