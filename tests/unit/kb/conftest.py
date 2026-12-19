"""Offline fixtures for KB collector / reputation tests (no network is ever touched).

All fixture content under ``fixtures/`` is SYNTHETIC and test-only (see fixtures/README.md).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

import pytest

from upig.config import Settings
from upig.kb.http import FetchBlocked, FetchResult
from upig.kb.sources.base import CollectContext

FIXTURES = Path(__file__).parent / "fixtures"


def make_pdf(pages: list[str], *, title: str = "Synthetic Test PDF", created: str = "D:20250115000000Z") -> bytes:
    """Minimal valid PDF (Helvetica text, one content stream per page) for parser tests."""
    n = len(pages)
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(n))}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        lines, y = [], 750
        for line in text.split("\n"):
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            lines.append(f"BT /F1 11 Tf 72 {y} Td ({esc}) Tj ET")
            y -= 14
        stream = "\n".join(lines).encode()
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode())
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(f"<< /Title ({title}) /CreationDate ({created}) >>".encode())
    info_ref = len(objs)
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info {info_ref} 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


class FakeFetcher:
    """Stands in for PoliteFetcher: serves registered bodies, records requests, raises FetchBlocked."""

    def __init__(self, root: Path):
        self.root = root
        self.routes: dict[str, tuple[bytes, str]] = {}
        self.blocked: set[str] = set()
        self.requests: list[str] = []
        self._cache: dict[tuple[str, str], FetchResult] = {}

    def add(self, url: str, body: bytes | str, content_type: str = "text/html") -> None:
        self.routes[url] = (body.encode() if isinstance(body, str) else body, content_type)

    def add_file(self, url: str, name: str, content_type: str = "text/html") -> None:
        self.add(url, (FIXTURES / name).read_bytes(), content_type)

    def cached(self, source: str, url: str) -> FetchResult | None:
        return self._cache.get((source, url))

    def fetch(self, source: str, url: str, *, suffix: str = "", use_cache: bool = True, accept: str = "*/*") -> FetchResult:
        if use_cache and (hit := self.cached(source, url)):
            return hit
        self.requests.append(url)
        if url in self.blocked:
            raise FetchBlocked(f"HTTP 403 for {url}")
        if url not in self.routes:
            raise RuntimeError(f"404 Client Error: Not Found for url: {url}")
        body, ctype = self.routes[url]
        digest = hashlib.sha256(url.encode()).hexdigest()[:24]
        path = self.root / source / f"{digest}{suffix or '.bin'}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        result = FetchResult(url=url, final_url=url, status=200, content_type=ctype,
                             sha256=hashlib.sha256(body).hexdigest(), retrieved_at="2025-06-01T00:00:00+00:00",
                             path=str(path))
        self._cache[(source, url)] = dataclasses.replace(result, from_cache=True)
        return result


@pytest.fixture
def tmp_path(request, tmp_path_factory):
    """pytest's tmp_path, with a fallback when the default temp root is not accessible
    (seen in sandboxed Windows sessions where pytest-of-<user> is unreadable)."""
    name = re.sub(r"\W", "_", request.node.name)[:30]
    fallback = False
    try:
        path = tmp_path_factory.mktemp(name, numbered=True)
    except PermissionError:
        path, fallback = Path(tempfile.mkdtemp(prefix=f"upig-kb-{name}-")), True
    yield path
    if fallback:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def fake_fetcher(tmp_path) -> FakeFetcher:
    return FakeFetcher(tmp_path / "raw")


@pytest.fixture
def ctx(fake_fetcher) -> CollectContext:
    return CollectContext(fetcher=fake_fetcher)


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings pointing every path into tmp_path; external services disabled."""
    base = Settings.from_env()
    return dataclasses.replace(base, data_dir=tmp_path / "data", configs_dir=tmp_path / "configs",
                               reputation_db_path=tmp_path / "data" / "reputation" / "rep.sqlite",
                               phishtank_app_key="", virustotal_api_key="", virustotal_enabled=False)


@pytest.fixture
def attack_bundle() -> dict:
    return json.loads((FIXTURES / "attack_bundle.json").read_text(encoding="utf-8"))
