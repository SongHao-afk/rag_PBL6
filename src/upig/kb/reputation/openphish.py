"""OpenPhish Community feed (plain text, one URL per line, refreshed by OpenPhish).

https://openphish.com/feed.txt currently redirects to the public GitHub mirror. The community feed
carries no per-URL timestamps, so first/last_seen are the times this snapshot was retrieved.
"""
from __future__ import annotations

import logging

from .schema import ReputationEntry
from .store import make_entry

log = logging.getLogger(__name__)
SOURCE = "openphish"
FEED_URL = "https://openphish.com/feed.txt"


def parse_feed(text: str, *, retrieved_at: str, reference_url: str = FEED_URL) -> tuple[list[ReputationEntry], int]:
    """Return (entries, invalid_line_count)."""
    entries, invalid, seen = [], 0, set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not line.lower().startswith(("http://", "https://")):
            invalid += 1
            continue
        try:
            entry = make_entry(line, SOURCE, label="phishing", first_seen=retrieved_at, last_seen=retrieved_at,
                               reference_url=reference_url)
        except ValueError:
            invalid += 1
            continue
        if entry.url_norm not in seen:
            seen.add(entry.url_norm)
            entries.append(entry)
    return entries, invalid


def fetch_entries(ctx, url: str = FEED_URL) -> tuple[list[ReputationEntry], dict]:
    """``ctx`` is a ``CollectContext``; the feed is re-downloaded unless running offline."""
    result = ctx.fetch(SOURCE, url, suffix=".txt", refresh=True)
    entries, invalid = parse_feed(result.read_text(), retrieved_at=result.retrieved_at)
    return entries, {"url": url, "final_url": result.final_url, "from_cache": result.from_cache,
                     "retrieved_at": result.retrieved_at, "sha256": result.sha256, "invalid_lines": invalid}
