"""Build KB1 (cyber), KB3 (CTI) and the URL-reputation store from official sources.

    python scripts/build_kb.py all
    python scripts/build_kb.py cyber --sources mitre_attack,capec
    python scripts/build_kb.py cti --offline           # re-parse cached raw files only
    python scripts/build_kb.py reputation

Downloads are polite (robots.txt, rate limit, honest User-Agent) and cached under data/raw/.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from upig.config import Settings  # noqa: E402
from upig.kb import collect  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", choices=["cyber", "cti", "reputation", "all"])
    ap.add_argument("--offline", action="store_true", help="use cached raw files only (no network)")
    ap.add_argument("--refresh", action="store_true", help="re-download even if cached")
    ap.add_argument("--sources", default="", help="comma-separated source names (see configs/sources.yaml)")
    ap.add_argument("--limit", type=int, default=None, help="max documents per source (debugging)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    sources = [s.strip() for s in args.sources.split(",") if s.strip()] or None
    exit_code = 0
    kbs = ["cyber", "cti"] if args.target == "all" else [args.target] if args.target in ("cyber", "cti") else []
    for kb in kbs:
        reports = collect.build_kb(settings, kb, offline=args.offline, sources=sources, limit=args.limit,
                                   refresh=args.refresh)
        print(f"\n== {kb} ==")
        print(f"{'source':28} {'fetched':>7} {'kept':>5} {'sections':>8} {'skipped':>7} {'blocked':>7} {'errors':>6}")
        for name, r in reports.items():
            print(f"{name:28} {r['fetched']:>7} {r['kept']:>5} {r['sections']:>8} {r['skipped']:>7} "
                  f"{len(r['blocked']):>7} {len(r['errors']):>6}")
            if r["errors"] and not r["kept"]:
                exit_code = 1
        print(f"total documents in {kb}: {len(collect.load_documents(settings, kb))}")
    if args.target in ("reputation", "all") and not sources:
        rep = collect.build_reputation(settings, offline=args.offline)
        print("\n== reputation ==")
        print(json.dumps({k: v for k, v in rep.items() if k != "stats"}, indent=2, default=str))
        print(json.dumps({k: rep["stats"][k] for k in ("entries", "by_source", "distinct_hosts")}, indent=2))
    print(f"\nreport: {collect.report_path(settings)}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
