"""Build KB2 (brand knowledge base) from Wikidata.

    python scripts/build_brand_kb.py                      # resolve seeds online, cache raw responses
    python scripts/build_brand_kb.py --offline            # rebuild only from data/raw/wikidata/
    python scripts/build_brand_kb.py --only paypal,shopee # restrict to some seed ids (others kept)
    python scripts/build_brand_kb.py --download-logos     # opt-in: cache P154 logos for local ORB matching

Writes data/brand/brands.sqlite (settings.brand_db_path), data/brand/brands.jsonl (inspection copy),
data/brand/build_report.json and appends resolution decisions to data/brand/resolution_log.jsonl.
Set KB_HTTP_CONTACT to add a contact to the User-Agent (Wikimedia User-Agent policy).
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
from upig.kb.brand.repository import BrandRepository  # noqa: E402
from upig.kb.brand.wikidata import BrandCollector, download_logos, load_seeds  # noqa: E402
from upig.kb.schema import utc_now  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default=None, help="seed YAML (default configs/brands_seed.yaml)")
    ap.add_argument("--offline", action="store_true", help="use cached Wikidata responses only")
    ap.add_argument("--only", default="", help="comma-separated seed ids to (re)collect; other brands are kept")
    ap.add_argument("--download-logos", action="store_true",
                    help="opt-in: download P154 logos (trademarks; local verification use only)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")

    settings = Settings.from_env()
    seeds = load_seeds(args.seeds or Path(settings.configs_dir) / "brands_seed.yaml")
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    if only:
        unknown = only - {s.id for s in seeds}
        if unknown:
            ap.error(f"unknown seed ids: {sorted(unknown)}")
        seeds = [s for s in seeds if s.id in only]

    collector = BrandCollector(settings, offline=args.offline)
    with collector.log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"logged_at": utc_now(), "method": "build_start", "offline": args.offline,
                             "only": sorted(only)}) + "\n")
    brands, report = collector.collect(seeds)

    repo = BrandRepository(settings.brand_db_path)
    if only:
        for brand in brands:
            repo.upsert(brand)
    else:
        repo.replace_all(brands)
    repo.set_meta("seed_file", str(args.seeds or "configs/brands_seed.yaml"))
    all_brands = repo.all_brands()
    out_dir = Path(settings.brand_db_path).parent
    with (out_dir / "brands.jsonl").open("w", encoding="utf-8") as fh:
        for b in all_brands:
            fh.write(b.model_dump_json() + "\n")

    if args.download_logos:
        report["logos"] = download_logos(settings, brands)

    stats = repo.stats()
    report.update({
        "built_at": utc_now(), "offline": args.offline, "only": sorted(only), "db": str(settings.brand_db_path),
        "stats": stats,
        "brands_without_domains": [b.brand_id for b in all_brands if not b.official_domains],
    })
    (out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("seeded", "resolved", "unresolved", "stats", "brands_without_domains")},
                     ensure_ascii=False, indent=2))
    if report.get("shared_domains"):
        print("WARNING domains claimed by several brands:", json.dumps(report["shared_domains"], ensure_ascii=False))
    if report.get("errors"):
        print("errors:", json.dumps(report["errors"], ensure_ascii=False)[:2000])
    repo.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
