"""MITRE ATT&CK (Enterprise, STIX 2.1) -> phishing-relevant technique documents.

Detection text: ATT&CK <= v17 stored it on the technique (``x_mitre_detection``); v18+ moved it
to ``x-mitre-detection-strategy`` objects (linked by ``detects`` relationships) that reference
``x-mitre-analytic`` objects. Both layouts are supported.
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict

from ..schema import KBDocument, Section
from .base import PHISHING_RE, CollectContext, SourceReport, tags_for
from .extract import parse_date, strip_attack_citations

log = logging.getLogger(__name__)
LICENSE = ("MITRE ATT&CK(R) - (c) The MITRE Corporation. Reproduced and adapted under the ATT&CK "
           "Terms of Use with attribution: https://attack.mitre.org/resources/legal-and-branding/terms-of-use/")


def _external_id(obj: dict) -> tuple[str, str]:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"], ref.get("url", "")
    return "", ""


def _active(obj: dict) -> bool:
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


def _in_allowlist(tid: str, allow: list[str]) -> bool:
    for item in allow:
        if item.endswith("*"):
            base = item[:-1]
            if tid == base or tid.startswith(base + "."):
                return True
        elif tid == item:
            return True
    return False


def keyword_score(name: str, description: str) -> int:
    """Name match counts 3; each distinct phishing keyword occurring in the description counts 1.

    A single passing mention ("information may be gathered via phishing") is common across
    reconnaissance techniques, so requiring several distinct hits keeps the KB focused.
    """
    hits = {m.group(0).lower() for m in PHISHING_RE.finditer(strip_attack_citations(description))}
    return (3 if PHISHING_RE.search(name) else 0) + len(hits)


def parse_bundle(bundle: dict, *, allowlist: list[str], keyword_filter: bool = True,
                 min_keyword_score: int = 3, max_analytics: int = 8,
                 raw_sha256: str = "") -> tuple[list[KBDocument], dict]:
    objects = bundle.get("objects", [])
    by_id = {o["id"]: o for o in objects if "id" in o}
    version = next((o.get("x_mitre_version", "") for o in objects if o.get("type") == "x-mitre-collection"), "")
    techniques = {o["id"]: o for o in objects if o.get("type") == "attack-pattern" and _active(o)}
    mitigations = defaultdict(list)
    detections = defaultdict(list)
    for rel in objects:
        if rel.get("type") != "relationship" or not _active(rel):
            continue
        kind, src, dst = rel.get("relationship_type"), rel.get("source_ref"), rel.get("target_ref")
        if dst not in techniques:
            continue
        if kind == "mitigates" and src in by_id and _active(by_id[src]):
            mitigations[dst].append((by_id[src], rel.get("description", "")))
        elif kind == "detects" and src in by_id and _active(by_id[src]):
            detections[dst].append(by_id[src])
    names = {}
    for o in techniques.values():
        tid, _ = _external_id(o)
        if tid:
            names[tid] = o.get("name", "")

    docs: list[KBDocument] = []
    stats = {"techniques_total": len(techniques), "allowlisted": 0, "keyword_matched": 0, "attack_version": version}
    for stix_id, tech in techniques.items():
        tid, url = _external_id(tech)
        if not tid:
            continue
        name = tech.get("name", "")
        description = tech.get("description", "")
        allowed = _in_allowlist(tid, allowlist)
        matched = bool(keyword_filter and keyword_score(name, description) >= min_keyword_score)
        if not (allowed or matched):
            continue
        stats["allowlisted" if allowed else "keyword_matched"] += 1
        parent = names.get(tid.split(".")[0], "") if "." in tid else ""
        title = f"{tid}: {parent + ': ' if parent else ''}{name}"
        sections = [Section(heading="Description", text=strip_attack_citations(description))]
        detect_parts = []
        if tech.get("x_mitre_detection"):
            detect_parts.append(strip_attack_citations(tech["x_mitre_detection"]))
        for strategy in detections.get(stix_id, []):
            detect_parts.append(f"Detection strategy: {strategy.get('name', '')}")
            seen = set()
            for ref in strategy.get("x_mitre_analytic_refs", [])[:max_analytics]:
                analytic = by_id.get(ref)
                if not analytic:
                    continue
                text = strip_attack_citations(analytic.get("description", ""))
                if text and text not in seen:
                    seen.add(text)
                    platforms = ", ".join(analytic.get("x_mitre_platforms", []))
                    detect_parts.append(f"- ({platforms}) {text}" if platforms else f"- {text}")
        if detect_parts:
            sections.append(Section(heading="Detection", text="\n".join(detect_parts)))
        mit_lines = []
        for coa, rel_desc in sorted(mitigations.get(stix_id, []), key=lambda x: x[0].get("name", "")):
            mid, _ = _external_id(coa)
            detail = strip_attack_citations(rel_desc) or strip_attack_citations(coa.get("description", ""))
            mit_lines.append(f"- {mid} {coa.get('name', '')}: {detail}".strip())
        if mit_lines:
            sections.append(Section(heading="Mitigations", text="\n".join(mit_lines)))
        tactics = [p["phase_name"] for p in tech.get("kill_chain_phases", []) if p.get("kill_chain_name") == "mitre-attack"]
        text_all = name + " " + description
        docs.append(KBDocument(
            doc_id=f"attack:{tid}", kb="cyber", source="mitre_attack", source_url=url or f"https://attack.mitre.org/techniques/{tid.replace('.', '/')}",
            title=title, sections=[s for s in sections if s.text], published=parse_date(tech.get("created")),
            modified=parse_date(tech.get("modified")), content_type="application/json", license=LICENSE,
            attack_ids=[tid] + ([tid.split(".")[0]] if "." in tid else []),
            tags=tags_for(text_all, ["mitre_attack"] + tactics), raw_sha256=raw_sha256,
            extra={"tactics": tactics, "platforms": tech.get("x_mitre_platforms", []),
                   "is_subtechnique": bool(tech.get("x_mitre_is_subtechnique")), "stix_id": stix_id,
                   "attack_version": version, "selected_by": "allowlist" if allowed else "keyword"},
        ))
    docs.sort(key=lambda d: [int(x) for x in re.findall(r"\d+", d.doc_id)])
    return docs, stats


def collect(ctx: CollectContext, cfg: dict) -> tuple[list[KBDocument], SourceReport]:
    report = SourceReport(source=cfg["name"], kb=cfg.get("kb", "cyber"), type=cfg["type"])
    result = ctx.try_fetch(report, cfg["name"], cfg["url"], suffix=".json")
    if result is None:
        return [], report.finish([])
    bundle = json.loads(result.read_bytes())
    docs, stats = parse_bundle(bundle, allowlist=cfg.get("allowlist", []),
                               keyword_filter=cfg.get("keyword_filter", True),
                               min_keyword_score=int(cfg.get("min_keyword_score", 3)),
                               raw_sha256=result.sha256)
    present = {d.doc_id.split(":", 1)[1] for d in docs}
    missing = [t for t in cfg.get("allowlist", []) if not t.endswith("*") and t not in present]
    if missing:
        report.notes.append(f"allowlisted IDs not found/active in bundle: {missing}")
    report.notes.append(f"ATT&CK v{stats['attack_version']}: {stats['techniques_total']} active techniques; "
                        f"{stats['allowlisted']} allowlisted + {stats['keyword_matched']} keyword-matched")
    if ctx.limit:
        docs = docs[: ctx.limit]
    return docs, report.finish(docs)
