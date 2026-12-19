"""MITRE CAPEC (XML, schema capec-3) -> phishing-relevant attack-pattern documents."""
from __future__ import annotations

import io
import logging
import re
import zipfile

from lxml import etree

from ..schema import KBDocument, Section
from .base import PHISHING_RE, CollectContext, SourceReport, tags_for
from .extract import clean_text, parse_date

log = logging.getLogger(__name__)
LICENSE = ("CAPEC(TM) - (c) The MITRE Corporation. Used under the CAPEC Terms of Use with attribution: "
           "https://capec.mitre.org/about/termsofuse.html")
# Name-level vocabulary beyond PHISHING_RE; deliberately narrow (plain "spoof" also matches GPS,
# signature and hardware spoofing, which are irrelevant to phishing websites).
EXTRA_KEYWORDS = re.compile(r"squat|clickjack|iframe overlay|pretext|counterfeit (?:website|organization)|"
                            r"(?:content|identity|resource location|action|dns) spoof|principal spoof|"
                            r"credential prompt|fake (?:site|website|login)|browser in the middle", re.I)


def _local(tag) -> str:
    return etree.QName(tag).localname if isinstance(tag, str) else ""


def _text(el) -> str:
    """Flatten an element that may contain XHTML children, keeping paragraph/list breaks."""
    if el is None:
        return ""
    parts: list[str] = []

    def walk(node, depth=0):
        name = _local(node.tag)
        if name in ("p", "div", "li", "br", "tr") and parts and not parts[-1].endswith("\n"):
            parts.append("\n")
        if name == "li":
            parts.append("- ")
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child, depth + 1)
            if child.tail:
                parts.append(child.tail)
        if name in ("p", "div", "li", "tr"):
            parts.append("\n")

    walk(el)
    return clean_text("".join(parts))


def _children(el, ns, path: str):
    return el.findall(path, namespaces=ns) if el is not None else []


def parse_capec(xml_bytes: bytes, *, allowlist: list[int], keyword_filter: bool = True,
                raw_sha256: str = "") -> tuple[list[KBDocument], dict]:
    root = etree.fromstring(xml_bytes, parser=etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True))
    ns = {"c": root.nsmap.get(None) or "http://capec.mitre.org/capec-3"}
    version = root.get("Version", "")
    patterns = root.findall(".//c:Attack_Patterns/c:Attack_Pattern", namespaces=ns)
    stats = {"patterns_total": len(patterns), "allowlisted": 0, "keyword_matched": 0, "capec_version": version}
    docs: list[KBDocument] = []
    for ap in patterns:
        status = ap.get("Status", "")
        if status in ("Deprecated", "Obsolete"):
            continue
        cid = int(ap.get("ID"))
        name = ap.get("Name", "")
        description = _text(ap.find("c:Description", ns))
        allowed = cid in allowlist
        matched = keyword_filter and bool(PHISHING_RE.search(name) or EXTRA_KEYWORDS.search(name)
                                          or len({m.group(0).lower() for m in PHISHING_RE.finditer(description)}) >= 2)
        if not (allowed or matched):
            continue
        stats["allowlisted" if allowed else "keyword_matched"] += 1
        sections = [Section(heading="Description", text=description)]
        ext = _text(ap.find("c:Extended_Description", ns))
        if ext:
            sections.append(Section(heading="Extended Description", text=ext))
        steps = []
        for step in _children(ap, ns, "c:Execution_Flow/c:Attack_Step"):
            phase = _text(step.find("c:Phase", ns))
            desc = _text(step.find("c:Description", ns))
            techniques = [_text(t) for t in step.findall("c:Technique", ns)]
            line = f"- [{phase}] {desc}" if phase else f"- {desc}"
            if techniques:
                line += "\n  Techniques: " + "; ".join(t for t in techniques if t)
            steps.append(line)
        if steps:
            sections.append(Section(heading="Execution Flow", text="\n".join(steps)))
        prereq = [t for p in _children(ap, ns, "c:Prerequisites/c:Prerequisite")
                  if (t := _text(p)) and t.lower().strip(". ") not in ("none", "n/a")]
        if any(prereq):
            sections.append(Section(heading="Prerequisites", text="\n".join(f"- {p}" for p in prereq if p)))
        indicators = [_text(p) for p in _children(ap, ns, "c:Indicators/c:Indicator")]
        if any(indicators):
            sections.append(Section(heading="Indicators", text="\n".join(f"- {p}" for p in indicators if p)))
        consequences = []
        for cons in _children(ap, ns, "c:Consequences/c:Consequence"):
            scopes = ", ".join(_text(s) for s in cons.findall("c:Scope", ns))
            impacts = ", ".join(_text(s) for s in cons.findall("c:Impact", ns))
            note = _text(cons.find("c:Note", ns))
            consequences.append("- " + "; ".join(x for x in (f"Scope: {scopes}" if scopes else "",
                                                              f"Impact: {impacts}" if impacts else "", note) if x))
        if consequences:
            sections.append(Section(heading="Consequences", text="\n".join(consequences)))
        mitigations = [_text(m) for m in _children(ap, ns, "c:Mitigations/c:Mitigation")]
        if any(mitigations):
            sections.append(Section(heading="Mitigations", text="\n".join(f"- {m}" for m in mitigations if m)))
        examples = [_text(m) for m in _children(ap, ns, "c:Example_Instances/c:Example")]
        if any(examples):
            sections.append(Section(heading="Example Instances", text="\n\n".join(e for e in examples if e)))
        attack_ids = []
        for tm in _children(ap, ns, "c:Taxonomy_Mappings/c:Taxonomy_Mapping"):
            if tm.get("Taxonomy_Name") == "ATTACK":
                entry = _text(tm.find("c:Entry_ID", ns))
                if re.fullmatch(r"\d{4}(?:\.\d{3})?", entry):
                    attack_ids.append("T" + entry)
        related = [f"CAPEC-{r.get('CAPEC_ID')}" for r in _children(ap, ns, "c:Related_Attack_Patterns/c:Related_Attack_Pattern")]
        cwes = [f"CWE-{r.get('CWE_ID')}" for r in _children(ap, ns, "c:Related_Weaknesses/c:Related_Weakness")]
        history = ap.find("c:Content_History", ns)
        submitted = _text(history.find("c:Submission/c:Submission_Date", ns)) if history is not None else ""
        modifications = [_text(m) for m in _children(history, ns, "c:Modification/c:Modification_Date")] if history is not None else []
        likelihood = _text(ap.find("c:Likelihood_Of_Attack", ns))
        severity = _text(ap.find("c:Typical_Severity", ns))
        docs.append(KBDocument(
            doc_id=f"capec:{cid}", kb="cyber", source="capec",
            source_url=f"https://capec.mitre.org/data/definitions/{cid}.html",
            title=f"CAPEC-{cid}: {name}", sections=[s for s in sections if s.text],
            published=parse_date(submitted), modified=parse_date(max(modifications)) if modifications else None,
            content_type="application/xml", license=LICENSE, attack_ids=sorted(set(attack_ids)),
            capec_ids=[f"CAPEC-{cid}"], tags=tags_for(name + " " + description, ["capec"]), raw_sha256=raw_sha256,
            extra={"abstraction": ap.get("Abstraction", ""), "status": status, "likelihood": likelihood,
                   "severity": severity, "related_capec": related, "related_cwe": cwes, "capec_version": version,
                   "selected_by": "allowlist" if allowed else "keyword"},
        ))
    docs.sort(key=lambda d: int(d.doc_id.split(":")[1]))
    return docs, stats


def collect(ctx: CollectContext, cfg: dict) -> tuple[list[KBDocument], SourceReport]:
    report = SourceReport(source=cfg["name"], kb=cfg.get("kb", "cyber"), type=cfg["type"])
    result = ctx.try_fetch(report, cfg["name"], cfg["url"], suffix=".xml" if cfg["url"].endswith(".xml") else ".zip")
    if result is None:
        return [], report.finish([])
    data = result.read_bytes()
    if data[:2] == b"PK":                         # zip download variant
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".xml"))
            data = zf.read(name)
    docs, stats = parse_capec(data, allowlist=[int(x) for x in cfg.get("allowlist", [])],
                              keyword_filter=cfg.get("keyword_filter", True), raw_sha256=result.sha256)
    exclude = {int(x) for x in cfg.get("exclude", [])}
    if exclude:
        docs = [d for d in docs if int(d.doc_id.split(":")[1]) not in exclude]
    present = {int(d.doc_id.split(":")[1]) for d in docs}
    missing = [x for x in cfg.get("allowlist", []) if int(x) not in present]
    if missing:
        report.notes.append(f"allowlisted CAPEC IDs not found/active: {missing}")
    report.notes.append(f"CAPEC v{stats['capec_version']}: {stats['patterns_total']} patterns; "
                        f"{stats['allowlisted']} allowlisted + {stats['keyword_matched']} keyword-matched")
    if ctx.limit:
        docs = docs[: ctx.limit]
    return docs, report.finish(docs)
