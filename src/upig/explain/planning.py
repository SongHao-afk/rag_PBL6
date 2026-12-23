"""Turn the backend's fixed question for each sign into searches about THIS page.

Two pages with the same signs used to send the same questions and got the same quotes. Each question now keeps its
topic (the backend's fixed text) and gains what the scan measured for that sign: the vocabulary found in its parts
(one-time password, banking, Zalo, a brand from the local catalogue) and its own measurements (password fields, a form
that posts to another host). The plain question is searched too, so a page with nothing specific still gets the same
quote as before. The LLM may rewrite the specific search in fluent English; a rewrite that drops the topic or the
page's details is refused and the search is composed from the evidence instead.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from upig.explain.context import (ADVICE_RELATED, ADVICE_VI, FEATURES, GOALS_VI, RELATED, SIGN_TEXT, SIGNS, TERMS_VI,
                                  TOPICS, Scan)
from upig.llm.ollama import OllamaError

ADVICE = "A1"
MAX_DETAILS = 6


@dataclass
class Search:
    targets: list[str]
    evidence: list[str]
    query: str
    method: str      # "goal" (backend's fixed question), "llm" or "evidence" (this page), "vi" (the question in
                     # Vietnamese, for the Vietnamese guides), "manual" (no scan)
    focus: str       # what the reranker compares sentences with


def keywords(text: str) -> set[str]:
    return {w[:-1] if w.endswith("s") and not w.endswith(("ss", "https", "is")) else w
            for w in re.findall(r"[a-z]{3,}", text.lower())} - {
        "the", "and", "for", "you", "your", "with", "that", "from", "are", "this", "how", "what", "when",
        "website", "information", "before", "personal", "field", "url", "form",
    }


def sign_of(scan: Scan | None, key: str, goal: str, code: str | None) -> str | None:
    """The sign a question is about: sent by the backend, else guessed from the question's words (older backends)."""
    if key == ADVICE:
        return ADVICE
    if code in SIGNS:
        return code
    if scan is None:        # manual questions: no guess, no topic filter (the old behaviour)
        return None
    present = [c for c in TOPICS if c in scan.facts]
    hits = max(((len(re.findall(TOPICS[c], goal, re.I)), c) for c in present), default=(0, None))
    return hits[1] if hits[0] else None


def _ranked(scan: Scan, goal: str) -> list[str]:
    """Fallback when the sign is unknown: measurements and signs that share words with the question."""
    words = keywords(goal)

    def rank(key):
        sign = scan.signals["signs"].get(key, {})
        return (len(words & keywords(scan.facts[key])), sign.get("used", False),
                key not in ("len_host", "has_https"), abs(sign.get("effect") or scan.signals["ig"].get(key, 0)))

    return sorted(scan.facts, key=rank, reverse=True)[:3]


def evidence_for(scan: Scan, code: str | None, goal: str) -> list[str]:
    if code == ADVICE:
        keys = [k for k in ADVICE_RELATED if k in scan.facts]
    elif code in scan.facts:
        keys = [code, *(k for k in RELATED.get(code, ()) if k in scan.facts)]
    else:
        keys = _ranked(scan, goal)
    return [k for k in keys if not (k == "has_https" and scan.values.get(k, 0) > 0)][:4]


def site_terms(scan: Scan, keys: list[str]) -> list[str]:
    return list(dict.fromkeys(t for k in keys for t in scan.terms.get(k, [])))


def details(scan: Scan, keys: list[str], code: str | None) -> list[str]:
    """English details of this page for one question: vocabulary first, then measurements."""
    out = site_terms(scan, keys)
    for k in keys:
        if k in SIGNS and k != code and not scan.terms.get(k):
            out.append(SIGN_TEXT[k])
        elif k in FEATURES:
            out.append(scan.facts[k])
    return list(dict.fromkeys(out))[:MAX_DETAILS]


def _rewrite(goals: dict[str, str], asks: dict[str, list[str]], must: dict[str, list[str]], llm,
             notes: list[str]) -> dict[str, str]:
    """One fluent query per question. Refused unless it keeps the topic and every word seen on this page.

    Off by default (EXPLAIN_REWRITE_QUERIES): on three test pages the 3B model turned "Zalo, account verification"
    into "Scammers WhatsApp account verification guide", and the composed query was as good for retrieval."""
    if not asks or llm is None:
        return {}
    prompt = """Rewrite each goal as ONE English search query (8-20 words) for consumer and security guidance documents.
Keep the goal's topic and add the page details that fit it, in plain words such guides use.
Only use the listed details. No numbers, web addresses, internal keys or new topics. Return JSON only."""
    data = {k: {"goal": goals[k], "page details": [re.sub(r"^\d+ ", "", d) for d in v]} for k, v in asks.items()}
    schema = {"type": "object", "required": list(asks), "properties": {
        k: {"type": "object", "required": ["query"], "properties": {"query": {"type": "string", "maxLength": 200}}}
        for k in asks}}
    try:
        result = llm.chat([{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps(data)}],
                          format=schema, temperature=0.0, num_ctx=4096, num_predict=60 * len(asks) + 40)
        rows = json.loads(result.content)
    except (OllamaError, ValueError, AttributeError, TypeError):
        rows = {}
    out = {}
    for k in asks:
        row = rows.get(k) if isinstance(rows, dict) else None
        text = row.get("query") if isinstance(row, dict) else None
        if not isinstance(text, str):
            continue
        text = re.sub(r"^(?:MITRE(?: ATT&CK)?|OWASP|NIST)[: -]+", "", " ".join(text.split()), flags=re.I)
        words = keywords(text)
        if (not 20 <= len(text) <= 200 or re.search(r"https?://|www\.|[@<>_\d]", text)
                or text.casefold() == goals[k].casefold()
                or not words & keywords(goals[k]) or not words & keywords(" ".join(data[k]["page details"]))
                or any(t.split(" (")[0].split()[0].casefold() not in text.casefold() for t in must.get(k, [])[:3])):
            continue
        out[k] = text
    if len(out) < len(asks):
        notes.append("Một số truy vấn được ghép trực tiếp từ bằng chứng vì mô hình không viết lại được.")
    return out


def plan(scan: Scan, goals: dict[str, str], codes: dict[str, str | None], llm, notes: list[str]) -> list[Search]:
    """Per question: the plain question, plus one search about this page when the scan says something about it."""
    rows = {}
    for key, goal in goals.items():
        code = codes.get(key)
        keys = evidence_for(scan, code, goal)
        rows[key] = (keys, details(scan, keys, code))
    rewritten = _rewrite(goals, {k: d for k, (_, d) in rows.items() if d},
                         {k: site_terms(scan, keys) for k, (keys, _) in rows.items()}, llm, notes)
    searches = []
    for key, goal in goals.items():
        keys, found = rows[key]
        terms = site_terms(scan, keys)
        focus = f"{goal} ({', '.join(terms)})" if terms else goal
        if key in rewritten:
            searches.append(Search([key], keys, rewritten[key], "llm", focus))
        elif found:
            searches.append(Search([key], keys, f"{goal} — {', '.join(found)}", "evidence", focus))
        searches.append(Search([key], keys, goal, "goal", focus))
        code = codes.get(key)
        vi = ADVICE_VI.get(scan.label) if code == ADVICE else GOALS_VI.get(code or "")
        if vi:
            words = list(dict.fromkeys(TERMS_VI.get(t) or t.split(" (")[0] for t in terms))
            searches.append(Search([key], keys, vi, "vi", f"{vi} ({', '.join(words)})" if words else vi))
    return searches
