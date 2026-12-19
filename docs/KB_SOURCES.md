# Knowledge-base sources (KB1 cyber, KB3 CTI) and URL reputation

All production KB content comes from the official publishers listed here. Nothing is synthesized.
Test fixtures under `tests/unit/kb/fixtures/` are synthetic and never indexed.

```
python scripts/build_kb.py all                      # cyber + cti + reputation
python scripts/build_kb.py cyber --sources capec    # one source
python scripts/build_kb.py cti --offline            # re-parse cached raw files, no network
python scripts/build_kb.py reputation               # refresh OpenPhish (and PhishTank if keyed)
```

| Output | Path |
|---|---|
| Raw downloads (+ `.meta.json` provenance: URL, final URL, status, sha256, time) | `data/raw/<source>/` |
| Processed documents, one `KBDocument` per line | `data/processed/<kb>/<source>.jsonl` |
| Run report (fetched / kept / skipped / blocked / errors / notes per source) | `data/processed/collection_report.json` |
| Reputation store (SQLite) | `data/reputation/reputation.sqlite` (`REPUTATION_DB_PATH`) |

The indexer reads documents with `upig.kb.collect.load_documents(settings, "cyber" | "cti")`.
Configuration lives in `configs/sources.yaml`.

## Collection rules

* **Honest client.** Every request carries `UPIG_HTTP_USER_AGENT` (+ optional `UPIG_HTTP_CONTACT`).
  The builder never impersonates a browser, never uses a headless browser or proxy to get past a
  refusal, and honours `robots.txt`.
* **Polite.** At least `UPIG_HTTP_MIN_INTERVAL_S` (default 1 s) between requests to one host;
  transient 5xx retried twice; HTTP 401/403/429/451 or a robots disallow is recorded as **blocked**
  and not retried.
* **Cached.** Raw files are cached; `--offline` rebuilds from the cache only, `--refresh` forces a
  re-download. Feeds/indices are always re-downloaded online (falling back to the cached copy on a
  network error).
* **Independent.** A failing source is reported and the others continue; a source that yields no
  documents keeps its previous output file.
* **Provenance.** Each document carries `source_url`, `title`, `published`/`modified` (when the
  publisher provides them), `retrieved_at`, `raw_sha256` and a `license` note.

## KB1 — cybersecurity knowledge (`kb = "cyber"`)

| Source (`name`) | Origin | Selection | Document granularity |
|---|---|---|---|
| `mitre_attack` | MITRE ATT&CK Enterprise STIX 2.1 bundle (`mitre-attack/attack-stix-data` on GitHub) | curated allowlist (phishing, phishing-for-information, domain/infra acquisition, web-portal capture, AiTM, session-cookie theft, MFA interception, masquerading, social engineering...) + keyword score ≥ 3; revoked/deprecated objects skipped | one technique: *Description*, *Detection* (ATT&CK v18+ detection strategies → analytics, or legacy `x_mitre_detection`), *Mitigations* (`mitigates` relationship text + mitigation name) |
| `capec` | `https://capec.mitre.org/data/xml/capec_latest.xml` (schema capec-3, parsed without entity resolution) | allowlist (98 Phishing, 163 Spear Phishing, 164 Mobile Phishing, 89 Pharming, 630/631/632 squatting & homographs, 543 Counterfeit Websites, 103 Clickjacking, 222 iFrame Overlay, 701 BiTM, ...) + phishing/spoofing name keywords; Deprecated/Obsolete skipped | one pattern: Description, Extended Description, Execution Flow, Prerequisites, Indicators, Consequences, Mitigations, Example Instances; ATT&CK IDs from `Taxonomy_Mappings` |
| `owasp` | OWASP Cheat Sheet Series Markdown (`OWASP/CheatSheetSeries`), linked to `cheatsheetseries.owasp.org` | configured list (authentication, MFA, credential stuffing, forgot password, session management, unvalidated redirects, clickjacking, CSP, HTML5, HSTS, TLS, third-party JS, CSRF, browser extensions, OAuth2, abuse cases) | one cheat sheet, sections = headings (H2/H3 path) |
| `nist` | NIST SP 800-63B-4 HTML edition; CSRC glossary terms; NIST TN 2276 *Phish Scale* PDF (SP 800-177r1 configured, disabled) | configured | 800-63B: one document per chapter (anchored URL); glossary: one per term; PDFs: one section per page with `page_start/page_end` |
| `cisa` | **blocked** — see below | manual drop-in | per file |

## KB3 — cyber threat intelligence (`kb = "cti"`)

| Source | Origin | Selection |
|---|---|---|
| `unit42` | Unit 42 RSS: `/tag/phishing/feed/` (publisher's phishing tag, trusted) + main feed (keyword score ≥ 3), WordPress `?paged=` for older items | article pages fetched (robots respected), heading-structured |
| `microsoft_security_blog` | Microsoft Security Blog RSS: `/tag/phishing/feed/` + main feed | full text from `content:encoded`; marketing titles excluded (`exclude_title`) |
| `google_threat_intelligence` | `cloudblog.withgoogle.com/topics/threat-intelligence/rss/` (the `cloud.google.com/.../rss/` URL now returns an HTML page) | keyword score ≥ 4 |
| `cti_seeds` | individually verified article URLs (Microsoft AiTM 2022, DEV-1101 2023) | curated |
| `apwg` | `https://apwg.org/trendsreports/` → latest 3 `docs.apwg.org/reports/apwg_trends_report_*.pdf` | one document per report, one section per page |
| `cisa_advisories` | manual drop-in | — |

Vendor blog and APWG text is copyrighted by the publisher; it is cached for non-commercial research
retrieval, always cited with a link to the original, and should not be redistributed in bulk.

## Sources that refuse automated clients: CISA

`www.cisa.gov` answers this client with **HTTP 403**. We do **not** work around it (no browser
User-Agent, no headless browser, no proxy). Each run makes one honest probe so the report shows
the current status (`blocked`), then loads any manually saved documents:

1. Open the page in your own browser and save it (HTML "Webpage, HTML only", or the PDF).
2. Put the file in `data/manual/cisa/` (KB1) or `data/manual/cisa_advisories/` (KB3).
3. Describe it in `manifest.yaml` in the same folder:

```yaml
documents:
  - file: phishing-guidance-stopping-the-attack-cycle.pdf
    source_url: https://www.cisa.gov/resources-tools/resources/phishing-guidance-stopping-attack-cycle-phase-one
    title: "Phishing Guidance: Stopping the Attack Cycle at Phase One"
    published: 2023-10-18
    kb: cyber
    tags: [cisa, guidance, phishing]
  - file: avoiding-social-engineering-and-phishing-attacks.html
    source_url: https://www.cisa.gov/news-events/news/avoiding-social-engineering-and-phishing-attacks
    title: "Avoiding Social Engineering and Phishing Attacks"
    kb: cyber
    tags: [cisa, awareness]
```

Pages worth adding: *Phishing Guidance: Stopping the Attack Cycle at Phase One* (CISA/NSA/FBI/MS-ISAC),
*Avoiding Social Engineering and Phishing Attacks*, *Recognize and Report Phishing* (Secure Our World),
and CISA/FBI joint advisories on phishing-led intrusions for KB3. Verify each `source_url` in your
browser; files must sit directly in the folder (paths outside it are rejected).

## URL reputation (not a RAG source)

Feed listings are facts, so they live in a SQLite store and are looked up exactly:

* `ReputationStore(path).lookup(url)` — levels, most specific first: **url** (normalized: lowercase
  scheme/host, IDNA host, no fragment, no default port, path+query kept) → **host** →
  **registered_domain** (Public Suffix List *with private suffixes*, bundled snapshot, no network:
  `a.blogspot.com` ≠ `b.blogspot.com`, `x.github.io` ≠ `y.github.io`). A bare public suffix or an
  IP address never produces a domain-level match.
* Multi-tenant platforms (Google Docs/Forms/Sites, GCS/S3 buckets, OneDrive/SharePoint, Dropbox,
  GitHub, URL shorteners, site builders, ...; `store.SHARED_PLATFORMS`) are matched at the exact-URL
  level only, because a listed page there says nothing about its neighbours.
* `ReputationService(settings).lookup(url)` = local store + optional VirusTotal.

| Feed | Status |
|---|---|
| OpenPhish Community (`openphish.com/feed.txt` → GitHub mirror) | ingested each run; snapshot semantics (previous rows replaced); no per-URL timestamps, so first/last seen = retrieval time |
| PhishTank `online-valid.json` | only when `PHISHTANK_APP_KEY` is set (the key is never written to disk/metadata) |
| VirusTotal API v3 (read existing URL reports only) | off unless `VIRUSTOTAL_ENABLED=true` **and** `VIRUSTOTAL_API_KEY`; it sends the queried URL to a third party, and every result that used it says so in `notes` |
