# SYNTHETIC TEST FIXTURES — TEST-ONLY, NOT REAL DATA

Every file in this folder was hand-written for the offline unit tests in `tests/unit/kb/`.
They imitate the *structure* of the real sources (STIX 2.1 bundle, CAPEC XML schema 3, OWASP
Markdown, RSS 2.0, APWG index page, NIST CSRC glossary page) but their content is invented and
shortened. They are never loaded by the production collectors and must not be indexed.
