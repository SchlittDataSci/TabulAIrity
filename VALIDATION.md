# Validation — 1.4.1.dev11

**Source: 471 passed, 11 skipped (76.68 seconds).**
**Fresh installed wheel: 471 passed, 11 skipped (78.38 seconds).**
The 11 skips comprise nine optional PostgreSQL cases and two browser cases.
The installed console entry point also passed its `--help` smoke check.

Fresh source and installed-wheel results are recorded in `validation/` in the
complete release archive. The suite covers cache/robots policies, preserved
OSIN interfaces, pruning, optional language joins, nested inputs, concurrency,
routing, Workbench assets, atoms, exports and spawned workers. Tests use Python
3.12 and deterministic model responses, including local HTTP transport.

Native PostgreSQL tests are optional and require an explicitly selected
disposable DSN or PGlite engine. Browser tests require BROWSER_EXECUTABLE.
Without those settings, the corresponding checks skip; no native PostgreSQL or
rendered-browser success is claimed. Model quality and production throughput
are not established by mock responses or local transport checks.

The scraper/decoder/robots implementation is byte-identical to the installed
dev10 upload. Cache and provider helper function sources are unchanged. The
OSIN production ingestion boundary was reviewed in the available saved collector
and ingestion sources; no live OSIN deployment or database was inspected.

Historical tests were reconciled with intentional current behavior: self_eval
remains disabled, cache_v2 is the storage schema, explicit cache initialization
can create its store while package import remains lazy, and Unicode extraction
uses bounded byte decoding rather than Requests' `.text` property.

Source tests use explicit PYTHONPATH=src. Installed-wheel tests select a fresh
target on PYTHONPATH, assert the imported package location/version, and compare
every packaged source/asset byte with the checkout. Subprocess export tests use
the selected package path. Ambient workspace proxy variables are removed for
local HTTP fixtures; application defaults are not changed to accommodate tests.

No production cache, configuration, project or remote repository was modified.
