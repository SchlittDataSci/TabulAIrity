# 1.4.1.dev11 — 2 December 2026

- Integrate the audited pruning repair into the supplied installed dev10 source.
  Clear graph-owned stale values from rejected branches, preserve optional direct
  recall aggregation, and retain required model/persona/edge/child inputs.
- Distinguish failed edges from deliberate branch rejection.
- Preserve dev10's scraper/decoding, robots policy, article metadata, temperature
  support and intentional disabled self_eval policy.
- Restore five bundled Workbench JSON resources from the complete dev19 release.
  Restore the console script and JSON-repair dependency; declare Python >=3.10.
- Select a project-owned SQLite fallback path before lazy backend initialization,
  so spawned Workbench runs share the correct routing-specific cache. Restore
  worker cache settings on exit.
- Keep bundled JSON resources and synthetic fixtures trackable in Git. Include
  complete source, examples, tests, docs, wheel and source distribution.
- Preserve cachePage and the production OSIN transient-ingestion boundary. The
  deferred cachePage metadata changes are not included in this release.
- Consolidate cache/robots/compatibility and Workbench/core regression coverage.
  Replace superseded self_eval/cache-schema expectations with current policy
  checks; update Unicode tests for bounded byte decoding.

This is a local release package for repository integration; no remote branch
has been updated or published by building this archive.
