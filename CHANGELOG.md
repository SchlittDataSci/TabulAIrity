# 2.0.0 — 10 December 2026 (provenance rewrite)

License: from 2.0.0, TabulAIrity is licensed under the PolyForm Noncommercial
License 1.0.0. Releases up to and including 1.4.1.dev11 remain available under
GPL-3.0-or-later. Commercial use of 2.0.0 and later needs a separate license.

Reimplements every code path last written between February 2024 and November
2025 (core helpers, the Google Alerts/Sheets connector, prompt self-improvement
and a few scraper lines) with new code and new prompt wording. Public names and
signatures are kept except where removed below.

Removed (breaking):
- `askChatQuestion(autoformatPersona=...)` and `testRoutes(autoformatPersona=...)`.
  Pass the full system message as `persona`. Pass options after `model` to
  `askChatQuestion` by keyword (for example, `tokens=100`). Pass `models` to
  `testRoutes` by keyword.
- `core.evaluateAnswer`, `core.evaluateAuthor`, `core.isUseful` (left over from the
  deprecated self_eval feature) and `core.getColor` (from the original demo).
  The BlueDogs examples define their own colour chatFX.

Changed behaviour:
- Built-in prompts rewritten for current instruction-tuned models (gemma4:26b):
  getYN, translateOne and the self-improvement prompts. Their wording is part of
  the cache key, so cached getYN answers and translations are recomputed once.
- getYN accepts a classifier reply with surrounding quotes or a trailing period.
- testRoutes defaults: a new test question and the persona
  "You are a helpful assistant."; only `Exception` (not KeyboardInterrupt) is
  reported as a failing route.
- feedToDf returns an empty frame with the usual columns for an empty feed
  (previously a malformed frame).
- dfToGSheet writes missing values as empty cells and sizes new tabs to fit the
  data (at least 1000 rows by 50 columns).
- iteratePrompt numbers rounds from 1 (round 0 is the starting prompt) and reports
  the current pass rate as a percentage.
- getSeedParams draws seeds with `random.randrange`; Gemini models receive a
  "(variation N)" note instead of "(random seed = N)".
- Unused `random.uniform`/`randint` imports dropped from `core`.

Unchanged: getHash output and every other cache key, the AGENTS.md contracts,
model_routes.csv precedence and the disabled self_eval policy.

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
