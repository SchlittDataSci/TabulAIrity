# Cache policy handover — 1.4.1.dev3

Built from upstream `main`, commit `5ee4db771c7ff82884ba50abb8080fd5b311c023` (29 October 2026). This release adds independent cache reads/writes and per-node bypass. It provides controls for a transient ingestion workflow; it does not certify a workflow's legal compliance or sanitise model responses.

## Supported interface

`useCache` retains its read-only meaning. `writeCache` is independent and defaults to enabled. Public policy keywords default to `None`, which inherits the current scope, or the `core.useCache` / `core.writeCache` defaults at the outermost call. Existing positional arguments are unchanged. Exact signatures are listed in `cache-policy-signatures.md`.

| useCache | writeCache | Hit | Miss |
|---|---|---|---|
| True | True | Return valid hit immediately | Execute and store valid result |
| False | True | Skip lookup; execute and refresh | Execute and store valid result |
| True | False | Return valid hit immediately | Execute without storing |
| False | False | Execute without cache connections | Execute without cache connections |

Cache operation flags accept booleans or case-insensitive `true`/`false` strings. Robots flags require actual Python booleans. Provider destinations, retry rules and error propagation retain their existing behaviour. Empty results and special garbage tokens are not stored. Invalid cached inference is treated as a miss.

```python
from tabulairity import core as tb

translation = tb.translateOne(raw_source, useCache=False, writeCache=False)

# Also covers cached helpers called internally, on this context's tasks/workers.
with tb.cachePolicy(useCache=False, writeCache=False):
    result = tb.walkChatNet(ingestion, varStore={'raw_source': raw_source}, verbosity=0)

# Build a NEW variable store containing only the approved summary and safe metadata.
# Do this after the private scope exits; a disabled parent cannot be overridden.
approved_summary = validate_summary(result['Check'])  # Pipeline-owned validation.
downstream_result = tb.walkChatNet(
    downstream, varStore={'approved_summary': approved_summary}, verbosity=0)

# Explicit pipeline writes, such as approved OWUI indexing or embedding storage,
# are not suppressed by these generic cache controls.
```

Do not pass policy arguments inside `extra_params` or provider bodies. The transport removes these control names defensively, but supported configuration belongs at the public call boundary or in the CDEN column. Cache flags never enter the rendered inference identity or provider payload.

## CDEN migration

Add optional `cache` to the existing sheet/CSV. Missing, null and blank cells inherit. Actual booleans and case-insensitive strings `true`/`false` are accepted. Nonblank values such as `yes`, `1`, `0` and numbers are rejected with graph/node/row identifiers.

| Node cache | Effective policy |
|---|---|
| Blank or missing | Inherit read and write separately |
| True | Retain inherited read/write policy |
| False | Disable both operations for that node and all internal helpers/subwalks |

`cache=true` cannot enable a disabled parent operation. A refresh walk (`useCache=False, writeCache=True`) therefore still writes at ordinary nodes. Sibling nodes retain independent policy. An ordinary control-flow edge does not propagate one node's bypass to its siblings or subsequent nodes: every article-bearing ingestion node must be `false`. A callable subwalk, iterable child or welded subgraph invoked from a bypassed node inherits bypass throughout that subgraph. Welded graphs retain `_cache_parents` ancestry through graph/workbench JSON serialization; do not remove that metadata manually. A graph view missing its recorded parent fails closed for caching.

Examples: `examples/cache-policy/ingestion.csv` and `downstream.csv`. The three ingestion steps cover translation, unchecked factual drafting and source comparison. Source comparison must remain bypassed even when its output is a short verdict. The downstream example receives only an independently approved summary. Never reuse the complete ingestion `chatVars` as downstream input.

Walkers, built-in executors, sync/async callables, iterable expansion and Google Alerts translation workers preserve the scoped context. User-created executor pools must submit `copy_context().run` or use `asyncio.to_thread`; Python does not automatically inherit context variables into arbitrary new threads. Context reset is exception-safe and does not mutate global cache switches.

## Cache storage and retention

Both backends use a clean versioned table, `cache_v2`:

```sql
-- PostgreSQL (SQLite uses DATETIME instead of TIMESTAMPTZ)
CREATE TABLE IF NOT EXISTS cache_v2 (
    hash TEXT PRIMARY KEY,
    response TEXT NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
```

The MD5 lookup digest algorithm and inference key formatting are retained. There is no rendered-input/query column. The legacy `cacheSet(queryHash, query, result)` signature remains accepted, but the `query` argument is discarded and is never bound to SQL. Responses remain plaintext and must be permitted for persistence. Article cache responses include the clean text and final fetch URL as provenance so robots policy can be rechecked on a hit; therefore even this cache is unsuitable for transient articles unless both operations are disabled.

No legacy `cache` responses are read or imported. Old workers target `cache`, not `cache_v2`, so they cannot contaminate the new store through their existing code. They can still retain raw inputs in their old store: stop/upgrade all workers together. For stronger operational separation use a fresh cache database and credentials unavailable to old workers. Do not run old and new ingestion workers together.

Importing the package does not connect to a cache or create a cache file. Enabled operations initialise the new store lazily. Explicit `initCachePool`/`initDbSQLite` remain administrative connection operations; policy flags do not prohibit an application from explicitly calling them. Startup no longer automatically deletes expired rows. Reads enforce `cacheConfig['retentionDays']` (14 days by default); physical expiry is an explicit maintenance operation:

```python
from tabulairity import core as tb
tb.purgeOldCache(days=14)  # Only cache_v2; optional vacuum=True.
```

Run maintenance outside bypass scopes, under the deployment's retention policy. Expired rows remain physically present until maintenance runs. `cacheStats` reports physical rows, including expired ones. This release performs no legacy deletion.

## Diagnostics and other writers

Bypassed/write-disabled nodes omit prompt/persona/messages/raw/output/error content from observer events, suppress verbose output and prompt/response visualization, and return exception type names in walk diagnostics. Graph visualization redacts prompt templates for graphs containing bypassed nodes. Direct provider exceptions still propagate to the caller for normal retry/error handling; application-level exception logging must not record their bodies or traceback locals.

The core walkers return transient input variables, `_prompt`, `_raw` and outputs in memory as before. Cache policy does not erase those values or validate copied passages. Caller-created logs, exporters and explicit output writes remain caller responsibilities.

The workbench retains its existing durable recorder: it copies inputs into run snapshots and writes complete results. Cache-disabled nodes and write-disabled scopes remain usable there. Cache controls do not disable this separate recorder. For a workflow that must keep source text transient, use the core walker API without persisting its returned variables, or independently configure the application's recording policy. This release adds no automatic workbench feature restriction and deletes no recorded data.

Inventory these stores before deployment, without printing their contents:

| Store | Content to review | Action |
|---|---|---|
| PostgreSQL legacy `cache` | Raw rendered queries and unknown response provenance | Quarantine access; scoped review/cleanup below |
| SQLite `TabulAIrityCache.db`, configured `core.cacheDatabase`, WAL/SHM sidecars | Same legacy rows; may coexist with `cache_v2` | Review exact configured files and sidecars |
| Workbench project `cache/*.sqlite3` | Per-route caches | Review each configured project cache |
| Workbench `runs/*/{snapshot,events.jsonl,results.jsonl,table.jsonl}`, exports and project `history/` | Input copies, traces and generated outputs | Separate retention/removal decision; never bulk-delete blindly |
| Live visualization replay/state in memory | Prompt/output history from earlier runs | Restart upgraded process before sensitive processing |
| Provider/proxy logs, tracing agents, custom chatFX logs | Potential request/response bodies | Verify independently before activation |
| Pipeline durable facts, embeddings, OWUI documents | Explicit downstream products | Pipeline owns approval, metadata and retention |

## Separate legacy migration/cleanup procedure

1. Stop all legacy writers and record the exact database/schema/file and application accounts involved. Restrict legacy-store access while reviewing it.
2. Inspect only schema, row counts, timestamps, ownership and storage size. For PostgreSQL use `information_schema.columns` filtered to `cache`/`cache_v2`; for SQLite use `PRAGMA table_info(cache)` and `PRAGMA table_info(cache_v2)`. Do not print or export raw queries/responses during inventory.
3. Start the new code against `cache_v2`; leave legacy rows untouched. A separate schema avoids old NOT NULL query-column constraints. Unknown responses must not be migrated merely by hashing/removing their query field.
4. Preserve a legacy result only when an authoritative approved-summary/output manifest establishes its provenance and intended retention. Prefer regenerating it from that approved input through the new API. Retain an audit of the approval and permitted digest, without copied source text. No blanket import tool is included.
5. After an explicit scoped retention decision, an operator may remove the named legacy table/file. PostgreSQL example, for an operator who has verified this exact legacy table: `BEGIN; DROP TABLE public.cache; COMMIT;`. Do not execute this against `cache_v2` or an unrelated database. SQLite table removal alone does not guarantee physical erasure: account for WAL, checkpoints, filesystem snapshots and backups under the deployment policy. No such commands were executed on user data during this change.
6. Verify no legacy worker recreated the table and that the new table has only digest, response and timestamp. Rotation/removal of logs and backups is a separate scoped operation.

## Robots-aware fetching

Public fetch entry points add the keyword-only `respect_robots_txt=True`. The pipeline must pass its resolved boolean explicitly. `False` skips robots retrieval/permission checks for that call; it does not bypass publisher HTTP errors, paywalls, soft-error filtering, request throttling or `Retry-After`.

Rules use an identifiable TabulAIrity user agent, `(5, 10)` second connect/read timeouts, a 512,000-byte parsing limit and a separate in-memory cache (one-hour success TTL, one-minute unreachable TTL). Publisher redirects are followed manually, checking destination rules before each request. Cached articles also recheck destination policy. Override article cache entries have a distinct identity so they cannot seed enforcing calls; `useCache` and `writeCache` never affect cache identity. Publisher redirect limit is ten; robots retrieval follows up to five redirects and applies the resulting rules to the original authority.

Missing/other 4xx robots responses allow access. 401/403 deny conservatively. 429, 5xx, network failures and unresolved redirect loops deny temporarily. `RobotsDenied` distinguishes policy refusal from publisher HTTP failure; `RobotsUnavailable` is its unreachable-policy subclass. `scrapePageText` retains empty-string behaviour for ordinary publisher/network/soft-error failures. String-compatible results expose `result.fetch_policy.respect_robots_txt`; raw `fetchPage` returns a response with the same metadata and the caller must close it.

Parsing uses `urllib.robotparser` with runtime-independent longest-match, equal-length Allow precedence, merged matching groups, wildcards and percent-encoded-path handling. The option is per call, with concurrent mixed-policy tests. Robots rules express crawler preferences, not an access licence. References: [RFC 9309](https://www.rfc-editor.org/rfc/rfc9309.html), [Python robotparser](https://docs.python.org/3/library/urllib.robotparser.html).

## Deployment and rollback

1. Stop ingestion and all workers that could retain article text. Record the installed distribution/version and module path (`python -m pip show TabulAIrity`). This workspace had no pre-existing installed build; the upstream source baseline was inspected instead. The user's local installed build must still be checked for uncommitted differences.
2. Install the supplied wheel into the actual runner environment, preserving its existing dependency versions:

   ```bash
   python -m pip install --no-deps --force-reinstall tabulairity-1.4.1.dev3-py3-none-any.whl
   ```

   Source install alternative: `python -m pip install --no-deps .` from the included source directory. Review `changes.patch` against the stated baseline before applying to another checkout.
3. Confirm the imported build and fail closed if the interface is unavailable:

   ```python
   import inspect
   import tabulairity
   from tabulairity import core as tb
   assert tabulairity.__version__ == '1.4.1.dev3'
   assert 'writeCache' in inspect.signature(tb.queryToCache).parameters
   assert 'writeCache' in inspect.signature(tb.walkChatNetAsync).parameters
   assert 'respect_robots_txt' in inspect.signature(tb.cachePage).parameters
   print(tabulairity.__version__, tb.__file__)
   ```
4. Apply ingestion `cache=false` cells and explicit fetch flags before resuming. Test the installed build with the pipeline's source-comparison/translation callables and synthetic marker. Ensure that all article-bearing nodes are bypassed and only the approved summary enters the downstream graph. Verify provider/proxy diagnostics independently.
5. Confirm a clean `cache_v2`, approved downstream hits after restart and no writes to the legacy table. Deploy the pipeline only after these installed-build checks pass. Schedule physical expiry explicitly if required.

Rollback must stop ingestion first. Older releases do not enforce this column and still write when `useCache=False`. Do not resume article-bearing ingestion on an older release; reinstall the fixed build or keep ingestion stopped. Ordinary safe-summary consumers may use an independently validated older environment. Keep the new and legacy tables separate; do not copy `cache_v2` responses into the legacy store as an automatic rollback step.

## Verification

Tests exercise all four policies on hits/misses for SQLite and PostgreSQL SQL; independent siblings; nested sync/async callables; iterable/welded/view/serialized graphs; hidden translation helpers; mixed workers; synthetic content/error markers; restart hits; explicit downstream writes; lazy cache connections; legacy isolation/expiry; provider controls; and robots options, refusal, retries, redirects, concurrent policies and RFC rule matching.

The PostgreSQL SQL suite ran against PGlite's PostgreSQL engine through a test-only DB-API adapter because native PostgreSQL sockets are blocked in this environment. Native psycopg2 pooling and a production server were not integration-tested here. The same suite supports a disposable native server via `TABULAIRITY_TEST_POSTGRES_DSN`; it drops only that test database's `cache_v2` between tests. Never point it at production.

```bash
python -m pip install pytest
LITELLM_LOCAL_MODEL_COST_MAP=True python -m pytest -q
# PostgreSQL tests skip unless a disposable DSN or PGlite module is configured.
TABULAIRITY_TEST_POSTGRES_DSN='dbname=tabulairity_test host=localhost' \
  LITELLM_LOCAL_MODEL_COST_MAP=True python -m pytest -q
```

No production source was fetched, no real model/provider inference was requested, no user database was modified and no remote branch was pushed. The OSINT pipeline's installed-build and provider/proxy checks remain deployment prerequisites.


## Restored compatibility in dev3

The supported environment paths are TABULAIRITY_ENV_ARGS_PATH, TABULAIRITY_CONFIG_PATH, TABULAIRITY_SERVICE_ACCOUNT_PATH, TABULAIRITY_MODEL_ROUTES_PATH and TABULAIRITY_SQLITE_CACHE_PATH. Set them before import. Existing relative defaults remain available. The selected primary routes retain precedence and hot reload.

The fetch helpers accept optional maxDownloadBytes. When supplied, publisher bodies stream through MIME, declared-size, actual-byte-size and binary/PDF checks before decoding. UTF-16/32 BOM-marked text remains supported. The guarded reader retains the existing Requests connect/read timeouts and adds no fixed total-duration cutoff. Cached cleaned text is checked against the requested UTF-8 byte cap, which cannot prove the original network response size.

getChatContent and askChatQuestion accept max_retries=None and require_complete=False. Explicit retry values reach the client; defaults retain existing behaviour. Complete-output requests reject truncation/content-filter finish reasons and use a distinct cache identity. CDEN extra_params can supply these controls; they are consumed by the library. Invalid controls are rejected before cache lookup.

fetchPage retains the supplied before_request and after_response callbacks, including redirect gating and response closure on callback errors. Robots Crawl-delay/Request-rate pacing is retained across overrides. The proposed new exception for cooldowns longer than 60 seconds was rejected: existing wait semantics remain.
