# TabulAIrity maintenance contracts

- The installed dev10 upload is the runtime baseline for this release. Keep
  its newer scraper, decoding, metadata, robots controls and temperature support.
- `self_eval` is intentionally disabled, including on prebuilt graphs. Do not
  restore hidden evaluation/model calls while repairing other features.
- Conditional edgeFx, required inputs and dependency errors must retain their
  meaning in synchronous and asynchronous walks and at every nesting depth.
  Optional direct recall joins may omit deliberately pruned branches; they must
  never reuse stale producer values. Child-CDEN inputs remain required.
- Preserve local model_routes.csv precedence, HTTP local endpoints, explicit
  model parameters and the shared inference limit. Do not hardcode an inference
  backend or rewrite callers' prompts as part of an infrastructure repair.
- The OSIN production ingestion boundary processes article prose transiently
  with both cache switches disabled. Generic cachePage can cache original prose
  when enabled; it is not the OSIN production fetch route. Do not connect that
  cache to ingestion or retain source prompts/outputs under disabled writes.
- Workbench remains separate from the live viewer and core. Preserve its
  catalogs, atoms, exports and public entry points even when it is lower priority.
  Its explicit project snapshots are independent of inference cache flags.
- Check package resources in an installed wheel, not just in the checkout.
  Keep bundled JSON trackable by Git and declared as package data.
- Test the requested behavior and retained contracts. Distinguish synthetic
  HTTP/model tests, real browsers and native PostgreSQL runs in reports.
  PostgreSQL test DSNs must identify a disposable database.
- Do not introduce unrelated removals, new inference calls, context limits or
  storage changes as inferred requirements. Record intentional behavior changes.
