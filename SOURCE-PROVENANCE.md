# Source provenance — 1.4.1.dev11

The runtime baseline is the user's installed dev10 package, supplied in
`tabulairity-installed-dev10.zip`; it is not a fresh clone of remote main.
The package's newer scraper and decoding implementation remain intact.

- Runtime modules/assets: installed dev10 upload, with the audited pruning fix.
- Workbench code: dev10, plus restored version text and project-owned fallback
  cache selection/restoration confirmed by spawned-worker regression checks.
- Five missing bundled resources and synthetic example project: complete
  1.4.0.dev19 release. These restore previously shipped content.
- Project metadata/license/docs: reviewed 1.4.1.dev3 tree, reconciled for this release.
- Tests: maintained cache/robots/OSIN contracts, prior complete dev19 coverage,
  and the new pruning/transient-processing cases.
- Tests for deprecated self_eval now require the intentionally disabled policy.
  Older expiry checks now target cache_v2 and no implicit startup purging.
  Unicode checks verify preserved bounded decoding without requiring `.text` access.
- The old pathogen adapter is retained only as `tests/fixtures/legacy_pathogen_pipeline.py`.
  It is not an OSIN deployment update. No production collector/config/data is bundled.

No remote Git branch was read, changed, pushed or published as part of assembly.
Changes can be reviewed against the installed baseline in
`docs/dev10-to-dev11-core.patch` and `docs/dev10-to-dev11-workbench.patch`.

| Package file | Source status | SHA-256 |
|---|---|---|
| `__init__.py` | changed | `36909161f8bebdd112ea53f74951ab7b896adcd80b795af76dd86ba6288b9af6` |
| `bundled/ATOMS.md` | identical to installed dev10 | `cee843871bf4f34930c6852b54142703310fa41918bf1ff6a93913429fb11145` |
| `bundled/CDEN-AUTHORING.md` | identical to installed dev10 | `39b8671aa76d0547bc92e1b6601b296603212ee1a1c5a211cbdef849cc9c3d87` |
| `bundled/atoms.json` | restored resource | `9b423f3dc0f5d1989f2d8cc69a8bc9f61d1d498fb9b7e6e6bf889462b6f643f2` |
| `bundled/authoring-patterns.json` | restored resource | `14d3ac2035dcb03f76d1dd29f3d96906cc295bd45c84bab0990c8f2f25c0bd86` |
| `bundled/inputs/catalog.json` | restored resource | `ff7273da1fddb09084b73e4583b91c2befffe9aa81ecc8ae41c7e6d742028fa1` |
| `bundled/inputs/groups.json` | restored resource | `1890dbc11f411fce3635a66ca252e233ad75d7af5a00febc99964c3b72e24de3` |
| `bundled/inputs/triage.csv` | identical to installed dev10 | `0461ec1d4240c209cdcc9d483b62f3ad9529c0dab6a077854579aadfa268d80a` |
| `bundled/samples.json` | restored resource | `35641887d553678de7f919913d8b6be0b9c11af682f940d774450e686c30721e` |
| `core.py` | changed | `4c186961d27704085bf67aae20f0a16401c105c6b4f96d03e772bd5e71f73879` |
| `expansion.py` | identical to installed dev10 | `9f61a214b21b4ada934bdaac28221e43d47aa1864930faee9e8769b284741b25` |
| `gsheetconnector.py` | identical to installed dev10 | `de7adaf9e6dd42227c24df4f90cf24fde28957a5ca908ad9d29020ae9f524cdb` |
| `runtime.py` | identical to installed dev10 | `add5f948587ae1f61facf85dfbb96f77743565d10220f2b26660764c1dd2b263` |
| `scrapertools.py` | identical to installed dev10 | `061767287592a463646c63c0c06e492b2a590437ad8e905bcc9a4c482b52fe5f` |
| `selfimprovement.py` | identical to installed dev10 | `f669839da4a7a2e7b00a06a011f6d8b9285b0c597e59c5ed39734fcf63f13dc1` |
| `static/d3.v7.min.js` | identical to installed dev10 | `f2094bbf6141b359722c4fe454eb6c4b0f0e42cc10cc7af921fc158fceb86539` |
| `visualization.py` | identical to installed dev10 | `c39f3df699dcd77c36eb8c3506a8370759952aab8c84a7a5aebc9855335018ce` |
| `web/app.js` | identical to installed dev10 | `a73c102a8c45ff46579cde1e7269084f212029629f2449d31493bf856d50a1de` |
| `web/index.html` | identical to installed dev10 | `d7bc458e10ac8d671c2712191943278a9b811a872dc3227088263398a2c96d52` |
| `web/style.css` | identical to installed dev10 | `c8910777388bf757eb244a2a6b86a97f340283c91c5e531bfb472a566a46c155` |
| `workbench.py` | changed | `ed698a90e17a9209baceb68a6c4716226f09fee8271ece4fdbca1a4383f384bd` |
| `workbench_atoms.py` | identical to installed dev10 | `30be415e7e7116621422b77b9ca1eaa76cbe1ab9f3fe4b2c3005c4487adb5202` |
| `workbench_constructor.py` | identical to installed dev10 | `5602c3040d83d87f4feb98306df27acb05883a0b7524157d9e21a6ea42b9e3e6` |
| `workbench_drafting.py` | identical to installed dev10 | `53746eefb55048747c25528ea5159b00f9dea598ee91cc58fc16e9d862417439` |
