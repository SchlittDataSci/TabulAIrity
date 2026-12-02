# Regression review and release decision

6 November 2026 — maintained TabulAIrity project, version 1.4.1.dev3.

## What went wrong

The original implementation used public main (5ee4db7) as the complete source of truth. It did not reconcile that checkout with the interfaces already distributed to the runner through local fixes. Consequently the resulting dev1 package omitted required path, download and completion controls. The repair evidence establishes an integration omission; it does not show that every interface was present in public main and then deliberately deleted.

A separate mistake was deliberate: dev1 prohibited workbench snapshots when caching was disabled. The request authorised cache controls, not removing workbench functionality. The implementation inferred a privacy requirement and enforced it by restricting another feature. Its tests then asserted that restriction, so a passing suite reinforced the wrong decision.

The original test coverage concentrated on new cache semantics. It did not establish compatibility with the deployed helper contracts, import-time configuration, or all application behaviour. Reporting a passing count without that distinction overstated the confidence the user could reasonably take from it.

These are identifiable implementation and review failures. There is no evidence here that a particular context-window threshold or model change caused them. Context limits are not a justification for changing behaviour without checking the existing contract.

## Decisions in this build

| Area | Decision |
|---|---|
| Explicit environment/config/credential/route/cache paths | Integrate repair; preserve relative defaults, primary precedence and hot reload |
| Bounded fetch interfaces | Integrate streamed byte/MIME/binary guards and response ownership |
| Completion and retry controls | Integrate; additionally validate before cache hits |
| Callback hooks | Integrate; test callback failure closure and redirect gating |
| Robots pacing | Integrate Crawl-delay/Request-rate; preserve pacing across override calls |
| New >60-second cooldown exception | Reject; retain existing wait behaviour |
| New fixed 60-second body deadline | Reject; retain byte cap and existing connect/read timeouts |
| Workbench restriction added in dev1 | Remove; preserve existing workflows and audit recorder independently of cache flags |
| Cache read/write controls, node inheritance, digest-only store | Retain and rerun original coverage |
| Supplied incomplete-walk test | Correct to execute a real Start node and require one completion call |
| Application code | No OSIN modules, workarounds or application runtime monkeypatches included |

The workbench recorder can retain source text even when caching is disabled. Restoring the feature does not make that recorder transient. The documentation now states that boundary explicitly. Core walkers can perform transient processing; callers still own their explicit output writes and logs.

## Checks added to prevent recurrence

The checked-in public API contract inventories the public positional and keyword-only parameters of the prior maintained modules. The new test fails when an existing parameter disappears or changes positional placement. It supplements behavioural tests; signatures alone cannot guarantee compatibility.

New tests import the actual package in subprocesses to verify selected paths, relative defaults, primary route precedence and route hot reload. They also check callback response ownership, robots pacing, long-cooldown compatibility, strict completion cache isolation and validation before cache hits. Workbench snapshot tests now verify that cache controls do not remove that feature.

A future change should first identify the authoritative maintained source and deployed local extensions, enumerate the affected public interfaces and observable behaviour, and make any proposed removal explicit for user review. Add tests for retained behaviour as well as the requested change. Build and verify the installed wheel, including imported module paths and source byte comparisons, rather than assuming the test process imported the checkout. This release follows that process for the supplied repair scope.

## Evidence and limits

The supplied repair baseline hashes match the maintained dd5ed70 source for every pre-existing changed file. Its patch applied cleanly. The accepted changes were integrated in this repository, then refined as listed above; the supplied reference wheel was not substituted for a maintained build.

HTTP/completion tests use synthetic responses. SQLite is exercised directly. PostgreSQL SQL uses the PGlite engine through the existing adapter; native psycopg2 pooling and the production runner are not integration-tested here. The suite does not establish live model quality, workbench browser usability, or the absence of every possible regression. No production caches were deleted, no remote branch was pushed and no pipeline modules were changed.

Final installed-wheel verification: **148 passed, 2 warnings**. Every top-level packaged Python module was compared byte-for-byte with both the maintained source and the installed wheel; package version and import location were asserted. Test output is included in the release bundle. This count includes the original PostgreSQL SQL tests through PGlite, not a native psycopg2 server integration run.
