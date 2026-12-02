"""
pathogen_pipeline.py

Generalized replacement for InfluenzaPipelineAlpha.py.

What changed vs. the original:
  1. Hardcoded 'influenza'/'Global Flu ...' sheet names -> PathogenProfile,
     loaded per VIRUS (e.g. "Nipah") rather than per FAMILY (e.g.
     "Henipaviruses"). Several viruses can share one GDELT family collection;
     each virus has its OWN GDELT collection (terms.json is keyed per
     virus), so no post-hoc keyword narrowing is needed and no virus
     competes with a higher-volume relative for GDELT result slots.
  2. Alerts source: instead of scraping Google Alerts RSS itself
     (gs.getGAlerts), this pulls already-scraped, already-translated articles
     straight out of the GDELT postgres db via gdelt_pipeline.query_articles.
     The GDELT scraper is the single source of truth for "articles about
     family X in the last N days"; this pipeline does the keyword narrowing
     plus the LLM extraction pass on top of it.
  3. Every CDEN prompt now reads [text_en] instead of [scraped_text].
     query_articles exposes the full translated article body for selection
     and storage; a separate model-input boundary makes a context-safe copy
     for CDEN inference without altering PostgreSQL/Open WebUI content.
  4. A [pathogen] chat-var is set on every row before walking the nets, so
     the CDENs (Global Pathogen Pipeline / Sublocation / Animal /
     Summarization) no longer hardcode "influenza" anywhere - they fill it
     in from profile.name at runtime.
  5. The three loaded CDENs are composed in memory into nested location and
     host expansions sharing 12 inference slots. Output remains one row per
     pathogen/location/host; publication uses the existing profile paths.
  6. Only articles article_relevance.py has already marked relevant get
     pulled in at all (query_articles(relevant_only=True)), and
     article_selection.py then cuts that pool down to
     profile.article_limit (default 30) using embedding-based community
     detection + PageRank, tracking what's already been
     sampled so nothing gets reprocessed twice. Both exist because running
     the full nested extraction chain (article -> location -> species,
     each a multi-node local-LLM walk) against every article a wide
     family-level GDELT query returns doesn't scale - this keeps the
     per-cycle cost roughly constant regardless of how large the
     underlying collection grows.

Usage:
    python pathogen_pipeline.py Nipah    # single run, one virus
    python pathogen_pipeline.py Mpox
"""

import os
import sys
import re
import json_repair
import pandas as pd

from tabulairity import core as tb
from tabulairity import gsheetconnector as gs

import housekeeping_generic as hk
import gdelt_pipeline as gp
import article_selection as asel
import disease_params as dparams
import remapping as rm
import pipeline_audit as au
from pathogen_profiles import get_profile, PathogenProfile, NET_HOME

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

tb.promptDelay = 0.0

extractorMapper = {
    'confirmed_cases': 'animal_confirmed_cases',
    'confirmed_deaths': 'animal_confirmed_deaths',
    'mortality': 'animal_mortality',
    'prevalence': 'animal_prevalence',
    'suspected_cases': 'animal_suspected_cases',
    'suspected_deaths': 'animal_suspected_deaths',
}


def cleanList(text):
    """LLM output serial object cleaner using json-repair. Unchanged from
    InfluenzaPipelineAlpha.py - not pathogen-specific."""
    if not text or str(text).strip() in ('[]', '{}'):
        return []
    try:
        return json_repair.loads(text)
    except Exception as e:
        print(f"[cleanList] json_repair failed: {e}\nOriginal text: {text}")
        return None


def validateStrList(value, context):
    """Enforces the contract extract_locations and species_affected are
    both supposed to have: a flat list of non-empty strings.

    cleanList()/json_repair only guarantees "whatever could be parsed out
    of the raw text" - not any particular shape. A model response that's a
    valid JSON array with trailing garbage appended after it (seen in
    practice from cross-request contamination at the inference-serving
    layer) still parses successfully, just into a nested
    [[...], [...]] instead of a flat list - which is exactly the shape
    that crashed applyReplacers with 'list' object has no attribute
    'replace'. That crash was a symptom several steps downstream of where
    the contract actually gets violated; this checks it at the boundary
    instead, right where the value comes out of the LLM, so every current
    and future consumer gets the guarantee automatically instead of each
    one needing its own defensive type check.

    Per TASK_LOG.md's "tolerate absence, never tolerate malformation": a
    value that doesn't match the contract is discarded WHOLESALE (treated
    as no extraction for this node on this article - an absence, which is
    tolerated) rather than flattened, truncated, or otherwise partially
    salvaged (a malformation, which is not) - so a genuinely wrong
    extraction can never quietly pass through in a partially-fixed form.
    """
    if not isinstance(value, list):
        au.record('validation', input={'value': value}, output={'accepted': False},
                  status='invalid', node=context, metadata={'contract': 'flat list of non-empty strings'})
        print(f"[{context}] expected a list, got {type(value).__name__}: {value!r} - discarding")
        return []
    bad = [v for v in value if not (isinstance(v, str) and v.strip())]
    if bad:
        au.record('validation', input={'value': value}, output={'accepted': False, 'bad_entries': bad},
                  status='invalid', node=context, metadata={'contract': 'flat list of non-empty strings'})
        print(f"[{context}] list contains non-string/empty entries {bad!r} "
              f"in {value!r} - discarding the whole list")
        return []
    return value


def getCountryName(text):
    if "Country:" in text:
        return text.split("Country:")[1].strip()
    return "Unknown"


locationReplacers = {'U.S.': 'United States', 'USA': 'United States'}


def applyReplacers(text, replacers):
    # No longer defensively checks for non-str input: validateStrList()
    # guarantees every location reaching this function is already a
    # non-empty string, at the point extract_locations comes out of the
    # LLM - not here. If that guarantee is ever violated, this should fail
    # loudly (it's a bug in the validation, not absent data) rather than
    # silently return None and hide it again.
    assert isinstance(text, str), f"applyReplacers received non-str input: {text!r} (validateStrList should have caught this)"
    for inString, outString in replacers.items():
        text = text.replace(inString, outString)
    return text


def _location_key(value):
    """Stable comparison key for location candidates from different nodes.

    Country fallback candidates are model output, so spelling, punctuation,
    and casing can vary (for example ``USA`` vs ``United States``). This key
    is only used to prevent a second walk of the same candidate; it is not a
    geographic normalization or a remap.
    """
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


_EMPTY_LOCATION_VALUES = {"", "unknown", "none", "null", "n a", "na", "not found"}


def _country_candidate(value):
    """Return a usable country string from the CDEN's country node output."""
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if "Country:" in candidate:
        candidate = getCountryName(candidate)
    candidate = applyReplacers(candidate.strip(), locationReplacers)
    if _location_key(candidate) in _EMPTY_LOCATION_VALUES:
        return None
    return candidate


def _node_is_yes(value):
    """Normalize the yes-like values emitted by CDEN verifier nodes."""
    if value is True:
        return True
    return isinstance(value, str) and value.strip().casefold() in {
        'yes', 'true', '1'
    }


_EXTRACTION_ERROR_PREFIXES = (
    'error:', 'exception:', 'timeout:', 'timed out', 'failed:',
    'failure:', 'unable to extract', 'no output', 'request failed',
)


def _bounded_model_text(value, max_chars=24000):
    """Return a bounded article excerpt without changing stored text.

    Full article text remains authoritative in PostgreSQL and Open WebUI.  This
    boundary applies only to the copy handed to TabulAIrity/LM Studio.  Keeping
    both the beginning and end is more robust than a prefix-only cut for pages
    with long introductions or scraper residue before/after the news story.
    """
    if not isinstance(max_chars, int) or max_chars < 1000:
        raise ValueError("cden_article_max_chars must be an integer >= 1000")
    if not isinstance(value, str) or len(value) <= max_chars:
        return value, False

    marker = "\n\n[... article middle omitted at model input boundary ...]\n\n"
    usable = max_chars - len(marker)
    head_budget = int(usable * 0.80)
    tail_budget = usable - head_budget

    # Prefer a prose boundary near each cut without sacrificing more than
    # 1,000 characters of the configured allowance.
    head_floor = max(0, head_budget - 1000)
    head_window = value[head_floor:head_budget]
    head_end = head_budget
    for boundary in ("\n\n", ". ", "! ", "? ", "\n", " "):
        offset = head_window.rfind(boundary)
        if offset >= 0:
            head_end = head_floor + offset + len(boundary)
            break

    tail_start = len(value) - tail_budget
    tail_ceiling = min(len(value), tail_start + 1000)
    tail_window = value[tail_start:tail_ceiling]
    for boundary in ("\n\n", ". ", "! ", "? ", "\n", " "):
        offset = tail_window.find(boundary)
        if offset >= 0:
            tail_start += offset + len(boundary)
            break

    excerpt = value[:head_end].rstrip() + marker + value[tail_start:].lstrip()
    return excerpt[:max_chars], True


def _model_input_row(row, max_chars, stage, pathogen):
    """Copy a candidate row and bound only its model-facing article text."""
    model_row = row.drop(labels=['embedding'], errors='ignore').copy()
    original = model_row.get('text_en')
    bounded, truncated = _bounded_model_text(original, max_chars=max_chars)
    if truncated:
        model_row['text_en'] = bounded
        url = model_row.get('url')
        au.record(
            'model_input',
            input={'url': url, 'source_text_chars': len(original)},
            output={'model_text_chars': len(bounded), 'truncated': True},
            status='bounded', url=url, pathogen=pathogen,
            metadata={'stage': stage, 'cden_article_max_chars': max_chars,
                      'stored_article_unchanged': True},
        )
        print(f"[{pathogen}] {stage}: bounded model article input "
              f"{len(original):,} -> {len(bounded):,} chars for {url!r}")
    return model_row


def _reduced_context_limit(exc, current_limit):
    """Return a smaller retry limit only for recognized context overflows."""
    message = str(exc).casefold()
    overflow = any(marker in message for marker in (
        'n_keep', 'context length', 'maximum context', 'context window',
        'too many tokens', 'prompt is too long',
    ))
    if not overflow or current_limit <= 4000:
        return None
    return max(4000, current_limit // 2)


def _looks_like_extraction_error(value):
    """Recognize explicit runtime/error text without rejecting normal prose."""
    if not isinstance(value, str):
        return False
    text = value.strip().casefold()
    return any(text.startswith(prefix) for prefix in _EXTRACTION_ERROR_PREFIXES)


# ---------------------------------------------------------------------------
# Alert sourcing: GDELT db replaces the old Google-Alerts-RSS scrape
# ---------------------------------------------------------------------------

def loadAlertsFromGDELT(profile: PathogenProfile, gdelt_config, conn) -> pd.DataFrame:
    """Pulls this virus's relevant, canonical articles out of gdelt_articles
    and reshapes them into the row schema the tabulairity nets expect (title,
    url, text_en, published, pathogen).

    Takes an already-open `conn` rather than managing its own - run_once()
    opens one connection per cycle and reuses it across this call and the
    article_selection step that follows, instead of reconnecting twice.

    Only pulls articles already marked relevant by article_relevance.py
    (relevant_only=True) - articles GDELT's family-level keyword match
    picked up but that turned out to be passing mentions, unrelated stories,
    etc. never reach this pipeline at all.

    Each virus has its own GDELT collection (terms.json is keyed per
    virus), so profile.virus is both the tracker id and the
    search_term filter - no keyword narrowing step.

    Every extraction prompt in the CDENs now reads [text_en] rather than
    [scraped_text]. gdelt_pipeline.query_articles exposes the full translated
    article body (article_data->>'text_en'), not the 1000-char lead_text_en
    used only for syndication matching. We fall back to lead_text_en only if
    text_en is missing. run_once makes a bounded model-facing copy later; the
    full value here remains available for selection and storage.
    """
    # NOTE: no keyword pre-filter here. The family pool is passed through in
    # full (relevant, canonical) and routed to this specific virus by the
    # topNet CDEN's Start node - "does this text describe an active outbreak
    # of [pathogen]?", gated on the per-virus [pathogen]/[clarifier] chat-vars
    # set below. That inference gate is the correct router: it reads the
    # translated article and judges the TARGET pathogen, catching multilingual
    # and variantly-named mentions.
    #
    # The old match_keywords filter ran here instead, matching literal English
    # keywords against raw (often untranslated) text BEFORE the Start node
    # ever saw the article - and so silently discarded most real matches
    # (0 of 273 relevant Filovirus articles for Sudan, 0 of 28 for Dengue),
    # leaving those trackers dark. Removing it lets the Start node do the
    # routing it was always meant to do. Articles for other pathogens in the
    # family are cheaply rejected by that Start node ([no] -> the expensive
    # location/species extraction is never walked), exactly as designed.
    raw = gp.query_articles(
        conn,
        term=profile.family,
        keywords=None,
        # Catch up on retained articles stranded by the lost sampling ledger.
        # Keep the per-cycle budget; no GDELT re-fetch or sampling reset.
        since=pd.Timestamp.utcnow() - pd.Timedelta(days=max(
            profile.lookback_days, int(gdelt_config.get('expiry', profile.lookback_days)))),
        canonical_only=True,
        relevant_only=True,
    )
    if raw.empty:
        return raw

    if 'sampled_by' not in raw.columns:
        raise RuntimeError("query_articles omitted sampled_by; refusing to resample blindly")

    text_en = raw['text_en'].fillna('')
    text_en = text_en.where(text_en != '', raw['lead_text_en'].fillna(''))

    alerts = pd.DataFrame({
        'title': raw['title'],
        'url': raw['url'],
        'text_en': text_en,
        'published': raw['seendate'],
        'domain': raw['domain'],
        'sourcecountry': raw['sourcecountry'],
        'title_language': raw['language'],
        'embedding': raw['embedding'],
        'sampled_by': raw['sampled_by'],
    })
    # The CDENs still read [title_translated] as a separate variable. GDELT
    # doesn't translate titles independently the way the old Google-Alerts
    # scrape did, so this is a straight copy of the source title for now -
    # good enough for English-language sources, but non-English titles will
    # come through untranslated. If that turns out to matter, route it
    # through tb.translateOne the same way gdelt_pipeline.translate_article
    # already handles art['text_en'].
    alerts['title_translated'] = alerts['title']
    # housekeeping_generic.py's publishDataReport() calls into the private
    # countrymappers.py / datascoring.py modules (cm.mapDomainsToCountries /
    # ds.mapScores), which still expect a 'summary_language' column from the
    # old Google-Alerts-RSS schema (populated there by autoTranslate()).
    # GDELT only gives us a language code for the article as a whole, not a
    # separately-translated summary, so this is the same kind of
    # best-available compatibility alias as title_translated above - without
    # it, those calls raise "['summary_language'] not in index" and every
    # upload attempt fails identically (no amount of retrying fixes a
    # missing column).
    alerts['summary_language'] = alerts['title_language']
    # every CDEN's [pathogen] variable is filled from here
    alerts['pathogen'] = profile.name

    # [pathogen_options]: the human-approved canonical pathogen vocabulary
    # (config/remaps.csv, the same table extraction is later normalised
    # against), handed to identify_pathogen so it SELECTS a pathogen by best
    # match instead of free-texting a name that then fragments across spellings
    # and species. The tracker's own pathogen is always included so a sparse
    # master still offers at least that. One value per line keeps the list
    # readable to the model and cheap to extend - approve a canonical in the
    # remap table and it shows up here on the next run, no code change.
    vocab = rm.canonical_vocabulary('strain', extra=[profile.name, profile.virus])
    alerts['pathogen_options'] = "\n".join(f"- {name}" for name in vocab)

    # config/disease_params.csv's per-virus chatVars (e.g. [clarifier]) get
    # broadcast onto every row here, ONCE - tb.walkChatNet returns the full
    # merged varStore at each step, so these persist through the entire
    # article -> location -> species chain automatically without needing
    # to re-merge them at every individual walkChatNet call.
    extra_vars = dparams.get_chat_vars(dparams.load_disease_params(), profile.virus)
    for key, value in extra_vars.items():
        if key not in alerts.columns:
            alerts[key] = value

    alerts = alerts[
        (alerts.text_en != '') &
        (~alerts.text_en.str.lower().str.startswith("error"))
    ].reset_index(drop=True)
    return alerts


# ---------------------------------------------------------------------------
# Chat-net loading. Every pathogen shares the SAME three sheet tabs now that
# the CDENs read a [pathogen] chat-var instead of hardcoding a disease name -
# there's no more "one sheet per pathogen" to keep in sync.
# ---------------------------------------------------------------------------

NET_SHEET_TOP = "Global Pathogen Pipeline"
NET_SHEET_SUBLOC = "Global Pathogen Sublocation Pipeline"
NET_SHEET_SPECIES = "Global Pathogen Animal Pipeline"

_startNet = None
_startNetSource = None

def loadStartNet(topNet):
    """Return a one-node execution view of ``topNet`` for front-filtering.

    This deliberately derives the view from the already-built full CDEN. It
    does not reload the Google Sheet and does not call ``buildChatNet`` a
    second time. NetworkX carries the full graph's metadata (including the
    TabulAIrity visualization id) onto the copied subgraph, so Start triage is
    displayed as activity on the real pathogen network instead of registering
    a disconnected Start-only network in the live visualizer.
    """
    global _startNet, _startNetSource
    if topNet is None or 'Start' not in topNet:
        raise ValueError(f"No 'Start' node found in '{NET_SHEET_TOP}'")
    if _startNet is None or _startNetSource is not topNet:
        _startNet = topNet.subgraph(['Start']).copy()
        _startNetSource = topNet
    return _startNet


def filter_pool_by_start(profile: PathogenProfile, candidates: pd.DataFrame,
                         topNet,
                         max_workers: int = 12, *,
                         max_input_chars: int = 24000) -> pd.DataFrame:
    """Runs the pathogen-specific Start triage across the WHOLE candidate pool
    and returns only the articles it accepts. This is a real filtering stage,
    not just a cache warm-up.

    The pipeline now filters in three tiers, cheapest first:
      1. article_relevance.py - pathogen-AGNOSTIC, once per article ever.
      2. Start node (HERE)    - pathogen-SPECIFIC, once per (article, pathogen),
                                across the whole pool BEFORE clustering.
      3. extraction CDENs     - the expensive part, on the ~20 selected.

    Why this runs before clustering rather than at extraction time: measured
    on a real 646-article Ebola pool, four of the eight largest communities at
    similarity threshold 0.65 were not about Ebola at all (UAE/Iran missile
    strikes, an SADC summit, a Turkish health-ministry statement on SMA, a new
    CDC director). Off-topic articles don't cluster with the outbreak
    coverage, so they land in small clusters and singletons - precisely the
    population the selection reserve exists to protect for emerging signal.
    Filtering them only at extraction time was too late: they had already
    consumed clustering capacity and selection slots.

    Walks a Start-only view of the full top net (see loadStartNet), so this is
    exactly one model call per article and can never touch a downstream
    extraction node. Because
    tabulairity keys its cache on that node's rendered prompt, the verdict
    cached here is the one run_once's full topNet walk reads later - so Start
    hits cache during extraction too, and surviving articles never pay twice.

    runAsync=False keeps each article to a single in-flight call, so the
    thread pool is the only source of concurrency and exactly `max_workers`
    generations are in flight (walkChatNet's async path would otherwise fan
    out via its own internal semaphore on top of the pool).

    Fails OPEN: if the Start call errors for an article (timeout, malformed
    response, backend hiccup) that article is KEPT, not dropped. A transient
    inference fault must never silently delete a potential outbreak report
    from the pool; the extraction walk re-runs Start on it anyway and triages
    it out properly there if it really is irrelevant.

    These verdicts are NOT written to sampled_by - an article triaged out here
    was never extracted, so it stays eligible and is simply re-checked (from
    cache, instantly) on later cycles.
    """
    if candidates is None or candidates.empty:
        return candidates

    startNet = loadStartNet(topNet)
    chatFx = {
        'cleanList': lambda x, y: cleanList(x),
        'getCountryName': lambda x, y: getCountryName(x),
    }

    def _verdict(row):
        try:
            input_limit = max_input_chars
            while True:
                r = _model_input_row(
                    row, input_limit, 'start_filter', profile.name)
                try:
                    result = au.walk_chat_net(
                        tb, startNet, audit_stage='start_filter',
                        audit_pathogen=profile.name, varStore=r, fxStore=chatFx,
                        verbosity=0, runAsync=False)
                    # 1.4 returns node failures in the result envelope as well
                    # as raising some walk failures. Never turn an error into NO.
                    if result.get('success') is False or result.get('Start') not in ('yes', 'no'):
                        raise RuntimeError(f"Start did not return a verdict: {result.get('errors', [])}")
                    return row['url'], (result.get('Start') == 'yes')
                except Exception as e:
                    reduced = _reduced_context_limit(e, input_limit)
                    if reduced is None:
                        raise
                    print(f"[{profile.virus}] front-filter: LM context overflow; "
                          f"retrying {row.get('url')!r} at {reduced:,} chars")
                    input_limit = reduced
        except Exception as e:
            au.record('start_filter', input={'url': row.get('url'), 'text_en': row.get('text_en')},
                      output={'kept': True, 'exception_type': type(e).__name__, 'message': str(e)},
                      status='fallback', url=row.get('url'), pathogen=profile.name,
                      metadata={'reason': 'production fail-open policy'})
            print(f"[{profile.virus}] front-filter: Start failed on "
                  f"{row.get('url')!r}, keeping it: {e}")
            return row['url'], True   # fail open - see docstring

    total = len(candidates)
    print(f"[{profile.virus}] front-filter: triaging {total} relevant article(s) "
          f"against this pathogen at {max_workers} concurrent "
          f"(cached verdicts return immediately)...")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        verdicts = dict(pool.map(_verdict,
                                 (row for _, row in candidates.iterrows())))

    kept = candidates[candidates['url'].map(verdicts).fillna(True)].reset_index(drop=True)
    print(f"[{profile.virus}] front-filter: {len(kept)}/{total} article(s) are about "
          f"this pathogen ({total - len(kept)} triaged out before clustering).")
    return kept



# ---------------------------------------------------------------------------
# Nested CDEN composition (TabulAIrity 1.4.0)
# ---------------------------------------------------------------------------

NESTED_WORKERS = 12
_nested_source_nets = None
_nested_built_nets = None


def _strict_list(response, variables):
    """Preserve the flat string-list contract at each fan-out producer."""
    value = cleanList(response)
    if not isinstance(value, list) or any(
            not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError("Expected a flat list of non-empty strings")
    return value


def _location_items(response, variables):
    # Read the actual producer value, not its string rendering.
    items = variables.get('extract_locations')
    if not isinstance(items, list) or any(
            not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError("extract_locations must be a flat list of strings")
    unique = {}
    for item in items:
        location = applyReplacers(item, locationReplacers)
        key = _location_key(location)
        if key:
            unique.setdefault(key, location)
    return list(unique.values())


def _hosts_allowed(response, variables):
    return not _looks_like_extraction_error(variables.get('sublocation_text'))


def _nested_fx():
    return {
        'cleanList': tb.parallelFx(lambda text, variables: cleanList(text)),
        'getCountryName': tb.parallelFx(lambda text, variables: getCountryName(text)),
        'pathogenStrictList': tb.parallelFx(_strict_list),
        'pathogenLocations': tb.parallelFx(_location_items),
        'pathogenHostsAllowed': tb.parallelFx(_hosts_allowed),
    }


def _bind_item(net, variable, expansion, start_key):
    inputs = tb.buildChatNet(pd.DataFrame([
        {'type': 'node', 'key': 'Start', 'fx': 'pass', 'prompt': 'recall:'},
        {'type': 'node', 'key': variable, 'fx': 'pass',
         'prompt': f'recall: [{expansion}_item]'},
        {'type': 'edge', 'key': f'Start-{variable}', 'fx': 'null'},
    ]), show=False)
    return tb.nestChatNets(inputs, net, variable, startKey=start_key)


def _append_expansion(net, source, child, output, edge_fx='null'):
    expansion = tb.buildChatNet(pd.DataFrame([{
        'type': 'node', 'key': 'Start', 'fx': 'expandIterable',
        'prompt': f'recall: [{source}]',
        # Keep diagnostic envelopes so failed siblings cannot silently retire
        # the entire article. Projection below emits only successful children.
        'fx_params': {'chatNet': child, 'concurrency': NESTED_WORKERS,
                      'on_error': 'keep'},
    }]), show=False)
    combined = tb.nestChatNets(net, expansion, source,
                               startKey=output, edgeFx=edge_fx)
    if edge_fx == 'pathogenHostsAllowed':
        for edge in combined[source][output].values():
            edge['prompt'] = 'recall: [sublocation_text]'
    # Static, pure trees can start children on their actual input dependencies.
    # The walker joins late parent annotations into completed rows at the end.
    # Keep conservative ordering if a Sheet later adds an opaque variable writer
    # or dynamic template that cannot be proved safe for early inheritance.
    if tb.chatNetInputKeys(combined, _nested_fx()) is not None:
        combined.nodes[output]['fx_params']['inherit_parent'] = 'join'
    else:
        combined.graph['forced_dependencies'].extend(
            (node, output) for node in net if node != source)
    return combined


def buildNestedPathogenNets(top_net, subloc_net, species_net):
    """Compose copies, preserving all Sheet prompts, models and gate edges.

    Articles remain sequential. Location and host expansions share the outer
    walk's 12 inference slots, including the national-fallback walks.
    """
    for name in ('nestChatNets', 'parallelFx', 'expandIterable', 'chatNetInputKeys'):
        if not callable(getattr(tb, name, None)):
            raise RuntimeError(
                "Nested pathogen extraction requires TabulAIrity 1.4.0 "
                "with parent-result joins (1.4.0.dev14 or newer)")
    top, locations, hosts = map(deepcopy, (top_net, subloc_net, species_net))
    for graph, required in ((top, ('Start', 'extract_locations')),
                            (locations, ('Start', 'species_affected', 'extract_country',
                                         'sublocation_text')),
                            (hosts, ('Start',))):
        missing = set(required) - set(graph)
        if missing:
            raise ValueError(f"CDEN missing required nodes: {sorted(missing)}")
    internal = {'location', 'host_species', 'location_rows', 'host_rows',
                'location_start', 'host_start', 'location_items'}
    collision = internal & (set(top) | set(locations) | set(hosts))
    if collision:
        raise ValueError(f"CDEN keys collide with nesting adapters: {sorted(collision)}")

    top.nodes['extract_locations']['fx'] = 'pathogenStrictList'
    locations.nodes['species_affected']['fx'] = 'pathogenStrictList'
    hosts = _bind_item(hosts, 'host_species', 'host_rows', 'host_start')
    locations = _bind_item(locations, 'location', 'location_rows', 'location_start')
    locations = _append_expansion(
        locations, 'species_affected', hosts, 'host_rows', 'pathogenHostsAllowed')

    items = tb.buildChatNet(pd.DataFrame([{
        'type': 'node', 'key': 'Start', 'fx': 'pathogenLocations',
        'prompt': 'recall: [extract_locations]',
    }]), show=False)
    top = tb.nestChatNets(top, items, 'extract_locations', startKey='location_items')
    article_net = _append_expansion(top, 'location_items', locations, 'location_rows')

    # A second reusable entry graph runs newly discovered countries through
    # the exact same location/host CDENs; no verifier bypass or synthetic rows.
    fallback = tb.buildChatNet(pd.DataFrame([{
        'type': 'node', 'key': 'Start', 'fx': 'pass', 'prompt': 'recall:',
    }, {
        'type': 'node', 'key': 'location_rows', 'fx': 'expandIterable',
        'prompt': 'recall: [_country_locations]',
        'fx_params': {'chatNet': locations, 'concurrency': NESTED_WORKERS,
                      'on_error': 'keep'},
    }, {'type': 'edge', 'key': 'Start-location_rows', 'fx': 'null'}]), show=False)
    return article_net, fallback


def _get_nested_nets(nets):
    global _nested_source_nets, _nested_built_nets
    if (_nested_source_nets is None or
            any(a is not b for a, b in zip(nets, _nested_source_nets))):
        _nested_built_nets = buildNestedPathogenNets(*nets)
        _nested_source_nets = tuple(nets)
    return _nested_built_nets


def _nested_errors(result):
    """Collect failures even when a parent expansion itself succeeded."""
    errors = list(result.get('errors') or [])
    if result.get('success') is False and not errors:
        errors.append({'walk': 'unsuccessful without an error message'})
    for field in ('location_rows', 'host_rows'):
        errors.extend(result.get(field + '_expansion_errors') or [])
        for child in result.get(field) or []:
            errors.extend(_nested_errors(child))
    return errors


def _host_result_rows(locations, source_row, profile):
    internal = {'location_start', 'host_start', 'location_rows', 'host_rows',
                'location_items', '_country_locations',
                'embedding', 'sampled_by'}
    for location in locations:
        au.record('cden_sublocation',
                  input={'url': source_row.get('url'), 'location': location.get('location')},
                  output={k: v for k, v in location.items() if k != 'host_rows'},
                  status='error' if _nested_errors(location) else 'success',
                  url=source_row.get('url'), pathogen=profile.name,
                  metadata={'visibility': 'nested returned variables; raw prompts omitted'})
        # A sibling annotation (e.g. score_excerpt) can fail after the graph
        # has admitted and completed healthy host branches. The location-wide
        # success flag describes all nodes, not the validity of each child.
        # Keep successful children; _nested_errors still prevents retirement.
        for host in location.get('host_rows') or []:
            au.record('cden_species',
                      input={'location': location.get('location'),
                             'host_species': host.get('host_species')},
                      output=host, status='error' if _nested_errors(host) else 'success',
                      url=source_row.get('url'), pathogen=profile.name,
                      metadata={'visibility': 'nested returned variables; raw prompts omitted'})
            if host.get('success') is False:
                continue
            row = {key: value for key, value in host.items()
                   if key not in internal and '-' not in key
                   and not key.endswith(('raw', '_prompt', '_item', '_expansion_errors'))}
            row['Start'] = host.get('host_start')
            row['pathogen'] = profile.name
            row['text_en'] = source_row.get('text_en')
            yield row


def _print_extraction_trace(profile, source_row, result, locations, rows, errors):
    """Expose gate decisions without adding or changing any filtering gate."""
    if os.environ.get('OSIN_EXTRACTION_TRACE', '').strip().lower() not in ('1', 'true', 'yes', 'on'):
        return
    hosts = [host for location in locations for host in location.get('host_rows') or []]
    print(f"[{profile.virus}] extraction trace: Start={result.get('Start')!r}; "
          f"locations={len(result.get('location_items') or [])}; "
          f"location_walks={len(locations)}; host_walks={len(hosts)}; "
          f"rows={len(rows)}; incomplete={bool(errors)}; url={source_row.get('url')!r}")
    for location in locations:
        children = location.get('host_rows') or []
        successful = [host for host in children if host.get('success') is not False]
        if not successful or location.get('success') is False:
            gates = ', '.join(
                f"{key}={location[key]!r}" if key in location else f"{key}=not run"
                for key in ('verify_location', 'verify_event_time', 'verify_numeric_support'))
            species = (repr(location['species_affected']) if 'species_affected' in location
                       else 'not run')
            print(f"[{profile.virus}] location trace: {location.get('location')!r}; "
                  f"{gates}; species={species}; healthy_hosts={len(successful)}; "
                  f"errors={location.get('errors') or []}")
        for host in children:
            if (host.get('success') is False or not _node_is_yes(host.get('host_start'))
                    or ('verify_current_impact' in host and
                        not _node_is_yes(host.get('verify_current_impact')))):
                print(f"[{profile.virus}] host trace: {location.get('location')!r}/"
                      f"{host.get('host_species')!r}; Start={host.get('host_start')!r}; "
                      f"verify_current_impact={host.get('verify_current_impact', 'not run')!r}; "
                      f"errors={host.get('errors') or []}")


def _extract_nested_article(row, profile, nested_nets, max_chars):
    article_net, fallback_net = nested_nets
    fx = _nested_fx()
    input_limit = max_chars
    while True:
        model_row = _model_input_row(row, input_limit, 'cden_top', profile.name)
        try:
            result = au.walk_chat_net(
                tb, article_net, audit_stage='cden_top', audit_pathogen=profile.name,
                varStore=model_row, fxStore=fx, verbosity=0, runAsync=True,
                numWorkers=NESTED_WORKERS, tolerant=True)
            errors = _nested_errors(result)
        except Exception as exc:
            errors = [{'walk': str(exc)}]
            result = {'success': False, 'errors': errors}
        reduced = _reduced_context_limit(str(errors), input_limit) if errors else None
        if reduced is not None:
            print(f"[{profile.virus}] extraction: context overflow; retrying "
                  f"{row.get('url')!r} at {reduced:,} chars")
            input_limit = reduced
            continue
        break

    if result.get('Start') not in ('yes', 'no'):
        errors.append({'Start': 'missing or invalid verdict'})
    locations = list(result.get('location_rows') or [])
    seen = {_location_key(value) for value in result.get('location_items') or []}
    wave = locations
    # Preserve the existing country fallback, including countries discovered by
    # a fallback walk, with the same per-article de-duplication and error guard.
    while wave:
        countries = {}
        for location in wave:
            if _looks_like_extraction_error(location.get('sublocation_text')):
                continue
            country = _country_candidate(location.get('extract_country'))
            key = _location_key(country) if country else ''
            if key and key not in seen:
                countries.setdefault(key, country)
        if not countries:
            break
        seen.update(countries)
        variables = {k: v for k, v in result.items()
                     if k not in ('location_rows', 'location_rows_expansion_errors',
                                  'success', 'errors')}
        variables['_country_locations'] = list(countries.values())
        try:
            fallback = au.walk_chat_net(
                tb, fallback_net, audit_stage='cden_top', audit_pathogen=profile.name,
                varStore=variables, fxStore=fx, verbosity=0, runAsync=True,
                numWorkers=NESTED_WORKERS, tolerant=True)
            errors.extend(_nested_errors(fallback))
            wave = list(fallback.get('location_rows') or [])
        except Exception as exc:
            errors.append({'country_fallback': str(exc)})
            break
        locations.extend(wave)

    rows = list(_host_result_rows(locations, row, profile))
    _print_extraction_trace(profile, row, result, locations, rows, errors)
    if errors:
        au.record('cden_top', input={'url': row.get('url')},
                  output={'errors': errors, 'rows_retained': len(rows)},
                  status='error', url=row.get('url'), pathogen=profile.name)
        print(f"[{profile.virus}] extraction incomplete for {row.get('url')!r}; "
              "keeping successful rows and leaving article eligible for retry.")
    return rows, not errors



def loadPathogenNets():
    """Loads the three extraction CDENs from Google Sheets."""
    topNet = tb.buildChatNet(gs.gSheetToDf(NET_HOME, NET_SHEET_TOP, tb.config), show=False)
    sublocNet = tb.buildChatNet(gs.gSheetToDf(NET_HOME, NET_SHEET_SUBLOC, tb.config), show=False)
    speciesNet = tb.buildChatNet(gs.gSheetToDf(NET_HOME, NET_SHEET_SPECIES, tb.config), show=False)
    return topNet, sublocNet, speciesNet


# ---------------------------------------------------------------------------
# One full extraction pass for one pathogen
# ---------------------------------------------------------------------------

_primed_viruses = set()  # tracks which viruses have already done their
                          # on-resume republish this process lifetime


def run_once(profile: PathogenProfile, gdelt_config, nets=None) -> pd.DataFrame:
    """Runs a single daily extraction cycle for one pathogen and returns the
    resulting per-host-species DataFrame (already merged into flat files and
    uploaded to that pathogen's Google Sheet by housekeeping_generic)."""

    os.makedirs(profile.report_dir, exist_ok=True)
    picklePath = os.path.join(profile.report_dir, "FullRan.pickle")

    # On first call for this virus in this process (e.g. right after a
    # restart), republish whatever was last saved to disk so flat
    # files/Google Sheets reflect the latest known state even if this run
    # finds nothing new. Only needs to happen once per process, not every
    # cycle - repeating it on every call would just re-upload identical data.
    if profile.virus not in _primed_viruses:
        _primed_viruses.add(profile.virus)
        if os.path.exists(picklePath):
            alertsBySubloc = pd.read_pickle(picklePath)
            hk.splitAndMergeReports(alertsBySubloc, profile,
                                    expiry_days=gdelt_config.get('expiry'))

    # One connection, used for the article pull - closed before the
    # (potentially long-running, local-LLM-bound) extraction loop below,
    # since nothing after this point touches the DB again. select_articles
    # no longer takes a connection: it reads only cached embeddings from the
    # candidates frame (all embedding I/O now lives in gdelt_pipeline), so it
    # needs no DB handle of its own.
    conn = gp.init_db(gdelt_config)
    try:
        candidates = loadAlertsFromGDELT(profile, gdelt_config, conn)
        if candidates.empty:
            print(f"[{profile.virus}] No relevant GDELT articles this cycle.")
            return pd.DataFrame()
    finally:
        conn.close()

    # Resolve the full CDENs before making the Start-only execution view.
    # The orchestrator normally supplies these already-loaded graphs; direct
    # pathogen_pipeline.py runs load them here once.
    topNet, sublocNet, speciesNet = nets if nets else loadPathogenNets()

    # Tier 2: pathogen-specific triage across the WHOLE pool, before the
    # similarity graph is built, so off-topic articles never consume
    # clustering capacity or selection slots.
    model_input_chars = int(gdelt_config.get('cden_article_max_chars', 24000))
    candidates = filter_pool_by_start(
        profile, candidates, topNet, max_input_chars=model_input_chars)
    if candidates.empty:
        print(f"[{profile.virus}] No articles about this pathogen this cycle.")
        return pd.DataFrame()

    viableAlerts = asel.select_articles(profile, candidates, gdelt_config)

    # embedding was only needed for article_selection's graph construction -
    # drop it now so it doesn't ride along into every downstream CSV/report.
    viableAlerts = viableAlerts.drop(columns=['embedding', 'sampled_by'], errors='ignore')

    nAlerts = len(viableAlerts)
    if nAlerts == 0:
        print(f"[{profile.virus}] Nothing new to sample this cycle "
              f"({len(candidates)} relevant articles, all already sampled).")
        return pd.DataFrame()

    nested_nets = _get_nested_nets((topNet, sublocNet, speciesNet))
    hostSpeciesResults = []
    completed_urls = set()  # only fully completed articles are retired
    for index, row in viableAlerts.iterrows():
        print(f'[{profile.virus} {index}/{nAlerts}]', row['title'], row['url'])
        rows, complete = _extract_nested_article(
            row, profile, nested_nets, model_input_chars)
        for host_result in rows:
            print(f"\t{host_result.get('location')}\t{host_result.get('host_species')}")
        print()
        hostSpeciesResults.extend(rows)
        if complete:
            completed_urls.add(row['url'])

    # Successful negative gates count as completed; inference failures do not.
    # Healthy siblings can still publish while failed articles remain retryable.
    if completed_urls:
        try:
            conn_mark = gp.init_db(gdelt_config)
            try:
                asel.save_sampled(conn_mark, profile, completed_urls)
            finally:
                conn_mark.close()
        except Exception as e:
            print(f"[{profile.virus}] Warning: could not mark {len(completed_urls)} "
                  f"article(s) as sampled - they may be reselected next cycle: {e}")

    if not hostSpeciesResults:
        print(f"[{profile.virus}] No extractable rows this cycle; "
              f"{len(completed_urls)} article(s) completed, "
              f"{nAlerts - len(completed_urls)} incomplete and eligible for retry.")
        return pd.DataFrame()

    alertsBySubloc = pd.DataFrame(hostSpeciesResults)

    if 'pathogen' not in alertsBySubloc.columns:
        alertsBySubloc['pathogen'] = profile.name
        print(f"[{profile.virus}] WARNING: restored missing pathogen context "
              "on network output rows.")
    else:
        alertsBySubloc['pathogen'] = alertsBySubloc['pathogen'].fillna(profile.name)

    for primary, secondary in extractorMapper.items():
        # Each row is one host; animal-specific prompts feed the shared
        # outcome columns even when this batch contains no human rows.
        if secondary not in alertsBySubloc.columns:
            continue
        if primary not in alertsBySubloc.columns:
            alertsBySubloc[primary] = alertsBySubloc[secondary]
        else:
            alertsBySubloc[primary] = alertsBySubloc[primary].fillna(alertsBySubloc[secondary])
    toDrop = [c for c in list(extractorMapper.values()) + ['human_host', 'animal_host']
              if c in alertsBySubloc.columns]
    alertsBySubloc = alertsBySubloc.drop(toDrop, axis=1)

    # Cross-location bleed screen: with every sibling location of each article
    # now in one frame (grouped by url), label rows whose figures look
    # cross-attributed - a neighbour's counts carried onto this location by the
    # per-location narrative step. Deterministic, additive (a `location_flag`
    # column), and non-destructive: flagged rows are kept and published with
    # their label so the suspicion is visible rather than silently dropped.
    alertsBySubloc = hk.annotate_location_bleed(alertsBySubloc)
    au.frame('validation', alertsBySubloc, pathogen=profile.name,
             metadata={'boundary': 'post-extraction location bleed flags; rows preserved'})
    print(f"[{profile.virus}] {hk.summarize_location_bleed(alertsBySubloc)}")

    alertsBySubloc.to_pickle(picklePath)

    uploaded = False
    uploadAttempts = 0
    while not uploaded and uploadAttempts != 5:
        try:
            hk.splitAndMergeReports(alertsBySubloc, profile,
                                    expiry_days=gdelt_config.get('expiry'))
            uploaded = True
        except Exception as e:
            print(f"[{profile.virus}] Upload attempt #{uploadAttempts} failed, retrying...\n\t{e}")
            uploadAttempts += 1

    return alertsBySubloc


def main():
    if len(sys.argv) < 2:
        print("Usage: python pathogen_pipeline.py <virus> [config_file]")
        print("  <virus> must match a 'virus' row in pathogen_profiles.csv, e.g. 'Nipah' or 'Ebola Virus'")
        raise SystemExit(1)

    virus = sys.argv[1]
    gdelt_config_path = sys.argv[2] if len(sys.argv) > 2 else "config/config.txt"

    profile = get_profile(virus)
    gdelt_config = gp.parse_config(gdelt_config_path)
    if not gdelt_config:
        print("Failed to load GDELT config. Aborting.")
        raise SystemExit(1)

    run_once(profile, gdelt_config)
    print(f"[{profile.virus}] TASK COMPLETE")


if __name__ == "__main__":
    main()
