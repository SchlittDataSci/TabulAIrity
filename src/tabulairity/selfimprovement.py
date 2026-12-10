"""Prompt self-improvement: rewrite a prompt and keep the rewrites that score better."""

import random
import time
from dataclasses import dataclass

import pandas as pd

from . import core as tb


verbosity = 1

_REWRITE_ATTEMPTS = 20
_ENGINEER_PERSONA = "You are an experienced prompt engineer."
_REVIEWER_PERSONA = "You review why language-model prompts fail."
_ANALYST_PERSONA = "You analyse instructions written for language models."


def getSeedParams(randomize, model):
    """Sampling variation for one request, as ``(seed, noteForPrompt)``.

    Models that accept a seed get a random one. Gemini models do not, so they
    get a random note to place in the prompt text instead. With ``randomize``
    off, neither is used.
    """
    if not randomize:
        return None, ""
    draw = random.randrange(10_000)
    if model.startswith("gemini"):
        return None, f"(variation {draw})"
    return draw, ""


def getEvaluatorNet(supervisor="gemma4:26b", script=None):
    """Local default evaluator; optionally pass your own CDEN DataFrame."""
    if script is None:
        script = pd.DataFrame(
            [
                {
                    "type": "node",
                    "key": "Start",
                    "fx": "getYN",
                    "tokens": 256,
                    "persona": "Evaluate the proposed answer against the supplied instructions and evidence.",
                    "prompt": "Does this answer obey the prompt and avoid unsupported information? Return exactly yes or no.\nPrompt: [preppedPrompt]\nAnswer: [answer]",
                },
                {"type": "edge", "key": "Start-Explain error", "fx": "isNo"},
                {
                    "type": "node",
                    "key": "Explain error",
                    "fx": "pass",
                    "tokens": 2000,
                    "persona": "Identify only defects visible in the supplied prompt and answer.",
                    "prompt": "Explain the observable error without inventing evidence.\nPrompt: [preppedPrompt]\nAnswer: [answer]",
                },
            ]
        )
    else:
        script = script.copy()
    script["model"] = supervisor
    return tb.buildChatNet(script)


def _guidance(*parts):
    """Join optional background text into one paragraph, skipping empty parts."""
    return " ".join(part.strip() for part in parts if part and part.strip())


def _rewriteRequest(prompt, persona, guidance, note):
    background = f"\nWhat the prompt is for, and how it has failed so far:\n{guidance}\n" if guidance else ""
    return f"""You are improving a prompt that is sent to a language model as its user message.

It runs under this system message:
{persona}
{background}
Write a revised prompt that:
- gets the model to return only the requested data, cleanly and in a consistent structure;
- states plainly what the answer must contain and what it must leave out, including markdown, explanations and commentary;
- keeps every placeholder written in square brackets exactly as written, and adds no new ones;
- keeps the whole purpose of the original prompt.

Reply with the revised prompt text alone, with no preamble, notes or surrounding quotation marks. {note}

Original prompt:
{prompt}"""


def _personaRequest(prompt, persona, guidance, note):
    background = f"\nBackground: {guidance}\n" if guidance else ""
    return f"""Below is a prompt and the system message it currently runs under. Suggest the system message that will make a language model follow this prompt most reliably. If the current one already does that, return it unchanged.

Current system message:
{persona}
{background}
Prompt:
{prompt}

Reply with the system message text alone, with no preamble or commentary. {note}"""


def rewritePrompt(
    prompt,
    persona,
    model,
    rewritePersona=False,
    intentPrompt=None,
    errorSummary=None,
    randomize=True,
):
    """Ask ``model`` for an improved ``prompt``, and optionally a new ``persona``.

    A candidate is accepted only if it uses exactly the same bracket variables
    as the original and an intent check agrees it still serves
    ``intentPrompt``. Returns ``(prompt, persona)``; raises ValueError when
    none of 20 candidates is accepted.
    """
    required = set(tb.extractChatVars(prompt))
    intent = (intentPrompt or "").strip()
    guidance = _guidance(intentPrompt, errorSummary)
    problem = None
    for _ in range(_REWRITE_ATTEMPTS):
        seed, note = getSeedParams(randomize, model)
        candidate = tb.askChatQuestion(
            _rewriteRequest(prompt, persona, guidance, note), _ENGINEER_PERSONA, model=model, seed=seed
        )
        if set(tb.extractChatVars(candidate)) != required:
            problem = "retain chatvars"
        elif not validatePromptIntent(candidate, intent, model):
            problem = "preserve intent"
        else:
            break
    else:
        raise ValueError(f"Rewritten prompts failed to {problem} after {_REWRITE_ATTEMPTS} attempts.")

    if not rewritePersona:
        return candidate, persona
    seed, note = getSeedParams(randomize, model)
    newPersona = tb.askChatQuestion(
        _personaRequest(candidate, persona, guidance, note), _ENGINEER_PERSONA, model=model, seed=seed
    )
    return candidate, newPersona


def summarizeErrors(errors, intent, model):
    """Condense logged evaluation errors into a short diagnosis and one suggested fix."""
    seed, note = getSeedParams(True, model)
    request = f"""Each line below describes one way a prompt's answers were judged wrong.

{errors}

In two or three sentences, say what these failures have in common, then give one concrete change to the prompt that would prevent them. The change must stay consistent with the prompt's purpose:
{intent}

Write plain sentences with no headings, lists or quotation marks. {note}"""
    summary = tb.askChatQuestion(request, _REVIEWER_PERSONA, model=model, seed=seed)
    return " ".join(summary.split())


def evaluateAnswer(originalPrompt, persona, varsIn, model, evaluatorNet):
    """Answer one test row with the prompt and have ``evaluatorNet`` judge the answer.

    Returns ``(correct, explanation, seconds)``. The explanation is the
    evaluator's "Explain error" output when the answer is judged wrong. Any
    exception counts as a wrong answer with no explanation.
    """
    began = time.perf_counter()
    elapsed = 0.0
    try:
        filled = tb.insertChatVars(originalPrompt, varsIn)
        answer = tb.askChatQuestion(filled, persona, model=model, tokens=4000)
        elapsed = time.perf_counter() - began
        verdict = tb.walkChatNet(
            evaluatorNet,
            varStore={**dict(varsIn), "preppedPrompt": filled, "answer": answer},
            verbosity=verbosity,
        )
        if tb.ynToBool(verdict["Start"]):
            return True, None, elapsed
        return False, verdict["Explain error"], elapsed
    except Exception as exc:
        print(f"[Prompt iteration] Evaluation failed: {type(exc).__name__}: {exc}")
        return False, None, elapsed


def extractIntent(prompt, model):
    """Describe, in two or three sentences, what ``prompt`` is meant to achieve."""
    request = f"""Read the prompt below and explain its purpose in two or three sentences: the result it asks for, the setting it will be used in, and any subject-matter requirements a good answer must respect. Describe the goal, not just the output format. Begin with "This prompt is meant to" and add nothing else.

Prompt:
{prompt}"""
    return tb.askChatQuestion(request, _ANALYST_PERSONA, model=model)


def validatePromptIntent(prompt, intent, model="gemma4:26b"):
    evaluatorPrompt = """You are an intent–prompt alignment classifier. You will receive:

1. **Intent statement** – a description of the user's desired goal, constraints, boundaries, or outcomes.
2. **Prompt statement** – the actual prompt the user intends to provide to an AI system.

Your task is to determine whether the prompt statement **faithfully follows, reflects, and remains consistent with the full intent expressed**. This includes both explicit instructions and implicit meaning.

### Interpretation rules
- Consider the **entire** intent, not just surface keywords.
- Identify the user’s **goal**, **tone**, **scope**, **format requirements**, and any **limitations or exclusions** expressed in the intent.
- Determine whether the prompt:
  - Accurately attempts to achieve the described goal.
  - Remains within the boundaries and constraints of the intent.
  - Maintains the correct domain, topic, or purpose.
  - Does not introduce major deviations, contradictions, or irrelevant objectives.
  - Does not omit any *critical* requirement from the intent.
- Minor differences in wording or style are acceptable **as long as** the core intent is preserved.

### Output rules
- Respond **only** with `"yes"` if the prompt broadly aligns with the user’s intent as a whole.
- Respond **only** with `"no"` if the prompt does not align, includes contradictions, or misses essential parts of the intent.
- Provide **no explanations, no reasoning, and no additional text** of any kind.

**Inputs:**
Intent: [intent]
Prompt: [prompt]

**Output:**
"yes" or "no"\n"""
    evaluatorPrompt = tb.insertChatVars(
        evaluatorPrompt, {"intent": intent, "prompt": prompt}
    )
    intentCheck = tb.askChatQuestion(
        evaluatorPrompt, "You are a classifier.", model=model
    )

    result = {"yes": True, "no": False}[tb.getYN(intentCheck)]
    return result


@dataclass
class _Trial:
    """How one prompt and persona performed across the test rows."""

    score: float
    seconds: float
    errors: list


def _runTrial(prompt, persona, testDf, model, evaluatorNet):
    outcomes = [evaluateAnswer(prompt, persona, row, model, evaluatorNet) for _, row in testDf.iterrows()]
    count = len(outcomes)
    return _Trial(
        score=sum(correct for correct, _, _ in outcomes) / count,
        seconds=sum(seconds for _, _, seconds in outcomes) / count,
        errors=[explanation for _, explanation, _ in outcomes if explanation is not None],
    )


def _bulleted(errors):
    """One bullet per distinct error, in the order first seen."""
    return "\n".join(f"* {error}" for error in dict.fromkeys(errors))


def iteratePrompt(
    bestPrompt, bestPersona, testDfIn, model, depth=20, intent=None, supervisor=None
):
    """Improve a prompt against labelled test rows by repeated rewriting.

    Each round asks ``supervisor`` (default ``model``) for a rewrite guided by
    the prompt's intent and its current failures, scores the rewrite on every
    row of ``testDfIn`` using ``model``, and keeps it only if it scores higher.
    Stops after ``depth`` rounds or once every row passes. Returns a DataFrame
    with one row per round: the best prompt, intent, persona, score and mean
    answer time so far, and the round number (0 is the starting prompt).
    """
    if len(testDfIn) == 0:
        raise ValueError("Prompt iteration requires at least one evaluation row")
    supervisor = supervisor or model
    evaluatorNet = getEvaluatorNet(supervisor)
    if intent is None:
        intent = extractIntent(bestPrompt, supervisor)
        print("Inferred intent:", intent)

    testDf = testDfIn.copy(deep=True)
    unmatched = set(tb.extractChatVars(bestPrompt)) - set(testDf.columns)
    if unmatched:
        print(f"Warning: the prompt uses variables with no matching test column: {sorted(unmatched)}")

    best = _runTrial(bestPrompt, bestPersona, testDf, model, evaluatorNet)
    startingScore = best.score
    history = []

    def record(roundNumber):
        history.append({"prompt": bestPrompt, "intent": intent, "persona": bestPersona,
                        "score": best.score, "time": best.seconds, "iteration": roundNumber})

    record(0)
    feedback = _bulleted(best.errors) or "No errors were logged."
    for roundNumber in range(1, depth + 1):
        if best.score == 1:
            break
        print(f"\nModel: {model}\nRound: {roundNumber}\nBest prompt: {bestPrompt}\n")
        candidatePrompt, candidatePersona = rewritePrompt(
            bestPrompt, bestPersona, supervisor, intentPrompt=intent, errorSummary=feedback
        )
        trial = _runTrial(candidatePrompt, candidatePersona, testDf, model, evaluatorNet)
        print(f"Model: {model}   best score: {best.score:.2f}   candidate score: {trial.score:.2f}")
        if trial.score > best.score:
            best, bestPrompt, bestPersona = trial, candidatePrompt, candidatePersona
        record(roundNumber)
        if best.score < 1 and roundNumber < depth:
            diagnosis = (summarizeErrors(_bulleted(best.errors), intent, supervisor)
                         if best.errors else "No explanations were logged.")
            feedback = f"The current prompt answers {best.score:.0%} of test rows correctly. {diagnosis}"
            print(feedback)

    if best.score == 1:
        print("Every test row passed; returning the finished prompt and persona.")
    else:
        print(f"Rounds complete. Starting score: {startingScore:.2f}   final score: {best.score:.2f}")
    return pd.DataFrame(history)



# Local workbench helpers. Every inference call goes through TabulAIrity.
import ast
import json

DEFAULT_MODEL = "gemma4:26b"

# Synthetic, deliberately unrelated to the user's private research pipelines.
SCHEMA_EXAMPLE = {
    "nodes": [
        {
            "key": "Start",
            "prompt": "recall: ready",
            "persona": "",
            "fx": "pass",
            "tokens": 1,
        },
        {
            "key": "category",
            "prompt": "Classify this library book description: [text]. Return one category.",
            "persona": "You classify books from supplied evidence.",
            "fx": "pass",
            "tokens": 128,
        },
    ],
    "edges": [{"source": "Start", "target": "category", "fx": "null"}],
}


def _structured(
    prompt,
    model,
    validate,
    *,
    tokens=8192,
    attempts=2,
    extra_params=None,
    workflow=None,
    workflow_vars=None,
    fxStore=None,
    observer=None,
):
    """Bounded repair iteration; include observable validation feedback."""
    feedback = ""
    for attempt in range(attempts):
        if observer is not None:
            observer(
                {
                    "event": "workflow_attempt",
                    "attempt": attempt + 1,
                    "attempts": attempts,
                }
            )
        from .workbench import graph_from_network

        selected = workflow or {
            "nodes": [
                {
                    "key": "Start",
                    "prompt": "[request]\n[validation_feedback]",
                    "persona": "You develop small evidence-grounded projects. Return only the requested JSON object.",
                    "fx": "insertJson",
                    "tokens": tokens,
                    "model": "[assistant_model]",
                }
            ],
            "edges": [],
            "result_nodes": ["Start"],
        }
        graph = graph_from_network(selected)
        for _, data in graph.nodes(data=True):
            if data.get("extra_params") is None:
                data["extra_params"] = extra_params
        variables = {
            "request": prompt,
            "validation_feedback": feedback,
            "assistant_model": model,
            "supervisor_model": model,
        } | (workflow_vars or {})
        walked = tb.walkChatNet(
            graph,
            fxStore=fxStore,
            varStore=variables,
            runAsync=True,
            numWorkers=2,
            verbosity=0,
            observer=observer,
        )
        result = next(
            (walked[k] for k in selected.get("result_nodes", ["Start"]) if k in walked),
            None,
        )
        try:
            if not walked.get("success"):
                raise ValueError(f"Workbench CDEN failed: {walked.get('errors')}")
            checks = [walked[k] for k in selected.get("check_nodes", []) if k in walked]
            if checks and tb.getYN(checks[-1]) != "yes":
                raise ValueError("The CDEN alignment check rejected this draft")
            parsed = result if isinstance(result, dict) else tb.insertJson(result)
            if not isinstance(parsed, dict):
                raise ValueError("The answer must be a JSON object")
            validate(parsed)
            return parsed
        except (ValueError, TypeError, KeyError, SyntaxError) as exc:
            feedback = (
                "\nYour last draft failed validation: "
                + str(exc)
                + "\nRevise the draft. Previous draft:\n"
                + str(result)[-12000:]
            )
    raise ValueError(f"No valid draft after {attempts} attempts: {feedback[:500]}")


def draftArtifact(
    kind,
    request,
    network,
    *,
    model=DEFAULT_MODEL,
    node=None,
    validate_network=None,
    examples=None,
    tokens=8192,
    extra_params=None,
    workflow=None,
    workflow_vars=None,
    fxStore=None,
    observer=None,
):
    """Draft a prompt, importable Python FX module, or editable CDEN structure."""
    if kind not in {"prompt", "fx", "cden"}:
        raise ValueError("kind must be prompt, fx, or cden")
    schemas = {
        "prompt": {
            "node": node,
            "prompt": "new text",
            "persona": "system text",
            "rationale": "reason",
        },
        "fx": {
            "filename": "cleaner.py",
            "code": 'def clean(response, chatVars):\n    return response.strip()\n\nCHAT_FX = {"clean": clean}\n',
            "rationale": "reason",
        },
        "cden": {
            "name": "new_network",
            "network": SCHEMA_EXAMPLE,
            "rationale": "reason",
        },
    }
    current_node = next((n for n in network.get("nodes", []) if n["key"] == node), None)

    def validate(draft):
        if kind == "fx":
            validateFxSource(draft["code"])
        elif kind == "prompt":
            if current_node is None or draft["node"] != node:
                raise ValueError(
                    "Prompt revisions must name the requested existing node"
                )
            if not isinstance(draft["prompt"], str) or not isinstance(
                draft["persona"], str
            ):
                raise ValueError("Prompt and persona must be strings")
            old = set(tb.extractChatVars(current_node.get("prompt", ""))) | set(
                tb.extractChatVars(current_node.get("persona", ""))
            )
            new = set(tb.extractChatVars(draft["prompt"])) | set(
                tb.extractChatVars(draft["persona"])
            )
            if not old <= new:
                raise ValueError(f"Revision lost variables: {sorted(old - new)}")
        elif validate_network:
            validate_network(draft["network"])
        elif not isinstance(draft.get("network"), dict):
            raise ValueError("network must be an object")

    context = {
        "request": request,
        "current_network": network,
        "schema": schemas[kind],
        "synthetic_example": SCHEMA_EXAMPLE,
        "examples": examples or [],
    }
    prompt = (
        "Draft a " + kind + " artifact using the following context. "
        "Keep the project simple and preserve its purpose and bracket variables. "
        "Nodes require unique keys and a Start node. Edges use explicit source/target and "
        "null/isYes/isNo or an existing custom predicate. Built-ins include pass, insertJson, mergeJson, "
        "getYN and expandIterable. Expansion uses fx_params.chatNet for a registered network name; "
        "its child input variable is sourceNode_item. Python FX use (response, chatVars) and a CHAT_FX dictionary. "
        "Use TabulAIrity modules for any model inference. No credentials, deployment code, invented APIs, "
        "or unrequested dependencies. Supply the exact JSON schema, no markdown.\n"
        + json.dumps(context, ensure_ascii=False)
    )
    return _structured(
        prompt,
        model,
        validate,
        tokens=tokens,
        extra_params=extra_params,
        workflow=workflow or getWorkbenchWorkflows()[kind],
        workflow_vars=workflow_vars,
        fxStore=fxStore,
        observer=observer,
    )


def validateFxSource(code):
    """Inspect an explicit export map and callable signatures without execution."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("A Python module requires source code")
    tree = ast.parse(code)
    definitions = {
        n.name: n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    export = next(
        (
            n.value
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "CHAT_FX" for t in n.targets)
        ),
        None,
    )
    if not isinstance(export, ast.Dict) or not export.keys:
        raise ValueError(
            'Export functions with a literal CHAT_FX = {"name": function} dictionary'
        )
    names = []
    for key, value in zip(export.keys, export.values):
        if (
            not isinstance(key, ast.Constant)
            or not isinstance(key.value, str)
            or not key.value
        ):
            raise ValueError("CHAT_FX keys must be nonempty strings")
        names.append(key.value)
        function = (
            definitions.get(value.id)
            if isinstance(value, ast.Name)
            else value
            if isinstance(value, ast.Lambda)
            else None
        )
        if function is not None:
            args = function.args
            if len(args.posonlyargs) + len(args.args) < 2 and args.vararg is None:
                raise ValueError(f"{key.value} must accept response and chatVars")
    if len(names) != len(set(names)):
        raise ValueError("CHAT_FX export names must be unique")
    compile(tree, "<chatFX draft>", "exec")
    return names


def reviewExtractions(
    records,
    network,
    *,
    model=DEFAULT_MODEL,
    max_records=8,
    max_chars=24000,
    tokens=8192,
    extra_params=None,
    workflow=None,
    workflow_vars=None,
    fxStore=None,
    observer=None,
):
    """Review bounded evidence; record hypotheses separately from observations.

    Revisions are proposals, never applied here. LLM judgements are not labels
    or accuracy measurements and should be checked against held-out examples.
    """
    selected = []
    for record in records[:max_records]:

        def bound(value):
            text = json.dumps(value, ensure_ascii=False, default=str)
            return (
                value if len(text) <= 2400 else text[:2400] + " [TRUNCATED FOR REVIEW]"
            )

        item = {k: bound(v) for k, v in record.items()}
        if len(json.dumps(selected + [item], ensure_ascii=False)) > max_chars:
            break
        selected.append(item)
    if not selected:
        raise ValueError("No review records fit within the review budget")
    # The node definition used for this run must accompany its evidence.
    context = {
        "records": selected,
        "nodes": network.get("nodes", []),
        "edges": network.get("edges", []),
    }
    context_text = json.dumps(context, ensure_ascii=False)
    if len(context_text) > max_chars + 12000:
        context["nodes"] = [
            {
                k: (
                    v[:1500] + " [TRUNCATED FOR REVIEW]"
                    if isinstance(v, str) and len(v) > 1500
                    else v
                )
                for k, v in n.items()
            }
            for n in context["nodes"]
        ]
        context_text = json.dumps(context, ensure_ascii=False)
    if len(context_text) > max_chars + 12000:
        raise ValueError(
            "Network context exceeds review budget; review a smaller network"
        )
    prompt = (
        """Review these extraction records against their supplied inputs and prompts.
Flag only observable failures: missing evidence, unsupported values, formatting failures,
variable errors, or failure to follow explicit constraints. Separate evidence from hypotheses.
Do not treat your world knowledge as source evidence. A truncated source cannot establish absence.
Propose prompt or Python FX revisions where useful, without changing project purpose or bracket variables.
Use TabulAIrity for any inference. Return JSON:
{"flags":[{"row_id":"id from record", "node":"node key", "reason":"observable failure", "evidence":"source excerpt"}],
 "failure_modes":[{"observation":"...", "hypothesis":"...", "correction":"..."}],
 "revisions":[{"kind":"prompt", "node":"existing key", "prompt":"revised", "persona":"revised", "rationale":"..."},
              {"kind":"fx", "filename":"cleaner.py", "code":"module with CHAT_FX", "rationale":"..."}]}
If evidence is insufficient, return empty lists. No markdown.
"""
        + context_text
    )
    row_ids = {str(r.get("row_id")) for r in selected}
    nodes = {n["key"]: n for n in network.get("nodes", [])}

    def validate(draft):
        for key in ("flags", "failure_modes", "revisions"):
            if not isinstance(draft.get(key), list):
                raise ValueError(f"{key} must be a list")
        for flag in draft["flags"]:
            if str(flag["row_id"]) not in row_ids or flag["node"] not in nodes:
                raise ValueError("A flag names a row or node outside this review")
        for revision in draft["revisions"]:
            if revision["kind"] == "fx":
                validateFxSource(revision["code"])
            elif revision["kind"] == "prompt":
                original = nodes[revision["node"]]
                old = set(tb.extractChatVars(original.get("prompt", ""))) | set(
                    tb.extractChatVars(original.get("persona", ""))
                )
                new = set(tb.extractChatVars(revision["prompt"])) | set(
                    tb.extractChatVars(revision["persona"])
                )
                if not old <= new:
                    raise ValueError("A supervisor revision removed bracket variables")
            else:
                raise ValueError(
                    "Only prompt and fx revisions are accepted from reviews"
                )

    result = _structured(
        prompt,
        model,
        validate,
        tokens=tokens,
        extra_params=extra_params,
        workflow=workflow or getWorkbenchWorkflows()["review"],
        workflow_vars=workflow_vars,
        fxStore=fxStore,
        observer=observer,
    )
    result["reviewed_records"] = len(selected)
    return result


def getWorkbenchWorkflows():
    """Synthetic, editable CDEN defaults for the local workbench."""

    def step(key, prompt, fx="pass", tokens=2000, model="[assistant_model]"):
        return {
            "key": key,
            "prompt": prompt,
            "persona": "You develop simple, evidence-grounded data extraction workflows.",
            "fx": fx,
            "tokens": tokens,
            "model": model,
        }

    def edge(a, b, fx="null"):
        return {"source": a, "target": b, "fx": fx}

    prompt_net = {
        "nodes": [
            {
                "key": "Start",
                "prompt": "recall: ready",
                "persona": "",
                "fx": "pass",
                "tokens": 1,
            },
            step(
                "intent",
                "Infer the likely intent of this prompt revision request. Distinguish the explicit intent from your guesses and name ambiguities.\n[request]\n[validation_feedback]",
            ),
            step(
                "expected_output",
                "Identify the expected output schema and required evidence from this request. Preserve explicit constraints.\n[request]\nIntent analysis:\n[intent]",
            ),
            step(
                "failure_modes",
                "Identify plausible, testable failure modes in the current prompt. Separate observed defects from hypotheses.\n[request]\nIntent: [intent]\nOutput: [expected_output]",
            ),
            step(
                "draft_prompt",
                "[request]\nIntent: [intent]\nExpected output: [expected_output]\nPotential failures: [failure_modes]\n[validation_feedback]\nReturn only the requested prompt revision JSON object.",
                fx="insertJson",
                tokens=8192,
            ),
            step(
                "alignment",
                "Does the revision preserve the explicit intent, output requirements and bracket variables? Judge against supplied text only. Return exactly yes or no.\nRequest: [request]\nIntent: [intent]\nExpected output: [expected_output]\nDraft: [draft_prompt_raw]",
                fx="getYN",
                tokens=256,
                model="[supervisor_model]",
            ),
            step(
                "revised_prompt",
                "[request]\nRevise the prior draft because its alignment check failed. Preserve bracket variables and correct the concrete mismatch against the supplied request.\nIntent: [intent]\nExpected output: [expected_output]\nPrior draft: [draft_prompt_raw]\nFailure analysis: [failure_modes]\nReturn only the requested prompt revision JSON object.",
                fx="insertJson",
                tokens=8192,
            ),
            step(
                "revised_alignment",
                "Does this revised draft align with the explicit intent, output requirements and bracket variables? Return exactly yes or no.\nRequest: [request]\nIntent: [intent]\nExpected output: [expected_output]\nRevision: [revised_prompt_raw]",
                fx="getYN",
                tokens=256,
                model="[supervisor_model]",
            ),
        ],
        "edges": [
            edge("Start", "intent"),
            edge("intent", "expected_output"),
            edge("expected_output", "failure_modes"),
            edge("failure_modes", "draft_prompt"),
            edge("draft_prompt", "alignment"),
            edge("alignment", "revised_prompt", "isNo"),
            edge("revised_prompt", "revised_alignment"),
        ],
        "result_nodes": ["revised_prompt", "draft_prompt"],
        "check_nodes": ["alignment", "revised_alignment"],
    }

    def single():
        return {
            "nodes": [
                step(
                    "Start",
                    "[request]\n[validation_feedback]",
                    fx="insertJson",
                    tokens=8192,
                )
            ],
            "edges": [],
            "result_nodes": ["Start"],
        }

    return {"prompt": prompt_net, "fx": single(), "cden": single(), "review": single()}
