"""
Stage 6: Evaluation pipeline.

Stages:
------
1. Content-hash cache helpers (to avoid repeating llm-calls).
2. Category accuracy scoring (exact + partial credits) against the dev-set labels.
3. Priority accuracy scoring against the dev-set labels.
2. Response quality using an LLM-judge: rubric, prompt, structured output, composite scoring.
4. Per-category/priority breakdowns.
5. Structured report - a top-level evaluate() report written
   to output/eval_results.json by pipeline.py.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import BaseModel, Field, ValidationError

import agent
from preprocess import ALLOWED_CATEGORIES, PreprocessedKB

DEFAULT_JUDGE_MODEL = "gpt-4o-mini"
DEFAULT_JUDGE_TIMEOUT = 25.0

CATEGORY_PARTIAL_CREDIT = 0.5
PRIORITY_ORDER = ["low", "medium", "high", "critical"]

QUALITY_WEIGHTS = {"relevance": 0.5, "actionability": 0.3, "tone": 0.2}
WRONG_ISSUE_PENALTY = 0.5

# Stage 1 - Content-hash cache (generic; pipeline.py reuses this for classification)
# --------------------------------------------------------------------------

DEFAULT_CACHE_DIR = Path("output/.cache")


def cache_key(payload: dict[str, Any]) -> str:
    """
    sha256 of a stable JSON encoding. Callers put everything that should
    invalidate the cache entry into `payload` (model name, rendered prompt
    messages, etc.).
    """
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_entry_path(cache_dir: Path, namespace: str, key: str) -> Path:
    return cache_dir / namespace / f"{key}.json"


def cache_load(cache_dir: Path, namespace: str, key: str) -> dict[str, Any] | None:
    """
    Loading the cashed calls.
    """
    path = _cache_entry_path(cache_dir, namespace, key)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def cache_store(cache_dir: Path, namespace: str, key: str, value: dict[str, Any]) -> None:
    """
    Automatically write then rename.
    """
    path = _cache_entry_path(cache_dir, namespace, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# Stage 2 - Category accuracy scoring (exact + partial credit)
# --------------------------------------------------------------------------

def score_category(predicted: str, expected: str, partial_credit_pairs: set[frozenset[str]]) -> float:
    """
    We score a category prediction:
    - 1.0 if exact match;
    - CATEGORY_PARTIAL_CREDIT if {predicted, expected} is a postprocess.py-observed "acceptable alternative" pair;
    - else 0.0.
    """
    if predicted == expected:
        return 1.0
    if frozenset({predicted, expected}) in partial_credit_pairs:
        return CATEGORY_PARTIAL_CREDIT
    return 0.0


# Stage 3 - Priority accuracy scoring
# -------------------------------------------------------------------------
def score_priority(predicted: str, expected: str) -> float:
    """
    Exact priority match only score 1.0, else 0.0.
    """
    return 1.0 if predicted == expected else 0.0


# Stage 4 - Response quality using an LLM-judge
# --------------------------------------------------------------------------

class ResponseJudgment(BaseModel):
    relevance: int = Field(ge=1, le=5,
                           description="Does the response address the actual problem described in the ticket, not a different/adjacent one, "
                                       "using only claims supported by the KB precedent shown - without fabricating features, fixes, or "
                                       "workarounds beyond what the precedent supports?")
    actionability: int = Field(ge=1, le=5,
                               description="Does the response give the customer something concrete to do or expect next?")
    tone: int = Field(ge=1, le=5,
                      description="Is the response professional, empathetic, and appropriately concise?")
    wrong_issue: bool = Field(description=
                              "True if the response gives confident, specific-sounding advice for the WRONG underlying issue.")
    rationale: str = Field(description="1-2 sentence justification citing what specifically drove the scores.")


JUDGE_SYSTEM_PROMPT = """
You are grading the quality of a support agent's initial customer-facing response \
to a support ticket, for Relay, a B2B SaaS company.

You are NOT grading whether the ticket was filed under the right category or priority. You are grading \
the RESPONSE TEXT alone, against the ticket and the knowledge-base precedent the agent had access to.

Score the response on three axes, each 1-5 (1 = very poor, 3 = adequate, 5 = excellent):

- relevance: Does the response address the actual problem described in the ticket, not a different or \
adjacent one, using only claims supported by the knowledge-base precedent shown? A response that is \
well-written but answers a different question than the one asked should score low here, even if it \
references correct KB facts about something else. A response that invents a feature, workaround, or fix \
not supported by the knowledge base precedent below should also score low here even if it sounds \
plausible and is about the right topic - fabrication is worse than an honest generic response.
- actionability: Does the response give the customer something concrete to do or expect next - a \
specific workaround, a next step, an escalation, a timeframe - rather than just acknowledging the problem?
- tone: Is the response professional, empathetic, and appropriately concise (roughly 2-5 sentences) for a \
first response to a customer?

Also decide wrong_issue: true if the response gives specific, confident-sounding advice for the WRONG \
underlying issue (e.g. troubleshooting the wrong API endpoint, naming the wrong integration provider, \
describing a fix for a different feature than the one the customer is reporting on). This is independent \
of the three numeric scores - a response can score reasonably on tone/actionability and still be \
wrong_issue=true.

You will be given: (1) the ticket, (2) the knowledge-base precedent the responder had access to (may be \
empty, or marked WITHHELD / no-coverage for some terms - a response that invents specifics beyond what's \
shown here should be penalized under relevance and/or wrong_issue), (3) the response to grade.

Give a rationale of one or two sentences naming what specifically drove your scores."""


def build_judge_messages(
        ticket: dict[str, Any], context_text: str, prediction: dict[str, Any]
) -> list[tuple[str, str]]:
    user_content = (
        f"Ticket:\nSubject: {ticket['subject']}\nBody: {ticket['body']}\n\n"
        f"Knowledge base precedent available to the responder:\n{context_text}\n\n"
        f"Response to grade:\n{prediction['response']}"
    )
    return [("system", JUDGE_SYSTEM_PROMPT), ("user", user_content)]


def build_judge_llm(model: str = DEFAULT_JUDGE_MODEL, timeout: float = DEFAULT_JUDGE_TIMEOUT):
    return ChatOpenAI(model=model, timeout=timeout, max_retries=1, temperature=0).with_structured_output(
        ResponseJudgment
    )


def composite_quality_score(judgment: dict[str, Any]) -> float:
    """
    Weighted mean of the three 1-5 axes, each rescaled to [0,1] via
    (score-1)/4, then multiplied by WRONG_ISSUE_PENALTY if wrong_issue is
    true. Weights favor relevance (0.5) over actionability (0.3) and tone (0.2)ץ
    """
    normalized = {axis: (judgment[axis] - 1) / 4 for axis in QUALITY_WEIGHTS}
    weighted = sum(QUALITY_WEIGHTS[axis] * normalized[axis] for axis in QUALITY_WEIGHTS)
    score = weighted * WRONG_ISSUE_PENALTY if judgment["wrong_issue"] else weighted
    return round(score, 4)


def judge_response(
        ticket: dict[str, Any],
        prediction: dict[str, Any],
        context_text: str,
        llm,
        model: str,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        no_cache: bool = False,
) -> tuple[dict[str, Any], bool]:
    """
    Returns (judgment_dict, was_cache_hit). judgment_dict is either:
      - success: {**ResponseJudgment fields, "composite": float, "ticket_id": ...}
      - failure: {"ticket_id": ..., "_judge_error": "<parse_error|api_error>: <msg>"}
    Cache key hashes the exact rendered messages (not a hand-picked subset of
    fields), so editing JUDGE_SYSTEM_PROMPT auto-invalidates stale judgments.
    Failures are never cached and are excluded from every mean in the
    aggregate report - a judge-infra failure says nothing about response
    quality, so it must not be scored as 0.
    """
    messages = build_judge_messages(ticket, context_text, prediction)
    key = cache_key({"model": model, "ticket_id": ticket["ticket_id"], "messages": messages})

    cached = None if no_cache else cache_load(cache_dir, "judge", key)
    if cached is not None:
        return cached, True

    try:
        result: ResponseJudgment = llm.invoke(messages)
    except (ValidationError, OutputParserException) as exc:
        return {"ticket_id": ticket["ticket_id"], "_judge_error": f"parse_error: {exc}"}, False
    except OpenAIError as exc:
        return {"ticket_id": ticket["ticket_id"], "_judge_error": f"api_error: {exc}"}, False

    judgment = result.model_dump()
    judgment["ticket_id"] = ticket["ticket_id"]
    judgment["composite"] = composite_quality_score(judgment)
    cache_store(cache_dir, "judge", key, judgment)
    return judgment, False


def judge_responses(
        tickets: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
        kb: PreprocessedKB,
        model: str = DEFAULT_JUDGE_MODEL,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        no_cache: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Order-preserving batch entry point (order follows `predictions`). Every
    response is judged, including validate.py's canned fallback response for
    escalated tickets - an honest (low) signal beats hiding it.
    """
    llm = build_judge_llm(model)
    tickets_by_id = {t["ticket_id"]: t for t in tickets}
    results: list[dict[str, Any]] = []
    hits = 0
    errors = 0

    for prediction in predictions:
        ticket = tickets_by_id[prediction["ticket_id"]]
        context = kb.context_for(
            ticket["subject"], ticket["body"],
            ticket.get("customer_name", ""), ticket.get("plan", ""),
        )
        context_text = agent.render_context(context)
        judgment, hit = judge_response(ticket, prediction, context_text, llm, model, cache_dir, no_cache)
        hits += hit
        errors += "_judge_error" in judgment
        results.append(judgment)

    stats = {"total": len(predictions), "hits": hits, "misses": len(predictions) - hits, "errors": errors}
    return results, stats


# Stage 5 - Per-category/priority breakdowns
# --------------------------------------------------------------------------

def _mean(values: list[Any]) -> float | None:
    values = list(values)
    return round(mean(values), 4) if values else None


def per_category_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Keyed by every ALLOWED_CATEGORIES entry (n=0 included for categories
    absent from this ticket set, so the shape is stable across runs for
    analyze.py). `confusion` is expected_category -> {predicted: count}.
    """
    breakdown = {}
    for category in sorted(ALLOWED_CATEGORIES):
        subset = [r for r in rows if r["expected_category"] == category]
        quality_scores = [r["quality"]["composite"] for r in subset if "_judge_error" not in r["quality"]]
        breakdown[category] = {
            "n": len(subset),
            "exact_match_rate": _mean([r["category_score"] == 1.0 for r in subset]),
            "category_score_mean": _mean([r["category_score"] for r in subset]),
            "quality_composite_mean": _mean(quality_scores),
            "confusion": dict(Counter(r["predicted_category"] for r in subset)),
        }
    return breakdown


def per_priority_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    breakdown = {}
    for priority in PRIORITY_ORDER:
        subset = [r for r in rows if r["expected_priority"] == priority]
        breakdown[priority] = {
            "n": len(subset),
            "exact_match_rate": _mean([r["priority_score"] == 1.0 for r in subset]),
            "confusion": dict(Counter(r["predicted_priority"] for r in subset)),
        }
    return breakdown


# Stage 6 - Structured report - evaluate() entry point
# --------------------------------------------------------------------------

def evaluate(
        tickets: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
        kb: PreprocessedKB,
        *,
        validation_stats: dict[str, Any] | None = None,
        postprocess_stats: dict[str, Any] | None = None,
        classification_model: str = agent.DEFAULT_MODEL,
        judge_model: str = DEFAULT_JUDGE_MODEL,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        no_cache: bool = False,
) -> dict[str, Any]:
    """
    Stage 6 entry point. Returns a structured report dict with:
      - aggregate: category/priority accuracy and response-quality means across the run.
      - by_category / by_priority: per-value breakdowns (n, scores, confusion) from
        per_category_breakdown()/per_priority_breakdown().
      - meta: run metadata (models used, generated_at, category partial-credit pairs,
        validation_stats, postprocess_stats).
      - tickets: one row per prediction (expected vs. predicted category/priority + scores,
        the response text, and its quality judgment).
    """
    active_pairs = (postprocess_stats or {}).get("active_pairs", [])
    partial_credit_pairs = {frozenset(pair) for pair in active_pairs}

    judgments, _judge_cache_stats = judge_responses(
        tickets, predictions, kb, model=judge_model, cache_dir=cache_dir, no_cache=no_cache,
    )
    judgments_by_id = {j["ticket_id"]: j for j in judgments}
    tickets_by_id = {t["ticket_id"]: t for t in tickets}

    rows = []
    for prediction in predictions:
        ticket = tickets_by_id[prediction["ticket_id"]]
        rows.append({
            "ticket_id": ticket["ticket_id"],
            "expected_category": ticket["expected_category"],
            "predicted_category": prediction["category"],
            "category_score": score_category(
                prediction["category"], ticket["expected_category"], partial_credit_pairs
            ),
            "expected_priority": ticket["expected_priority"],
            "predicted_priority": prediction["priority"],
            "priority_score": score_priority(prediction["priority"], ticket["expected_priority"]),
            "response": prediction["response"],
            "quality": judgments_by_id[prediction["ticket_id"]],
            "flags": prediction.get("flags", []),
        })

    valid_quality = [r["quality"] for r in rows if "_judge_error" not in r["quality"]]

    return {
        "aggregate": {
            "category_accuracy": {
                "exact": _mean([r["category_score"] == 1.0 for r in rows]),
                "with_partial_credit": _mean([r["category_score"] for r in rows]),
            },
            "priority_accuracy": _mean([r["priority_score"] == 1.0 for r in rows]),
            "response_quality": {
                "mean_composite": _mean([q["composite"] for q in valid_quality]),
                "mean_relevance": _mean([q["relevance"] for q in valid_quality]),
                "mean_actionability": _mean([q["actionability"] for q in valid_quality]),
                "mean_tone": _mean([q["tone"] for q in valid_quality]),
                "wrong_issue_rate": _mean([q["wrong_issue"] for q in valid_quality]),
                "judge_failures": len(rows) - len(valid_quality),
            },
        },
        "by_category": per_category_breakdown(rows),
        "by_priority": per_priority_breakdown(rows),
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "n_tickets": len(rows),
            "classification_model": classification_model,
            "judge_model": judge_model,
            "category_partial_credit": {
                "score": CATEGORY_PARTIAL_CREDIT,
                "source": "postprocess.select_correction_pairs (TF-IDF vocabulary closeness)",
                "active_pairs": [sorted(pair) for pair in sorted(partial_credit_pairs, key=sorted)],
            },
            "validation_stats": validation_stats,
            "postprocess_stats": postprocess_stats,
        },
        "tickets": rows,
    }
