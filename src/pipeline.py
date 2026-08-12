"""
Relay Support Ticket Triage Pipeline

Usage:
  python src/pipeline.py                                     # Run on eval set
  python src/pipeline.py --eval                              # Run pipeline + evaluation
  python src/pipeline.py --input IN.json --output OUT.json   # Triage a given ticket set

--input is a JSON array of unlabeled tickets ({ticket_id, subject, body, customer_name, plan}).
--output is where to write a JSON array of predictions
({ticket_id, category, priority, response}), one per input ticket.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


import analyze
from agent import DEFAULT_MODEL, build_llm, build_messages, classify_ticket, render_context
from evaluate import DEFAULT_CACHE_DIR, cache_key, cache_load, cache_store
from evaluate import evaluate as run_evaluation
from postprocess import postprocess_predictions
from preprocess import PreprocessedKB, preprocess_knowledge_base
from validate import validate_predictions

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_KB_PATH = str(REPO_ROOT / "data" / "knowledge_base.csv")
DEFAULT_EVAL_SET = str(REPO_ROOT / "data" / "eval_set.json")
DEFAULT_PREDICTIONS_PATH = str(REPO_ROOT / "output" / "predictions.json")
EVAL_OUTPUT_PATH = REPO_ROOT / "output" / "eval_results.json"
ERROR_ANALYSIS_OUTPUT_PATH = REPO_ROOT / "output" / "error_analysis.json"

_load_dotenv(REPO_ROOT / ".env")


# Stage 1 - Load tickets
# --------------------------------------------------------------------------

def load_tickets(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Stages 2-5 - Preprocess, classify, validate, post-process
# --------------------------------------------------------------------------

def cached_classify_tickets(
        tickets: list[dict[str, Any]],
        kb: PreprocessedKB,
        model: str = DEFAULT_MODEL,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        no_cache: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Per-ticket cache around agent.classify_ticket. Cache key = sha256 of
    {model, ticket_id, messages}, where `messages` is exactly what
    build_messages() produces.

    Lets --eval reruns skip re-calling the LLM while only postprocess.py/evaluate.py logic changes.
    """
    llm = build_llm(model)
    results: list[dict[str, Any]] = []
    hits = 0

    for ticket in tickets:
        context = kb.context_for(
            ticket["subject"], ticket["body"],
            ticket.get("customer_name", ""), ticket.get("plan", ""),
        )
        messages = build_messages(ticket, render_context(context))
        key = cache_key({"model": model, "ticket_id": ticket["ticket_id"], "messages": messages})

        cached = None if no_cache else cache_load(cache_dir, "classify", key)
        if cached is not None:
            hit = dict(cached)
            hit["_cache_hit"] = True
            results.append(hit)
            hits += 1
            continue

        result = classify_ticket(ticket, kb, llm)
        if "_api_error" not in result and "_parse_error" not in result:
            cache_store(cache_dir, "classify", key, result)
        results.append(result)

    stats = {"total": len(tickets), "hits": hits, "misses": len(tickets) - hits}
    return results, stats


def run_pipeline(
        tickets: list[dict[str, Any]],
        kb_path: str = DEFAULT_KB_PATH,
        *,
        no_cache: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Runs the classifying pipeline over one batch of tickets while preserving order.
    Returns the final predictions and a stats dict.
    """
    kb = preprocess_knowledge_base(kb_path)
    raw_predictions, classify_cache_stats = cached_classify_tickets(tickets, kb, no_cache=no_cache)
    validated, validate_stats = validate_predictions(raw_predictions)
    corrected, postprocess_stats = postprocess_predictions(validated, tickets, kb)

    run_stats = {
        "validate": validate_stats,
        "postprocess": postprocess_stats,
        "classify_cache": classify_cache_stats,
    }
    return corrected, run_stats


def _output_contract_fields(prediction: dict[str, Any]) -> dict[str, Any]:
    """
    Strips internal debug fields such as _latency_seconds. These are carried
    through by validate.py and postprocess.py but are not part of the
    required output contract.
    """
    return {k: v for k, v in prediction.items() if not k.startswith("_")}


def _write_predictions(predictions: list[dict[str, Any]], output_path: str) -> None:
    """
    Write predictions to a JSON array at the given path, creating parent dirs if needed.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([_output_contract_fields(p) for p in predictions], f, indent=2)


# CLI
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Relay support ticket triage pipeline")
    parser.add_argument("--input", type=str, help="JSON array of unlabeled tickets")
    parser.add_argument("--output", type=str, help="Where to write predictions JSON")
    parser.add_argument("--eval", action="store_true", help="Run pipeline plus evaluation and error analysis")
    parser.add_argument(
        "--cache", action="store_true",
        help="Reuse cached LLM results from previous runs, for faster local iteration. "
             "Off by default, so a plain run always calls the LLM fresh.",
    )
    args = parser.parse_args()

    if bool(args.input) != bool(args.output):
        parser.error("--input and --output must be given together")

    no_cache = not args.cache

    if args.eval:
        # Dev-set-only: data/eval_set.json carries expected_category/expected_priority,
        # which --input tickets never do, so evaluate.py must only ever be reached here.
        tickets = load_tickets(DEFAULT_EVAL_SET)
        predictions, run_stats = run_pipeline(tickets, no_cache=no_cache)
        kb = preprocess_knowledge_base(DEFAULT_KB_PATH)
        report = run_evaluation(
            tickets, predictions, kb,
            validation_stats=run_stats["validate"],
            postprocess_stats=run_stats["postprocess"],
            no_cache=no_cache,
        )
        EVAL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVAL_OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        agg = report["aggregate"]
        print(
            f"[pipeline] category_accuracy(exact)={agg['category_accuracy']['exact']:.2%} "
            f"priority_accuracy(exact)={agg['priority_accuracy']:.2%} "
            f"quality(mean_composite)={agg['response_quality']['mean_composite']}"
        )
        print(f"[pipeline] wrote eval report to {EVAL_OUTPUT_PATH}")

        error_analysis = analyze.run_error_analysis(report, tickets, kb)
        ERROR_ANALYSIS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        ERROR_ANALYSIS_OUTPUT_PATH.write_text(
            json.dumps(error_analysis, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[pipeline] error analysis: category_errors={error_analysis['category_errors']['count']} "
            f"priority_errors={error_analysis['priority_errors']['count']} "
            f"quality_errors={error_analysis['quality_errors']['count']} "
            f"judge_failures={error_analysis['judge_failures']['count']}"
        )
        print(f"[pipeline] wrote error analysis to {ERROR_ANALYSIS_OUTPUT_PATH}")
        return

    if args.input:
        tickets = load_tickets(args.input)
        predictions, run_stats = run_pipeline(tickets, no_cache=no_cache)
        _write_predictions(predictions, args.output)
        print(f"[pipeline] wrote {len(predictions)} predictions to {args.output}")
        print(f"[pipeline] stats: {run_stats}")
        return

    # Bare mode: run on the bundled dev set, write output/predictions.json,
    # and print the predictions and stats to the terminal.
    tickets = load_tickets(DEFAULT_EVAL_SET)
    predictions, run_stats = run_pipeline(tickets, no_cache=no_cache)
    _write_predictions(predictions, DEFAULT_PREDICTIONS_PATH)
    print(json.dumps([_output_contract_fields(p) for p in predictions], indent=2))
    print(f"[pipeline] wrote {len(predictions)} predictions to {DEFAULT_PREDICTIONS_PATH}")
    print(f"[pipeline] stats: {run_stats}")


if __name__ == "__main__":
    main()
