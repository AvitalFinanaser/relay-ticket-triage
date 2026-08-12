"""
Stage 7: Error analysis.

Stages:
------
1. Per-ticket checks: is this ticket an error, and did an earlier stage already flag it? Reused everywhere below.
2. Category errors: pairwise confusion counts plus a KB retrieval verdict per ticket.
3. Priority errors: ordinal magnitude and direction, by plan and by category.
4. Quality errors: judge rationale and sub-scores, grouped by failure mode.
5. Infra failures: pipeline/judge outages, excluded from every rate above.
6. Top-level entry point: run_error_analysis(report, tickets, kb) -> output/error_analysis.json.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from evaluate import PRIORITY_ORDER
from preprocess import PreprocessedKB

QUALITY_ERROR_COMPOSITE_THRESHOLD = 0.5
INFRA_FAILURE_FLAGS = {"llm_api_error", "llm_parse_error", "schema_violation"}


# Stage 1 - Per-ticket error and flag checks, reused by every section below
# --------------------------------------------------------------------------

def _has_infra_failure(row: dict[str, Any]) -> bool:
    """True if this ticket carries a validate.py infra or schema failure flag."""
    return bool(set(row["flags"]) & INFRA_FAILURE_FLAGS)


def is_judge_failure(row: dict[str, Any]) -> bool:
    """True if the quality judge failed to score this ticket's response."""
    return "_judge_error" in row["quality"]


def is_category_error(row: dict[str, Any]) -> bool:
    """True if the predicted category is wrong and the ticket isn't an infra failure."""
    return row["category_score"] == 0.0 and not _has_infra_failure(row)


def is_priority_error(row: dict[str, Any]) -> bool:
    """True if the predicted priority is wrong and the ticket isn't an infra failure."""
    return row["priority_score"] == 0.0 and not _has_infra_failure(row)


def is_quality_error(row: dict[str, Any]) -> bool:
    """True if the judge marked the response wrong-issue or scored it at or below the quality threshold."""
    if is_judge_failure(row) or _has_infra_failure(row):
        return False
    quality = row["quality"]
    return bool(quality["wrong_issue"]) or quality["composite"] <= QUALITY_ERROR_COMPOSITE_THRESHOLD


def triage(row: dict[str, Any]) -> str:
    """Returns "flagged" if any upstream stage set a flag on this ticket, else "silent"."""
    return "flagged" if row["flags"] else "silent"


def _format_pairs(counts: Counter) -> str:
    """Formats an (expected, predicted) -> count Counter as one compact "a→b:N, c→d:M" string, largest first."""
    ordered = sorted(counts.items(), key=lambda item: -item[1])
    return ", ".join(f"{expected}→{predicted}:{count}" for (expected, predicted), count in ordered)


def _compact_direction(over: int, under: int) -> str:
    """Formats over/under counts as a compact "Xo/Yu" string, omitting a side that's zero."""
    parts = []
    if over:
        parts.append(f"{over}o")
    if under:
        parts.append(f"{under}u")
    return "/".join(parts) if parts else "0"


# Stage 2 - Category errors: confusion pairs + retrieval verdict
# --------------------------------------------------------------------------

def retrieval_verdict(kb: PreprocessedKB, ticket: dict[str, Any], expected_category: str) -> dict[str, Any]:
    """Checks whether the expected category appears among the KB rows retrieved for this ticket, and at what rank."""
    context = kb.context_for(
        ticket["subject"], ticket["body"],
        ticket.get("customer_name", ""), ticket.get("plan", ""),
    )
    similar = context["similar"]
    for rank, record in enumerate(similar, start=1):
        if record["category"] == expected_category:
            return {"retrieved": True, "rank": rank}
    return {"retrieved": False, "rank": None}


def _most_confused(pair_counts: Counter) -> str:
    """Names the expected category with the most total errors summed across all its confusion pairs."""
    totals: Counter = Counter()
    for (expected, _predicted), count in pair_counts.items():
        totals[expected] += count
    if not totals:
        return "none"
    category, n = totals.most_common(1)[0]
    return f"{category} ({n} error{'s' if n != 1 else ''})"


def analyze_category_errors(
        rows: list[dict[str, Any]], tickets_by_id: dict[str, dict[str, Any]], kb: PreprocessedKB
) -> dict[str, Any]:
    """Builds the category-error report: pairwise confusion counts, the most-confused category, and a slim per-ticket record."""
    errors = [row for row in rows if is_category_error(row)]
    pair_counts: Counter = Counter()
    tickets_out = []

    for row in errors:
        ticket = tickets_by_id[row["ticket_id"]]
        verdict = retrieval_verdict(kb, ticket, row["expected_category"])
        pair_counts[(row["expected_category"], row["predicted_category"])] += 1
        tickets_out.append({
            "id": row["ticket_id"],
            "exp": row["expected_category"],
            "pred": row["predicted_category"],
            "retrieved": verdict["retrieved"],
            "rank": verdict["rank"],
            "triage": triage(row),
            "stage": 3 if verdict["retrieved"] else 2,
        })

    by_stage = Counter(t["stage"] for t in tickets_out)

    return {
        "count": len(errors),
        "silent": sum(1 for t in tickets_out if t["triage"] == "silent"),
        "flagged": sum(1 for t in tickets_out if t["triage"] == "flagged"),
        "most_confused": _most_confused(pair_counts),
        "pairs": _format_pairs(pair_counts),
        "by_stage": {str(stage): count for stage, count in sorted(by_stage.items())},
        "tickets": tickets_out,
    }


# Stage 3 - Priority errors: ordinal magnitude + direction
# --------------------------------------------------------------------------

def _priority_index(value: str) -> int:
    """Returns a priority level's position in the low-to-critical ordering."""
    return PRIORITY_ORDER.index(value)


def analyze_priority_errors(
        rows: list[dict[str, Any]], tickets_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Builds the priority-error report: pairwise confusion counts, plan/category direction breakdowns, and a slim per-ticket record."""
    errors = [row for row in rows if is_priority_error(row)]
    pair_counts: Counter = Counter()
    by_plan: dict[str, Counter] = defaultdict(Counter)
    by_category: dict[str, Counter] = defaultdict(Counter)
    tickets_out = []

    for row in errors:
        expected_idx = _priority_index(row["expected_priority"])
        predicted_idx = _priority_index(row["predicted_priority"])
        magnitude = abs(predicted_idx - expected_idx)
        direction = "over" if predicted_idx > expected_idx else "under"
        plan = tickets_by_id[row["ticket_id"]].get("plan", "unknown")

        pair_counts[(row["expected_priority"], row["predicted_priority"])] += 1
        by_plan[plan][direction] += 1
        by_category[row["expected_category"]][direction] += 1

        tickets_out.append({
            "id": row["ticket_id"],
            "exp": row["expected_priority"],
            "pred": row["predicted_priority"],
            "dir": direction,
            "mag": magnitude,
            "plan": plan,
            "cat": row["expected_category"],
            "triage": triage(row),
        })

    return {
        "count": len(errors),
        "silent": sum(1 for t in tickets_out if t["triage"] == "silent"),
        "flagged": sum(1 for t in tickets_out if t["triage"] == "flagged"),
        "pairs": _format_pairs(pair_counts),
        "by_plan": {plan: _compact_direction(c["over"], c["under"]) for plan, c in sorted(by_plan.items())},
        "by_category": {cat: _compact_direction(c["over"], c["under"]) for cat, c in sorted(by_category.items())},
        "tickets": tickets_out,
    }


# Stage 4 - Quality errors: judge rationale + sub-scores
# --------------------------------------------------------------------------

def _quality_failure_mode(quality: dict[str, Any]) -> str:
    """Classifies a quality error as wrong-issue grounding, weak tone, or generic-but-harmless."""
    if quality["wrong_issue"]:
        return "wrong_issue_grounding"
    axes = {"relevance": quality["relevance"], "actionability": quality["actionability"], "tone": quality["tone"]}
    weakest = min(axes, key=axes.get)
    if weakest == "tone" and axes["tone"] <= 3:
        return "tone"
    return "generic_but_harmless"


def _quality_axis_means(errors: list[dict[str, Any]]) -> dict[str, float | None]:
    """Averages relevance, actionability, tone, and the wrong-issue rate across a list of quality-error rows."""
    n = len(errors)
    if n == 0:
        return {"relevance": None, "actionability": None, "tone": None, "wrong_issue_rate": None}
    quals = [row["quality"] for row in errors]
    return {
        "relevance": round(sum(q["relevance"] for q in quals) / n, 2),
        "actionability": round(sum(q["actionability"] for q in quals) / n, 2),
        "tone": round(sum(q["tone"] for q in quals) / n, 2),
        "wrong_issue_rate": round(sum(q["wrong_issue"] for q in quals) / n, 2),
    }


def analyze_quality_errors(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Builds the quality-error report: failure-mode counts, axis means, and a slim per-ticket record with the judge's rationale."""
    judge_failures = [row for row in rows if is_judge_failure(row)]
    errors = [row for row in rows if is_quality_error(row)]
    mode_counts: Counter = Counter()
    tickets_out = []

    for row in errors:
        quality = row["quality"]
        mode = _quality_failure_mode(quality)
        mode_counts[mode] += 1
        tickets_out.append({
            "id": row["ticket_id"],
            "mode": mode,
            "downstream": row["category_score"] == 0.0,
            "rel": quality["relevance"],
            "act": quality["actionability"],
            "tone": quality["tone"],
            "wrong_issue": quality["wrong_issue"],
            "triage": triage(row),
            "rationale": quality["rationale"],
        })

    return {
        "count": len(errors),
        "silent": sum(1 for t in tickets_out if t["triage"] == "silent"),
        "flagged": sum(1 for t in tickets_out if t["triage"] == "flagged"),
        "modes": ", ".join(f"{mode}:{count}" for mode, count in mode_counts.most_common()),
        "means": _quality_axis_means(errors),
        "tickets": tickets_out,
        "judge_failures": {
            "count": len(judge_failures),
            "tickets": [
                {"id": row["ticket_id"], "error": row["quality"]["_judge_error"]}
                for row in judge_failures
            ],
        },
    }


# Stage 5 - Infra failures (excluded from every rate above, reported on their own)
# --------------------------------------------------------------------------

def analyze_infra_failures(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Collects every ticket with an infra failure flag into its own bucket."""
    failures = [row for row in rows if _has_infra_failure(row)]
    return {
        "count": len(failures),
        "tickets": [
            {"id": row["ticket_id"], "reasons": sorted(set(row["flags"]) & INFRA_FAILURE_FLAGS)}
            for row in failures
        ],
    }


# Stage 6 - Top-level entry point
# --------------------------------------------------------------------------

def run_error_analysis(
        report: dict[str, Any], tickets: list[dict[str, Any]], kb: PreprocessedKB
) -> dict[str, Any]:
    """Assembles the category, priority, quality, and infra-failure reports plus a headline summary into the final error-analysis output."""
    rows = report["tickets"]
    tickets_by_id = {ticket["ticket_id"]: ticket for ticket in tickets}

    category = analyze_category_errors(rows, tickets_by_id, kb)
    priority = analyze_priority_errors(rows, tickets_by_id)
    quality = analyze_quality_errors(rows)
    infra = analyze_infra_failures(rows)

    agg = report["aggregate"]
    return {
        "summary": {
            "n_tickets": len(rows),
            "category_acc": agg["category_accuracy"]["exact"],
            "priority_acc": agg["priority_accuracy"],
            "quality_mean": agg["response_quality"]["mean_composite"],
            "wrong_issue_rate": agg["response_quality"]["wrong_issue_rate"],
        },
        "category_errors": category,
        "priority_errors": priority,
        "quality_errors": quality,
        "judge_failures": quality["judge_failures"],
        "infra_failures": infra,
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_eval_generated_at": report["meta"]["generated_at"],
            "n_tickets": len(rows),
            "category_error_definition": (
                "category_score == 0.0, excluding infra failures "
                "(0.5 partial-credit matches excluded, treated as acceptable per Stage 6)"
            ),
            "priority_error_definition": "priority_score == 0.0, excluding infra failures",
            "quality_error_definition": (
                f"wrong_issue is True OR composite <= {QUALITY_ERROR_COMPOSITE_THRESHOLD}, "
                "excluding judge failures and infra failures"
            ),
            "category_stage_note": (
                "per ticket: stage 3 if the expected category was retrieved but not picked, "
                "stage 2 if it was never retrieved at all"
            ),
            "evidence_policy": (
                "Pairs, magnitude/direction, and judge rationale/sub-scores are read directly from "
                "results, not inferred from the pipeline's own uncertainty flags. Flags only drive "
                "the silent/flagged triage tag."
            ),
        },
    }
