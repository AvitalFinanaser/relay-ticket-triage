"""
Stage 4: Validate LLM output.

Stages:
------
1. Re-check a success dict against the output contract.
2. Build the fallback dict used for any failure.
3. Validate one ticket.
4. Validate a batch of tickets preserving input order, and tally stats.
"""

from __future__ import annotations

from typing import Any

from preprocess import ALLOWED_CATEGORIES, ALLOWED_PRIORITIES

FALLBACK_RESPONSE = (
    "We've received your request and a member of our support team will follow up with you shortly."
)


# Stage 1 - Schema re-check
# --------------------------------------------------------------------------

def _schema_problems(prediction: dict[str, Any]) -> list[str]:
    """
    Lists which required fields are missing or invalid on a success dict.
    """
    problems = []
    if not prediction.get("category") in ALLOWED_CATEGORIES:
        problems.append("category")
    if not prediction.get("priority") in ALLOWED_PRIORITIES:
        problems.append("priority")
    response = prediction.get("response")
    if not isinstance(response, str) or not response.strip():
        problems.append("response")
    return problems


# Stage 2 - Fallback construction
# --------------------------------------------------------------------------

def _fallback(ticket_id: Any, reason: str) -> dict[str, Any]:
    """
    Builds the shared unknown/escalate dict used for any failure.
    """
    return {
        "ticket_id": ticket_id,
        "category": "unknown",
        "priority": "unknown",
        "response": FALLBACK_RESPONSE,
        "flags": [reason, "escalate_to_human"],
    }


# Stage 3 - Per-ticket validation
# --------------------------------------------------------------------------

def validate_prediction(prediction: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """
    Validates one Stage 3 dict, returning the output dict and a failure-type label (None if valid).
    """
    ticket_id = prediction.get("ticket_id")

    if "_api_error" in prediction:
        return _fallback(ticket_id, "llm_api_error"), "llm_api_error"
    if "_parse_error" in prediction:
        return _fallback(ticket_id, "llm_parse_error"), "llm_parse_error"

    problems = _schema_problems(prediction)
    if problems:
        return _fallback(ticket_id, "schema_violation"), "schema_violation"

    validated = {
        "ticket_id": ticket_id,
        "category": prediction["category"],
        "priority": prediction["priority"],
        "response": prediction["response"],
        "flags": list(prediction.get("flags", [])),
    }
    if "_latency_seconds" in prediction:
        validated["_latency_seconds"] = prediction["_latency_seconds"]
    return validated, None


# Stage 4 - Batch validation
# --------------------------------------------------------------------------

def validate_predictions(predictions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Validates a batch of predictions, preserving order, and returns failure stats.
    """
    validated: list[dict[str, Any]] = []
    by_type = {"llm_api_error": 0, "llm_parse_error": 0, "schema_violation": 0}

    for prediction in predictions:
        result, failure_type = validate_prediction(prediction)
        validated.append(result)
        if failure_type is not None:
            by_type[failure_type] += 1

    total = len(predictions)
    invalid = sum(by_type.values())
    stats = {
        "total": total,
        "valid": total - invalid,
        "invalid": invalid,
        "failure_rate": invalid / total if total else 0.0,
        "by_type": by_type,
    }
    return validated, stats
