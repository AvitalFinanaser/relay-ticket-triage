"""
Stage 3: LLM-based ticket classification.

Stages:
------
1. Render Stage 2's context_for() output into prompt text.
2. Build the system and user prompt messages.
3. Build the structured-output LLM client.
4. Derive flags in code from the grounding context, not from the LLM.
5. Classify one ticket in one LLM call.
6. Classify a batch of tickets, preserving input order.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import BaseModel, ValidationError

from preprocess import PreprocessedKB

DEFAULT_MODEL = "gpt-4o"
DEFAULT_TIMEOUT = 25.0


class TicketClassification(BaseModel):
    category: Literal[
        "billing", "bug", "feature_request", "account",
        "integration", "onboarding", "security", "performance",
    ]
    priority: Literal["low", "medium", "high", "critical"]
    response: str


# Stage 1 - Context rendering (consumes kb.context_for()'s output as-is)
# --------------------------------------------------------------------------

def _resolution_line(record: dict[str, Any]) -> str:
    """
    Cites the resolution, or explains why one can't be cited as fact.
    """
    if record["grounding_eligible"]:
        return f"Resolution: {record['resolution']}"
    return (
        "Resolution: WITHHELD -- this storyline has a recorded category/"
        "resolution conflict across its duplicate reports, so no single "
        "resolution can be cited as fact."
    )


def _render_similar(similar: list[dict[str, Any]]) -> str:
    """
    Renders the similar tickets retrieved in the kb.context_for()'s output.
    """
    if not similar:
        return ""
    lines = ["Similar past tickets (ranked by relevance):"]
    for row in similar:
        lines.append(
            f'- "{row["subject"]}" (category: {row["category"] or "disputed"}, '
            f'seen {row["n_duplicates"]}x, priority breakdown: {row["priority_distribution"]})'
        )
        lines.append(f"  {_resolution_line(row)}")
    return "\n".join(lines)


def _render_term_context(term_context: dict[str, list[dict[str, Any]]]) -> str:
    """
    Skips terms whose list is empty; their precedent is already shown under similar tickets.
    """
    blocks = []
    for term, records in term_context.items():
        if not records:
            continue
        lines = [f'Additional precedent for "{term}":']
        for row in records:
            lines.append(f'- "{row["subject"]}" (category: {row["category"] or "disputed"})')
            lines.append(f"  {_resolution_line(row)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _render_ungrounded(ungrounded_terms: list[str]) -> str:
    if not ungrounded_terms:
        return ""
    terms = ", ".join(ungrounded_terms)
    return (
        f"No knowledge-base coverage for: {terms}. These terms appear in the "
        "ticket but have zero occurrences anywhere in the knowledge base -- "
        "do not invent features, workarounds, or fixes for them. Acknowledge "
        "the request without fabricating specifics."
    )


def render_context(context: dict[str, Any]) -> str:
    """
    Renders kb.context_for()'s output into prompt text.
    """
    sections = [
        _render_similar(context["similar"]),
        _render_term_context(context["term_context"]),
        _render_ungrounded(context["ungrounded_terms"]),
    ]
    rendered = [section for section in sections if section]
    if not rendered:
        return "No relevant precedent found in the knowledge base for this ticket."
    return "\n\n".join(rendered)


# Stage 2 - Prompt templates
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a support-ticket triage assistant for Relay, a B2B SaaS company.

You will be given a support ticket and you need to decide:
- category: The category of the ticket. Exactly one of "billing", "bug", "feature_request", "account", "integration", "onboarding", "security", "performance"
- priority: The priority of the ticket. Exactly one of "low", "medium", "high", "critical"
- response: A short initial response to the customer

Priority rules:
Assign priority by business impact, not by tone or how urgent the message sounds. Before choosing, consider the impact evidence actually present.
Examples:
  - low: questions, how-to, feature requests, onboarding, no operational impact
  - medium: a real issue affecting a team, but no outage or data/security risk
  - high: broad impact, degraded service, or data/security at risk
  - critical: active outage, data loss, security breach, or authentication down for many users

Grounding rules:
- The knowledge base precedent below is your only source of truth about Relay's product, features, and past resolutions - you have NO other knowledge of Relay internals.
- When precedent is available, reference the specific past issue, workaround, or resolution in your response. Do not write generic responses like "we're looking into it" that could apply to any product.
- When a precedent includes a customer-facing identifier -- a version number, a KB article ID (e.g. "KB-1055"), or a named guide -- carry that identifier into your response instead of paraphrasing it away. Never cite the subject/title of a past ticket as if it were a reference (e.g. do not write "see case: ..." or "as documented in ticket X") -- those are internal record-keeping, not something the customer would recognize.
- If a precedent's resolution is marked WITHHELD, do not state it as fact - dont invent a specific fix.
- If a term is listed as having no knowledge-base coverage, acknowledge the customer's request without inventing details, workarounds, or feature names for it.
- Do not give advice for the wrong issue. If precedent is ambiguous or absent, keep the response general rather than guessing specifics.

Style: 2-5 sentences, professional and empathetic support-agent tone, addressed directly to the customer.
"""


def build_messages(ticket: dict[str, Any], context_text: str) -> list[tuple[str, str]]:
    """
    System + user messages for one ticket.
    ticket_id is excluded and merged back in from the input afterward.
    """
    user_content = (
        f"Customer: {ticket.get('customer_name', 'Unknown')} (plan: {ticket.get('plan', 'Unknown')})\n"
        f"Subject: {ticket['subject']}\n"
        f"Body: {ticket['body']}\n\n"
        f"Knowledge base precedent:\n{context_text}"
    )
    return [
        ("system", SYSTEM_PROMPT),
        ("user", user_content),
    ]


# Stage 3 - LLM client
# --------------------------------------------------------------------------

def build_llm(model: str = DEFAULT_MODEL, timeout: float = DEFAULT_TIMEOUT):
    """
    One structured-output-bound client, built once per classify_tickets()
    call and reused across tickets.
    """
    return ChatOpenAI(model=model, timeout=timeout, max_retries=1, temperature=0).with_structured_output(
        TicketClassification
    )


# Stage 4 - Flags (code-only, derived from grounding context, not the LLM)
# --------------------------------------------------------------------------

def derive_flags(context: dict[str, Any]) -> list[str]:
    """
    Flags computed in code from context_for()'s output, not asked of the LLM.
    """
    flags: list[str] = []
    similar = context["similar"]
    if not similar:
        flags.append("no_precedent")
    elif not any(row["grounding_eligible"] for row in similar):
        flags.append("conflicting_precedent")
    if context["ungrounded_terms"]:
        flags.append("ungrounded_terms")
    return flags


# Stage 5 - Per-ticket classification (one LLM round-trip, one error boundary)
# --------------------------------------------------------------------------

def classify_ticket(ticket: dict[str, Any], kb: PreprocessedKB, llm) -> dict[str, Any]:
    """
    Calls kb.context_for() directly .
    Returns a success dict or a minimal error dict for Stage 4 to detect.
    """
    context = kb.context_for(
        ticket["subject"], ticket["body"],
        ticket.get("customer_name", ""), ticket.get("plan", ""),
    )
    messages = build_messages(ticket, render_context(context))

    start = time.perf_counter()
    try:
        result: TicketClassification = llm.invoke(messages)
    except (ValidationError, OutputParserException) as exc:
        return {
            "ticket_id": ticket["ticket_id"],
            "_parse_error": str(exc),
            "_latency_seconds": time.perf_counter() - start,
        }
    except OpenAIError as exc:
        return {
            "ticket_id": ticket["ticket_id"],
            "_api_error": str(exc),
            "_latency_seconds": time.perf_counter() - start,
        }
    latency = time.perf_counter() - start
    flags = derive_flags(context)

    return {
        "ticket_id": ticket["ticket_id"],
        "category": result.category,
        "priority": result.priority,
        "response": result.response,
        "flags": flags,
        "_latency_seconds": latency,
    }


# Stage 6 - Batch classification (order-preserving)
# --------------------------------------------------------------------------

def classify_tickets(tickets: list[dict[str, Any]], kb: PreprocessedKB) -> list[dict[str, Any]]:
    """
    Entry point for pipeline.py.
    """
    llm = build_llm()
    return [classify_ticket(ticket, kb, llm) for ticket in tickets]
