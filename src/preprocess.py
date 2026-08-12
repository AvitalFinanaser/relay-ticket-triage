"""
Stage 2: preprocess the knowledge base into grounding data for agent.py.

Stages:
------
1. Load the knowledge-base schema and label values (Validation made in EDA)
2. Normalize text defensively while preserving technical content such as
   product names, API paths, error codes, and non-English text.
3. Collapse exact (subject, body) duplicates into canonical storylines,
   flagging category/resolution conflicts instead of silently resolving them.
4. Track a small, manually reviewed list of Relay-specific terms, used
   both to check ticket coverage and to drive per-term retrieval.
5. Build one local BM25 retrieval index over the canonical storylines
   (subject + body + resolution, so agent-only vocabulary is searchable too).
6. Retrieve a small set of relevant, inspectable historical precedents for
   Stage 3 to use when predicting category, priority, and the initial response.

"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from rank_bm25 import BM25Okapi

DEFAULT_KB_PATH = "data/knowledge_base.csv"

ALLOWED_CATEGORIES = {
    "billing", "bug", "feature_request", "account",
    "integration", "onboarding", "security", "performance",
}
ALLOWED_PRIORITIES = {"low", "medium", "high", "critical"}

# Manually reviewed Relay vocabulary
KNOWN_TERMS = [
    "Cascade", "Pulse Check", "Smart Routing", "Workspace Blueprint",
    "Salesforce", "Slack", "Okta", "SSO", "SAML", "SOC", "Webhook",
    "Chrome", "Firefox", "Android", "Viewer"
]

# New terms out of an incoming ticket's own text, independent of KNOWN_TERMS.
CAP_PHRASE_RE = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+){0,2}\b")

# Closed-class stopwords: sentence openers, modals, pronouns, calendar terms.
GENERIC_CAP_STOPWORDS = {
    "We", "This", "Our", "Can", "Is", "Are", "Do", "Does", "Did", "The",
    "Need", "What", "When", "How", "It", "If", "You", "Your", "There",
    "They", "For", "Some", "Where", "Would", "Could", "Also", "Every",
    "But", "My", "All", "Other", "Several", "Specifically", "Currently",
    "Please", "Thanks", "Hi", "Hello", "Dear", "Yes", "No",
    "Just", "Since", "Now", "Even", "At", "Before", "Following", "Right", "Last",
    "Relay",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
    "Today", "Tomorrow", "Yesterday",
}

TOP_K_SIMILAR = 3  # general BM25 similarity depth
TOP_K_TERM_MATCHES = 2  # BM25 per-term retrieval depth

# Keeps codes like "KB-1234" and API paths as one token instead of splitting them.
TOKEN_RE = re.compile(r"/[^\s<>{}\[\],;()]+|[\w]+(?:[-'][\w]+)*", re.UNICODE)
HTML_TAG_RE = re.compile(r"<[^>]+>")


# Stage 1 - Loading
# --------------------------------------------------------------------------

def load_knowledge_base(kb_path: str = DEFAULT_KB_PATH) -> pd.DataFrame:
    """
    Reads the raw KB CSV.
    """
    path = Path(kb_path)
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base not found: {path}")
    try:
        return pd.read_csv(path, keep_default_na=False)
    except Exception as exc:
        raise ValueError(f"Could not read knowledge base from {path}: {exc}") from exc


# Stage 2 - Defensive text normalization and tokenization
# (defensive: bundled KB is already clean; --input isn't guaranteed to be)
# --------------------------------------------------------------------------

def normalize_text(value: Any) -> str:
    """
    Normalizes unicode, strips HTML, collapses whitespace.
    """
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", text)
    text = HTML_TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """
    Tokenizes for BM25, preserving hyphenated codes and API paths.
    """
    return [tok.casefold() for tok in TOKEN_RE.findall(normalize_text(text))]


# Stage 3 - Deduplicate and preserve uncertainty
# --------------------------------------------------------------------------

def _unique_in_order(values) -> list:
    """
    Deduplicate a sequence, preserving first-seen order.
    """
    return list(dict.fromkeys(values))


def build_kb_storylines(kb: pd.DataFrame) -> pd.DataFrame:
    """
    Deduces on (subject, body); flags category/resolution disagreement
    instead of picking one.
    """
    records: list[dict[str, Any]] = []
    for (subject, body), group in kb.groupby(["subject", "body"], sort=False):
        categories = _unique_in_order(group["category"])
        resolutions = _unique_in_order(group["resolution"])
        priorities = list(group["priority"])

        category_conflict = len(categories) > 1
        resolution_conflict = len(resolutions) > 1

        records.append({
            "example_ticket_id": group["ticket_id"].iloc[0],
            "customer_names": _unique_in_order(group["customer_name"]),
            "subject": subject,
            "body": body,
            "category": categories[0] if not category_conflict else None,
            "resolution": resolutions[0] if not resolution_conflict else resolutions,
            "priorities": priorities,
            "priority_distribution": dict(Counter(priorities)),
            "plans": _unique_in_order(group["plan"]),
            "plan_distribution": dict(Counter(group["plan"])),
            "n_duplicates": int(len(group)),
            "category_conflict": category_conflict,
            "resolution_conflict": resolution_conflict,
            "grounding_eligible": not resolution_conflict,
        })
    return pd.DataFrame.from_records(records)


# Stage 3B - Data quality report
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class DataQualityReport:
    """
    Summary of dedup/conflict decisions.
    """
    raw_rows: int
    canonical_storylines: int
    duplicate_groups: int
    duplicate_rows_removed: int
    category_conflicts: int
    resolution_conflicts: int

    def to_dict(self) -> dict:
        return asdict(self)


def _build_data_quality_report(kb: pd.DataFrame, storylines: pd.DataFrame) -> DataQualityReport:
    """
    Computes dedup/conflict counts for the raw KB against its deduped storylines.
    """
    return DataQualityReport(
        raw_rows=int(len(kb)),
        canonical_storylines=int(len(storylines)),
        duplicate_groups=int((storylines["n_duplicates"] > 1).sum()),
        duplicate_rows_removed=int(len(kb) - len(storylines)),
        category_conflicts=int(storylines["category_conflict"].sum()),
        resolution_conflicts=int(storylines["resolution_conflict"].sum()),
    )


# Stage 4 - Coverage check over the reviewed term list
# --------------------------------------------------------------------------

def build_kb_corpus(kb: pd.DataFrame) -> str:
    """
    Joins the KB into one lowercase corpus for coverage checks.
    """
    return " ".join(kb["subject"] + " " + kb["body"] + " " + kb["resolution"]).lower()


def mentioned_known_terms(subject: str, body: str, terms: Sequence[str] = KNOWN_TERMS) -> list[str]:
    """
    Which curated terms this ticket mentions.
    """
    text = f"{subject} {body}"
    return [term for term in terms if re.search(re.escape(term), text, re.IGNORECASE)]


def _customer_name_ngrams(names: Sequence[str], min_len: int = 2) -> set[str]:
    """
    2-3 word windows of each customer name, so a customer name (e.g. "Cascade
    Dynamics") can be excluded without deleting an unrelated single-word term
    (e.g. "Cascade") that happens to be a substring of it.
    """
    ngrams: set[str] = set()
    for name in names:
        words = re.findall(r"[A-Za-z]+", str(name))
        for n in range(min_len, 4):
            for i in range(len(words) - n + 1):
                ngrams.add(" ".join(words[i:i + n]))
    return ngrams


def extract_candidate_terms(
        subject: str,
        body: str,
        customer_name: str = "",
        plan: str = "",
        stopwords: set[str] = GENERIC_CAP_STOPWORDS,
) -> set[str]:
    """
    Candidate terms found directly in this ticket's own text, independent of
    KNOWN_TERMS -- this is what lets the coverage check catch a term nobody
    curated in advance, not just re-confirm SCIM.
    """
    text = normalize_text(f"{subject} {body}")
    exclude = _customer_name_ngrams([customer_name]) | {plan} | stopwords

    candidates: set[str] = set()
    for match in CAP_PHRASE_RE.findall(text):
        words = match.split()
        while words and words[0] in exclude:
            words = words[1:]
        while words and words[-1] in exclude:
            words = words[:-1]
        if not words:
            continue
        term = " ".join(words)
        if term in exclude:
            continue
        candidates.add(term)
    return candidates


def find_ungrounded_terms(terms: Sequence[str], kb_corpus: str) -> list[str]:
    """
    Of the given terms, which have zero occurrences anywhere in the KB.
    """
    return [term for term in terms if not re.search(re.escape(term), kb_corpus, re.IGNORECASE)]


# Stage 5 - Build the retrieval index (one BM25 index, queried two ways)
# --------------------------------------------------------------------------

@dataclass
class KBIndex:
    storylines: pd.DataFrame  # aligned with bm25's internal document order
    bm25: BM25Okapi


def _index_text(storylines: pd.DataFrame) -> list[str]:
    """
    Text indexed per storyline: subject + body + resolution.
    """
    resolution = storylines["resolution"].apply(
        lambda r: " ".join(r) if isinstance(r, list) else (r or "")
    )
    return (storylines["subject"] + " " + storylines["body"] + " " + resolution).tolist()


def build_kb_index(storylines: pd.DataFrame) -> KBIndex:
    """
    Builds one BM25 index over storyline text, shared by both retrieval modes.
    """
    storylines = storylines.reset_index(drop=True)
    corpus = _index_text(storylines)
    bm25 = BM25Okapi([tokenize(doc) for doc in corpus])
    return KBIndex(storylines=storylines, bm25=bm25)


def _empty_retrieval_frame(storylines: pd.DataFrame) -> pd.DataFrame:
    """
    Empty retrieval result with the same columns plus a float score column.
    """
    empty = storylines.iloc[0:0].copy()
    empty["score"] = pd.Series(dtype="float64")
    return empty


def _bm25_top_k(index: KBIndex, query_tokens: list[str], k: int) -> pd.DataFrame:
    """
    Shared BM25 ranking step for both retrieval modes.
    """
    if not query_tokens:
        return _empty_retrieval_frame(index.storylines)
    scores = index.bm25.get_scores(query_tokens)
    top_idx = [i for i in scores.argsort()[::-1][:k] if scores[i] > 0]
    if not top_idx:
        return _empty_retrieval_frame(index.storylines)
    results = index.storylines.iloc[top_idx].copy()
    results["score"] = scores[top_idx]
    return results


# Stage 6 - Retrieve grounding context
# --------------------------------------------------------------------------

def retrieve_similar(
        index: KBIndex,
        subject: str,
        body: str,
        k: int = TOP_K_SIMILAR,
) -> pd.DataFrame:
    """
    Top-k storylines by overall similarity to the ticket.
    """
    return _bm25_top_k(index, tokenize(f"{subject} - {body}"), k)


def retrieve_term_context(
        index: KBIndex,
        term: str,
        k: int = TOP_K_TERM_MATCHES,
) -> pd.DataFrame:
    """
    Top-k storylines mentioning a specific term.
    """
    return _bm25_top_k(index, tokenize(term), k)


def build_ticket_context(
        index: KBIndex,
        subject: str,
        body: str,
        k: int = TOP_K_SIMILAR,
) -> list[dict[str, Any]]:
    """
    JSON-friendly grounding precedents for agent.py: general similarity only.
    Resolution is withheld (None) for storylines with unresolved conflicts.
    """
    matches = retrieve_similar(index, subject, body, k)
    context: list[dict[str, Any]] = []
    for row in matches.to_dict(orient="records"):
        context.append({
            "ticket_id": row["example_ticket_id"],
            "subject": row["subject"],
            "body": row["body"],
            "category": row["category"],
            "priority_distribution": row["priority_distribution"],
            "resolution": row["resolution"] if row["grounding_eligible"] else None,
            "n_duplicates": row["n_duplicates"],
            "score": row["score"],
            "grounding_eligible": row["grounding_eligible"],
        })
    return context


def _term_context_records(index: KBIndex, term: str, k: int = TOP_K_TERM_MATCHES) -> list[dict[str, Any]]:
    """
    JSON-friendly version of retrieve_term_context, same shape as build_ticket_context.
    """
    matches = retrieve_term_context(index, term, k)
    return [
        {
            "ticket_id": row["example_ticket_id"],
            "subject": row["subject"],
            "category": row["category"],
            "resolution": row["resolution"] if row["grounding_eligible"] else None,
            "score": row["score"],
            "grounding_eligible": row["grounding_eligible"],
        }
        for row in matches.to_dict(orient="records")
    ]


@dataclass
class PreprocessedKB:
    storylines: pd.DataFrame
    kb_corpus: str
    quality_report: DataQualityReport
    index: KBIndex

    def context_for(
            self, subject: str, body: str, customer_name: str = "", plan: str = ""
    ) -> dict[str, Any]:
        """
        Convenience wrapper used by agent.py for each incoming ticket.

        Two independent term sets, deliberately kept separate:
        - `mentioned_known_terms` (from KNOWN_TERMS) drives `term_context`,
          the per-term retrieval search -- curated, low-noise.
        - `extract_candidate_terms` (from the ticket's own text) drives
          `new_candidate_terms` (candidates not on our curated list)

        `similar` and `term_context` are deduplicated by ticket_id:
        """
        known = mentioned_known_terms(subject, body)
        candidates = extract_candidate_terms(subject, body, customer_name, plan)

        similar = build_ticket_context(self.index, subject, body)
        seen_ids = {record["ticket_id"] for record in similar}

        term_context: dict[str, list[dict[str, Any]]] = {}
        for term in known:
            new_records = [
                record for record in _term_context_records(self.index, term)
                if record["ticket_id"] not in seen_ids
            ]
            seen_ids.update(record["ticket_id"] for record in new_records)
            term_context[term] = new_records

        return {
            "similar": similar,
            "mentioned_known_terms": known,
            "term_context": term_context,
            "new_candidate_terms": sorted(candidates - set(known)),
            "ungrounded_terms": find_ungrounded_terms(sorted(candidates | set(known)), self.kb_corpus),
        }


def preprocess_knowledge_base(kb_path: str = DEFAULT_KB_PATH) -> PreprocessedKB:
    """
    Stage 2 entry point: builds every grounding artifact once per pipeline run.
    """
    kb = load_knowledge_base(kb_path)
    storylines = build_kb_storylines(kb)

    return PreprocessedKB(
        storylines=storylines,
        kb_corpus=build_kb_corpus(kb),
        quality_report=_build_data_quality_report(kb, storylines),
        index=build_kb_index(storylines),
    )
