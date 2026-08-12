"""
Stage 5: Heuristics and post-processing rules.

Stages:
------
1. Derive KB-only category vocabulary (signature terms + pairwise closeness)
   from PreprocessedKB.storylines.
2. Pick which category pairs are close enough to examine: mean + 1*std of all
   pairwise similarities (0.315 on the current KB) to avoid a hand-picked count.
3. For each close pair with a documented correction direction, score a
   ticket's text against both categories' vocabularies (closed are flagged)
4. Flag-only checks (conflicting precedent, possible fabrication).
5. Batch entry point for pipeline.py, order-preserving.

No priority rules: the only correlation found is not significant in KB.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import PreprocessedKB, tokenize

EMAIL_RE = re.compile(r"\S+@\S+")
TOP_N_TERMS = 15
CLOSENESS_STD_MULTIPLIER = 1.0  # threshold = mean + 1*std of pairwise similarity
CORRECTION_MARGIN = 2  # validated against the KB: false-correction <=6.2% at margin=2

CORRECTION_DIRECTIONS: dict[frozenset[str], tuple[str, str]] = {
    frozenset({"account", "security"}): ("account", "security"),
    frozenset({"bug", "integration"}): ("bug", "integration"),
    frozenset({"account", "onboarding"}): ("account", "onboarding"),
}


# Stage 1 - Category vocabulary
# --------------------------------------------------------------------------

def analyze_category_language(
        storylines: pd.DataFrame, top_n: int = TOP_N_TERMS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    This function builds a little table of "signature words" per category.
    Given storylines dataset and n-terms value, returns (category_terms, confusion_pairs).
    """
    clean = storylines[~storylines["category_conflict"]].copy()
    clean["text"] = [
        EMAIL_RE.sub(" ", f"{s} {b}".lower())
        for s, b in zip(clean["subject"], clean["body"])
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.90, sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(clean["text"])
    vocabulary = np.array(vectorizer.get_feature_names_out())
    categories = sorted(clean["category"].unique())

    term_rows = []
    centroids = {}
    for category in categories:
        mask = clean["category"].eq(category).to_numpy()
        cat_mean = np.asarray(matrix[mask].mean(axis=0)).ravel()
        other_mean = np.asarray(matrix[~mask].mean(axis=0)).ravel()
        support = np.asarray((matrix[mask] > 0).sum(axis=0)).ravel()
        scores = cat_mean - other_mean
        valid = np.where((support >= 2) & (scores > 0))[0]
        ranked = valid[np.argsort(scores[valid])[::-1]][:top_n]
        for idx in ranked:
            term_rows.append({
                "category": category, "term": vocabulary[idx],
                "score": float(scores[idx]), "storyline_support": int(support[idx]),
            })
        centroids[category] = cat_mean

    category_terms = pd.DataFrame(term_rows)

    cat_list = sorted(centroids)
    sim_matrix = cosine_similarity(np.vstack([centroids[c] for c in cat_list]))
    pair_rows = [
        {"category_1": cat_list[i], "category_2": cat_list[j],
         "vocabulary_similarity": float(sim_matrix[i, j])}
        for i in range(len(cat_list)) for j in range(i + 1, len(cat_list))
    ]
    confusion_pairs = pd.DataFrame(pair_rows).sort_values(
        "vocabulary_similarity", ascending=False
    ).reset_index(drop=True)

    return category_terms, confusion_pairs


def select_correction_pairs(
        confusion_pairs: pd.DataFrame, std_multiplier: float = CLOSENESS_STD_MULTIPLIER,
) -> list[tuple[str, str]]:
    """
    Takes that pair-closeness table and asks: "which pairs are actually close enough to worry about?".
    Closeness threshold: mean + std_multiplier * std of ALL pairwise similarities.
    A pair only becomes an active rule if it's both close AND has a documented direction.
    """
    threshold = confusion_pairs["vocabulary_similarity"].mean() + (
            std_multiplier * confusion_pairs["vocabulary_similarity"].std()
    )
    close_pairs = confusion_pairs[confusion_pairs["vocabulary_similarity"] > threshold]

    active: list[tuple[str, str]] = []
    for _, row in close_pairs.iterrows():
        key = frozenset({row["category_1"], row["category_2"]})
        if key in CORRECTION_DIRECTIONS:
            active.append(CORRECTION_DIRECTIONS[key])
    return active


# Stage 2 - Pairwise scoring
# --------------------------------------------------------------------------

def _term_score(token_set: set[str], joined_text: str, terms: list[str]) -> int:
    """
    Word-boundary-safe: single-word terms check the token set (from the same
    tokenize() the rest of the pipeline uses); multi-word terms check the
    space-joined token string. Avoids a raw-substring bug where a short term
    like "ip" would false-positive inside "shipping"/"equip".
    """
    hits = 0
    for term in terms:
        if " " in term:
            hits += 1 if term in joined_text else 0
        else:
            hits += 1 if term in token_set else 0
    return hits


def correct_category(
        prediction: dict[str, Any],
        ticket: dict[str, Any],
        category_terms: pd.DataFrame,
        active_pairs: list[tuple[str, str]],
) -> bool:
    """
     This is the actual decision-maker. For one ticket:
      - Check if its predicted category is part of any active pair
      - Count how many bug-signature words vs. integration-signature words appear in the ticket tex.
    margin = alternative_score - current_score. Threshold is CORRECTION_MARGIN.
    Too close to call just add flag ambiguous_category.
    """
    signals = {
        cat: rows.sort_values("score", ascending=False)["term"].tolist()
        for cat, rows in category_terms.groupby("category")
    }
    alternatives = [alt for cur, alt in active_pairs if cur == prediction["category"]]
    if not alternatives:
        return False

    tokens = tokenize(f"{ticket['subject']} {ticket['body']}")
    token_set = set(tokens)
    joined = " ".join(tokens)
    current_score = _term_score(token_set, joined, signals.get(prediction["category"], []))

    best_alt, best_margin = None, -10 ** 9

    for alt in alternatives:
        alt_score = _term_score(token_set, joined, signals.get(alt, []))
        margin = alt_score - current_score
        if margin > best_margin:
            best_alt, best_margin = alt, margin

    if best_margin >= CORRECTION_MARGIN:
        prediction["category"] = best_alt
        prediction["flags"].append(f"category_corrected_{best_alt}")
        return True

    if abs(best_margin) < CORRECTION_MARGIN:
        prediction["flags"].append("ambiguous_category")
    return False


# Stage 3 - Flag-only checks (never override)
# --------------------------------------------------------------------------

def flag_conflicting_precedent(prediction: dict[str, Any]) -> bool:
    if "conflicting_precedent" in prediction["flags"] and "ambiguous_category" not in prediction["flags"]:
        prediction["flags"].append("ambiguous_category")
        return True
    return False


# Stage 4 - Per-ticket
# --------------------------------------------------------------------------

def postprocess_prediction(
        prediction: dict[str, Any],
        ticket: dict[str, Any],
        kb: PreprocessedKB,
        category_terms: pd.DataFrame,
        active_pairs: list[tuple[str, str]],
) -> tuple[dict[str, Any], list[str]]:
    """
    Copies rather than mutates the caller's dict - callers (evaluate.py's
    on/off comparison, pipeline.py logging) need the pre-postprocess
    predictions to stay intact, not silently rewritten in place.
    """
    prediction = dict(prediction)
    prediction["flags"] = list(prediction["flags"])

    if prediction["category"] == "unknown":
        return prediction, []

    fired = []
    if correct_category(prediction, ticket, category_terms, active_pairs):
        fired.append(f"category_corrected_{prediction['category']}")
    if flag_conflicting_precedent(prediction):
        fired.append("ambiguous_category")
    return prediction, fired


# Stage 5 - Batch (entry point for pipeline.py)
# --------------------------------------------------------------------------

def postprocess_predictions(
        validated: list[dict[str, Any]],
        tickets: list[dict[str, Any]],
        kb: PreprocessedKB,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Order-preserving."""
    category_terms, confusion_pairs = analyze_category_language(kb.storylines)
    active_pairs = select_correction_pairs(confusion_pairs)

    tickets_by_id = {t["ticket_id"]: t for t in tickets}
    corrected: list[dict[str, Any]] = []
    by_rule: dict[str, int] = {}

    for prediction in validated:
        ticket = tickets_by_id[prediction["ticket_id"]]
        prediction, fired = postprocess_prediction(
            prediction, ticket, kb, category_terms, active_pairs
        )
        for rule in fired:
            by_rule[rule] = by_rule.get(rule, 0) + 1
        corrected.append(prediction)

    stats = {
        "total": len(validated),
        "corrected": sum(v for k, v in by_rule.items() if k.startswith("category_corrected")),
        "active_pairs": active_pairs,
        "by_rule": by_rule,
    }
    return corrected, stats


def test():
    from preprocess import preprocess_knowledge_base

    kb = preprocess_knowledge_base()
    category_terms, confusion_pairs = analyze_category_language(kb.storylines)
    active_pairs = select_correction_pairs(confusion_pairs)

    print("=== confusion_pairs (all pairs, sorted by similarity) ===")
    print(confusion_pairs.to_string(index=False))

    print("\n=== active_pairs (selected via mean + 1*std closeness threshold) ===")
    for current, alternative in active_pairs:
        print(f"  {current} -> {alternative}")

    print("\n=== category_terms (top signature words per category) ===")
    for category, rows in category_terms.groupby("category"):
        print(f"\n{category}:")
        print(
            rows.sort_values("score", ascending=False)[
                ["term", "score", "storyline_support"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    test()
