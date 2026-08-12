# Relay - Support Ticket Triage Pipeline

An LLM powered pipeline that classifies incoming B2B SaaS support tickets (category +
priority) and drafts a grounded first response, using a historical knowledge base as
retrieval context rather than any fine-tuning.

Support teams handle the same categories of tickets over and over, yet each one still needs reading, routing, and a first reply. 
Relay is an LLM pipeline that automates that first pass - classifying each ticket and drafting a response grounded in how similar issues were resolved before. 
The emphasis throughout is on reliability: validating the model's output, correcting it with domain heuristics, and measuring response quality with an LLM-judge rather than trusting it blindly.

## What it does

Given a support ticket (subject, body, customer plan), the pipeline:

1. Retrieves similar historical tickets from a knowledge base for grounding
2. Classifies the ticket into a `category` and `priority`
3. Drafts a short first-response that references specific product features, workarounds,
   or known issues from precedent - not generic "we're looking into it" replies
4. Validates and heuristically corrects the LLM output before it's returned

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────────────┐
│  1. LOAD     │───▶│ 2. PREPROCESS │───▶│ 3. LLM CLASSIFICATION │
│  DATA        │    │              │    │                      │
└─────────────┘    └──────────────┘    └──────────┬───────────┘
                                                    ▼
┌──────────────┐    ┌──────────────────┐    ┌──────────────┐
│ 6. EVALUATE  │◀───│ 5. POSTPROCESS   │◀───│ 4. VALIDATE  │
│              │    │  (heuristics)    │    │              │
└──────┬───────┘    └──────────────────┘    └──────────────┘
       ▼
┌──────────────┐
│ 7. ERROR     │
│  ANALYSIS    │
└──────────────┘
```

| Stage | File | Purpose |
|---|---|---|
| 1. Load Data | `src/pipeline.py` | Read the knowledge base and ticket set |
| 2. Preprocess | `src/preprocess.py` | Dedupe the KB into storylines, build a BM25 index, track known product vocabulary |
| 3. LLM Classification | `src/agent.py` | Send ticket + retrieved KB context to an LLM, get structured JSON back |
| 4. Validate | `src/validate.py` | Enforce JSON shape, enum values, required fields; track failure rate |
| 5. Heuristics & Post-processing | `src/postprocess.py` | Rule-based category corrections from KB signature-term similarity |
| 6. Evaluate | `src/evaluate.py` | Category/priority accuracy + LLM-judge response-quality scoring |
| 7. Error Analysis | `src/analyze.py` | Categorize incorrect predictions by root cause |

`src/pipeline.py` is the entry point and wires all stages together.

## Setup

Requires Python 3.11+.

```bash
pip install -r requirements.txt
cp .env.example .env          # add your own OPENAI_API_KEY
```

## Usage

```bash
# Run the pipeline on the bundled dev set
python src/pipeline.py

# Run pipeline + evaluation + error analysis
python src/pipeline.py --eval

# Run against an arbitrary ticket file
python src/pipeline.py --input <tickets.json> --output <predictions.json>

# Reuse cached LLM results from a previous run (skips re-calling the model
# when only downstream logic changed). Off by default -- a plain run always
# calls the LLM fresh.
python src/pipeline.py --eval --cache
```

## Output contract

```json
{
  "ticket_id": "EVAL-001",
  "category": "bug",
  "priority": "high",
  "response": "...",
  "flags": []
}
```

`category` ∈ `billing | bug | feature_request | account | integration | onboarding | security | performance`


`priority` ∈ `low | medium | high | critical`

`flags` is populated by three stages, in pipeline order, and can contain zero or more of:

| Flag | Stage | Meaning |
|---|---|---|
| `no_precedent` | agent.py | No similar ticket found in the knowledge base |
| `conflicting_precedent` | agent.py | Similar tickets exist but disagree on category/resolution, so none is grounding-eligible |
| `ungrounded_terms` | agent.py | Ticket mentions a term with zero occurrences anywhere in the KB |
| `llm_api_error` | validate.py | The LLM call failed (timeout, rate limit, etc.) -- response falls back |
| `llm_parse_error` | validate.py | The LLM's output didn't parse into the expected schema -- response falls back |
| `schema_violation` | validate.py | Parsed output failed contract validation (bad enum, empty response) -- response falls back |
| `escalate_to_human` | validate.py | Always paired with one of the three failure flags above -- `category`/`priority` are `"unknown"` and `response` is a generic fallback message |
| `category_corrected_<category>` | postprocess.py | Heuristic term-similarity rule overrode the LLM's category prediction |
| `ambiguous_category` | postprocess.py | Category correction was considered but the signal was too close to call |

## Data

- `data/knowledge_base.csv` - 308 synthetic historical support tickets with resolutions,
  used as retrieval context. This is fictional data written for the exercise this project
  grew out of (no real company or customer data involved), deliberately built to be
  raw/unaudited rather than a clean training set: it has duplicate storylines and
  inconsistent priority labeling on otherwise-identical tickets. (That's intentional - see the Design notes below for what it meant for the pipeline.)
- `data/eval_set.json` - 46 labeled tickets (ticket + expected category/priority) used for
  dev-time evaluation via `--eval`.

## Results

From the latest `--eval` run (`output/eval_results.json`), 46-ticket dev set:

| Metric | Score |
|---|---|
| Category accuracy | 82.6% (83.7% with partial credit) |
| Priority accuracy | 69.6% |
| Response quality (LLM-judge, composite) | 0.80 |

<details>
<summary>Per-category breakdown</summary>

| Category | n | Exact match | Quality (composite) |
|---|---|---|---|
| account | 6 | 66.7% | 0.93 |
| billing | 4 | 75.0% | 0.89 |
| bug | 11 | 72.7% | 0.77 |
| feature_request | 5 | 100% | 0.72 |
| integration | 8 | 87.5% | 0.71 |
| onboarding | 5 | 80.0% | 0.91 |
| performance | 4 | 100% | 0.77 |
| security | 3 | 100% | 0.78 |

</details>

Priority is the weaker signal (69.6% vs. 82.6% for category) - most confusion is adjacent
severity levels (e.g. `medium` predicted as `low`), not wild misses, per `output/error_analysis.json`.

Note: `--eval` mode writes `output/eval_results.json` and `output/error_analysis.json` only
- it doesn't write `output/predictions.json`, since that file is specifically the
`--input`/`--output` contract for scoring an arbitrary ticket set. To see raw predictions on
the bundled data, run `python src/pipeline.py` (no flags) or `--input data/eval_set.json
--output output/predictions.json`.

## Design notes

- Exploratory analysis is in `eda.ipynb`.
- Retrieval is BM25 over a deduplicated KB (lexical, not embeddings - chosen to handle
in-domain vocabulary the base model wouldn't otherwise ground on), with deterministic
groundedness flags.
- The most interesting challenge here wasn't the model - it was the data. The knowledge base is deliberately unaudited, with duplicate storylines and inconsistent priority labels, and because every response is grounded in it, anything wrong propagates confidently and invisibly. 
- Most of the leverage came from the preprocessing stage: deduplicating storylines into coherent narratives and extracting the product vocabulary the base model wouldn't otherwise recognize. 
