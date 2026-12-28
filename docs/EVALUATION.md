# Evaluation

Run `python scripts/evaluate.py --hybrid` for the 100 provisional calibration records. Supply
`--acceptable-pages PATH` if the unchanged `data/eval/acceptable_pages.json` is elsewhere.
Add `--include-holdout` only after the retrieval implementation is frozen. To populate the
pinned local model cache explicitly, run `python scripts/download_models.py`.
Without cached models, the hosted app uses BM25.

## Retrieval experiments

All method selection used only the 55 labeled calibration questions (54 policy-supported,
one explicit-negative). A hit means the original expected (PDF, physical page) or any
additional acceptable page listed in `additional_acceptable_pages`. Multiple chunks on the
same page count as one ranked page; an unreturned page contributes zero reciprocal rank.
Ranks are measured before answer filtering. The holdout labels were not used for method
selection.

| Change (55 questions) | BM25 hit@1 | BM25 hit@3 | BM25 MRR | Hybrid hit@1 | Hybrid hit@3 | Hybrid MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 1,000-character chunks, original MiniLM L6 models | 30/55 | 43/55 | .6977 | 39/55 | 47/55 | .7914 |
| Numbered policy sections | 29/55 | 46/55 | .6926 | 35/55 | 49/55 | .7632 |
| Add document title and section heading | 27/55 | 46/55 | .6755 | 39/55 | 52/55 | .8190 |
| Split on subheadings within sections, keep title/heading context | 32/55 | 46/55 | .7251 | 41/55 | 51/55 | .8409 |
| BGE-small-en-v1.5 embeddings, original L6 reranker | 32/55 | 46/55 | .7251 | 41/55 | 51/55 | .8391 |
| BGE-small + MiniLM-L12 cross-encoder | 32/55 | 46/55 | .7251 | 44/55 | 52/55 | .8673 |
| BGE-small + Mixedbread xsmall (BF16 trial) | 32/55 | 46/55 | .7251 | 42/55 | 49/55 | .8400 |
| BGE-small + L12, normalized BM25, 6 candidates per retriever, 25% first-stage / 75% reranker rank fusion | 32/55 | 46/55 | .7251 | 45/55 | 53/55 | .8909 |
| **Final: add BGE retrieval query instruction** | **32/55 (58.2%)** | **46/55 (83.6%)** | **.7251** | **46/55 (83.6%)** | **53/55 (96.4%)** | **.8970** |

The subheading split keeps each chunk on its original physical page; search context is
separate from the exact extracted text used for citations. The hosted app and evaluator
use the same 166 section passages. Legacy fixed chunks remain available for existing
demo-answer cache and Chroma index bindings. BGE-small and MiniLM-L12 are pinned by
revision; the base BGE reranker has over 1 GB of unquantized weights and was not chosen.
A trial of a quantized alternative was blocked by an unexpected telemetry connection and
was not scored. Mixedbread was slower and ranked worse. The 90% hit@1 target
requires 50/55 hits and **was not met** (46/55, four short). No question-specific rules
or holdout-based tuning were used.

The final six-candidate fusion improved calibration hit@1 and hit@3 relative to the
untuned 12-candidate hybrid; wider candidate sets and heavier first-stage fusion did
not improve both. The selected hybrid measured 880 MiB peak process RSS for the full
100-question calibration with Streamlit imported, and 851 MiB for a fresh review-app
import and first hybrid ranking, on the Linux CPU workspace. This is not a measurement
of the deployed Community Cloud instance.

## Answer decisions on the 100 calibration records

| Classification (count / drafted / abstained) | BM25 | Hybrid |
| --- | ---: | ---: |
| policy-supported | 54 / 51 / 3 | 54 / 48 / 6 |
| partial | 18 / 16 / 2 | 18 / 17 / 1 |
| policy-only-not-implemented | 15 / 14 / 1 | 15 / 14 / 1 |
| unsupported/TBD | 12 / 4 / 8 | 12 / 4 / 8 |
| explicit-negative | 1 / 0 / 1 | 1 / 0 / 1 |

The original fixed-chunk BM25 pipeline also drafted 51/54 policy-supported records
and abstained on 3, not 54/54 as previously reported. The final ranking improves
retrieval, not necessarily draft coverage. Final document hit@5 was 53/55 (96.4%)
for BM25 and 55/55 (100%) for hybrid.

## Holdout questions

One reporting pass after freezing the method, using `holdout_acceptable_pages` only
for scoring. Of the 20 unseen questions, 12 have acceptable-page labels.

| Retrieval metric | BM25 | Hybrid |
| --- | ---: | ---: |
| Page hit@1 | 10/12 (83.3%) | 12/12 (100%) |
| Page hit@3 | 11/12 (91.7%) | 12/12 (100%) |

| Decision count | BM25 | Hybrid |
| --- | ---: | ---: |
| Labeled questions | 20 | 20 |
| Unrecognized records | 0 | 0 |
| Expected to draft | 12 | 12 |
| Expected to abstain | 8 | 8 |
| Drafted | 12 | 10 |
| Abstained | 8 | 10 |
| Drafted when expected to draft | 11 | 10 |
| Abstained when expected to abstain | 7 | 8 |

The full non-model test suite passed with model caches unavailable:
`pytest -m "not model" -q` — 266 passed, 6 deselected in 34.25 seconds.
