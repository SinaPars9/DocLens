# Evaluation Results — DocLens

## Run Metadata
- **Run Date**: 2027-01-01 (15:34 local; 12:04 UTC)
- **Branch / Commit**: `eval/phase0-baseline`, code at `e11857b` (report commit `d532ded`)
- **Gold Set**: 50 questions (20 Northstar, 15 Transformers paper, 15 Safety science paper)
- **Build Mode**: Fast Mode (`use_llm_context=False`), fresh index of 169 chunks / 65 parents (`c83ebf5cc10d`); build took 131 s
- **Semantic Cache**: disabled (`DISABLE_SEMANTIC_CACHE=True`), so every question ran retrieval and generation
- **Generation Model**: `claude-haiku-5-5`
- **Rewriter / Judge Model**: `gpt-6-luna` (judge prompt `v2`, 2 attempts)
- **Pipeline Version**: `v4`; `TOP_K_RETRIEVE=25`, `TOP_K_FINAL=10`
- **Actual Spend**: $0.0210 (≈ 6.3k T at 299,800 T/USD), including the one-question dry run — `claude-haiku-5-5` $0.0158 (51 requests), `gpt-6-luna` $0.0052 (104 requests). Balance 68,728 → 62,352 T.
- **Report**: `eval_suite/baselines/phase0_fast_mode.json` (per-question records, stage results, full run metadata)

## Results

| Metric | Value |
|--------|-------|
| Total Questions | 50 (44 answerable, 6 abstention) |
| Judge Errors | 0 |
| Retrieval Recall@10 | 100.0% (44/44) |
| Retrieval MRR@10 | 0.803 |
| Retrieval nDCG@10 | 0.853 |
| Answer Accuracy | 100.0% (44/44) |
| Abstention Precision | 100.0% (TP=5, FP=0) |
| Abstention Recall | 83.3% (5/6, FN=1) |
| Faithfulness | 33.3% (20/44) — understated, see Caveats |
| Verifier Pass Rate | 75.0% (33/44 answerable) |
| Verifier Wrong-OK | n/a — 0 answers judged incorrect, nothing to check |
| Latency p50 / p95 | 10.98 s / 16.21 s (50 questions in 602.9 s, ~10 min) |
| Approx Tokens (chars/4) | context ~62.7k, answers ~6.6k (judge-truncated context) |

### By Category

| Category | Total | Recall@10 | MRR@10 | nDCG@10 | Answer Accuracy |
|----------|-------|-----------|--------|---------|-----------------|
| numerical | 17 | 100.0% | 0.824 | 0.868 | 100.0% |
| comparison | 4 | 100.0% | 0.875 | 0.908 | 100.0% |
| simple | 7 | 100.0% | 0.893 | 0.919 | 100.0% |
| followup | 4 | 100.0% | 0.542 | 0.658 | 100.0% |
| definition | 5 | 100.0% | 0.767 | 0.826 | 100.0% |
| concept | 5 | 100.0% | 0.717 | 0.786 | 100.0% |
| table_extraction | 2 | 100.0% | 1.000 | 1.000 | 100.0% |
| abstention | 6 | n/a | n/a | n/a | P 100.0% / R 83.3% |

### By Document

| Document | Total | Recall@10 | MRR@10 | nDCG@10 | Answer Correct | Abstention P / R |
|----------|-------|-----------|--------|---------|----------------|------------------|
| northstar_financial.pdf | 20 | 100.0% | 0.796 | 0.848 | 100.0% | 100.0% / 50.0% (1/2) |
| transformers_paper.pdf | 15 | 100.0% | 0.923 | 0.943 | 100.0% | 100.0% / 100.0% |
| safety_science.pdf | 15 | 100.0% | 0.692 | 0.769 | 100.0% | 100.0% / 100.0% |

### By Level

| Level | Total | Recall@10 | MRR@10 | nDCG@10 | Answer Accuracy |
|-------|-------|-----------|--------|---------|-----------------|
| easy | 22 | 100.0% | 0.826 | 0.869 | 100.0% |
| medium | 13 | 100.0% | 0.731 | 0.799 | 100.0% |
| hard | 8 | 100.0% | 0.833 | 0.875 | 100.0% |
| challenging | 1 | 100.0% | 1.000 | 1.000 | 100.0% |
| unanswerable | 6 | n/a | n/a | n/a | P 100.0% / R 83.3% |

## Caveats

- **Faithfulness is understated by judge context truncation.** `format_contexts()` gives the judge at most 1,200 chars per parent page and 6,000 chars total (≈1,500 tokens), while the generator received the full parent pages and tables. Judge reasons match that cap: `ns_04` — "the retrieved context does not contain the 2023 revenue or the cited tables"; `tf_03` — "the retrieved context does not state that the library uses Apache 2.0". 30 of 44 answerable answers were marked `faithful=False` and 20 `context_supports=False`, despite all 44 being judged correct against the expected answer. Treat these two metrics as lower bounds, not proof of unfaithful answers; the fix is to raise the judge limits (or pass the full generation context) and re-judge (the judge cache makes that cheap).
- **Abstention FN is a judge artifact.** `ns_17` (projected 2026 revenue) got a declining answer ("The information is not in the provided context…"), but the judge returned `ANSWER_GIVEN: YES` with `MATCHES_EXPECTED: YES`, so it counts as a missed abstention. No pipeline-level refusals happened (`refused=0`); all six abstentions were the model declining in text. Northstar's 50% abstention recall is this single question.
- **Verifier flagged 11 of 44 answerable answers** (`ns_02, ns_06, ns_09, ns_11, ns_12, ns_13, ns_14, ns_15, ns_19, sf_01, sf_08`), all of which the LLM judge marked correct. The report stores claim counts only (not flagged claim statuses); the verifier checks numeric claims only, so qualitative disagreements are not covered.
- **Verifier wrong-ok rate is unmeasured** here: it is defined over judge-incorrect answers, and there were none.
- **Latency** covers question processing only (rewrite + retrieval + generation + judge), not the 131 s index build. It is machine-dependent; record it, do not gate on it.

## Regression Threshold (set from this run)

A change is a regression if any rate or score drops more than **3 points** below this baseline:

| Metric | Baseline | Floor |
|--------|----------|-------|
| Recall@10 | 1.000 | 0.970 |
| MRR@10 | 0.803 | 0.773 |
| nDCG@10 | 0.853 | 0.823 |
| Answer accuracy | 1.000 | 0.970 |
| Abstention precision | 1.000 | 0.970 |
| Abstention recall | 0.833 | 0.803 |
| Verifier pass rate | 0.750 | 0.720 |
| Faithfulness (judge, truncated) | 0.333 | 0.303 |

Roadmap Stable-English targets (gates before Persian): Recall@10 ≥ 0.90 ✓, MRR@10 ≥ 0.75 ✓, nDCG@10 ≥ 0.80 ✓, accuracy ≥ 0.85 ✓, abstention P/R ≥ 0.85 (R 0.833, one judge artifact), faithfulness ≥ 0.90 not measurable as currently judged, verifier wrong-ok < 5% unmeasured.

## Reproduce

```bash
python eval_suite/run_eval.py
```

Use a fresh build (`SKIP_BUILD=False`), `USE_LLM_CONTEXT=False`, `DISABLE_SEMANTIC_CACHE=True`. A one-question dry run (`--ids ns_01 --limit 1`) costs ≈ $0.0003. `eval_suite/baselines/phase0_fast_mode.json` is the committed Phase 0 baseline; replace it only together with an updated `eval_results.md`. `run_eval.py` writes fresh runs to the ignored `eval_suite/eval_report.json` (override with `--report PATH`).
