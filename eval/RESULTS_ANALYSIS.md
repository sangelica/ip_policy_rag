# Results analysis

A dated journal of eval-run analyses: what the numbers say, what is behind them, and what to do next.
Each entry covers one run (or a small set of runs). Raw logs and `summary_*.json` files are in `eval/output/<date>/` (git-ignored); this file keeps the conclusions.

**Entry format:** run and settings · headline metrics · what's good · what to look at · next steps.

**Metric definitions** (printed by `eval/test_run_eval.py` at the end of a run):
- `hit@k`: share of answerable questions with an expected page in the final top-k chunks the LLM saw (after any rewrite).
- `rank1_rate`: share with an expected page ranked 1st.
- `mrr@k`: mean of 1/rank of the first expected page (0 if not in the top k).
- `refusal_accuracy`: share of unanswerable questions answered with `found: False` and no citations.
- `false_refusals`: answerable questions where the model said `found: False`.
- `answers_without_citation`: answerable questions with `found: True` but no verified citation.
- Relevance is page-level: a chunk counts if it is on an expected page of the expected source.

---

## 2026-11-27 — R14: rewrite loop (`generate → rewrite` when `found` is False)

**Files:** `eval/output/2026-11-27/summary_2040_R14_rewrite.json`
**Settings:** Ollama (qwen2.5:7b), hybrid retrieval, chunk 700/100, `candidates_k` 10, `top_k` 4, reranker off, `max_retries` 1. Golden set: 23 questions (3 unanswerable).

### Headline metrics

| Metric | Printed | Corrected | Note |
|---|---|---|---|
| Passed | 23 / 23 | 23 / 23 | |
| hit@4 | 0.800 | **1.000** (20/20) | see bug below |
| rank1_rate | 0.700 | **0.900** (18/20) | Q6 and Q16 ranked 2nd |
| mrr@4 | 0.750 | **0.950** | |
| refusal_accuracy | 1 | 1.000 (3/3) | |
| false_refusals | 0 | 0 | |
| answers_without_citation | 0 | 0 | |
| rewrites | 3 | 3 | all on unanswerable questions |
| fallbacks | 0 | 0 | |
| avg / median / max total (s) | 19.9 / 20.1 / 31.3 | | R11: 17.3 avg |
| avg generate / retrieve (s) | 19.0 / 0.17 | | R11: 17.1 / 0.17 |

**Metric bug:** Q0, Q1, Q2 and Q4 (PA2025-0002) have no `expected_source` in the golden set. `first_expected_rank()` required the chunk's source to equal it, so these four showed `rank=None` although they passed with page-1 citations. The corrected values above treat a missing `expected_source` as "any source". Also, `pass_rate` and `refusal_accuracy` print as `1` rather than `1.000`, because an average of booleans comes out as an integer.

### What's good
- 23 / 23 passed, all 3 unanswerable questions refused correctly, no false refusals, no answers without a citation, no fallbacks.
- With the corrected metrics, retrieval is strong: an expected page is in the top 4 for every answerable question, and ranked 1st for 18 of 20.
- The new rewrite prompt produces sensible wording, e.g. Konsulta → "What services are covered by PhilHealth Konsulta?"

### What to look at
1. **Q18 passes, but the answer is wrong.** "The payments to GAMOT facilities are made through the DACPS DCheck or other modes of payment." It is read from the annex payment form's garbled checkboxes (p14). It passes only because:
   - page 14 was added to Q18's `expected_pages`, and
   - `contains()` matches "ACPS" inside "DACPS".

   The circular says payments are through ACPS only (p24, item 6). No rewrite happened, because the model said `found: True`.
2. **Rewrites ran only on unanswerable questions**, where they can't help, since the topic isn't in the corpus.

   | Question | Rewrite (s) | Total (s) | Rewritten query |
   |---|---|---|---|
   | Q3 Konsulta | 5.2 | 23.0 | What services are covered by PhilHealth Konsulta? |
   | Q20 metformin | 5.6 | 22.1 | *(identical to the original)* |
   | Q21 fine | 6.7 | 31.3 | …violates this circular according to PhilHealth? |

   Questions with a rewrite averaged 25.5 s, against 19.0 s without.
3. **Latency went up:** 19.9 s average, against 17.3 s in R11. This is partly the 3 rewrites (each one adds a rewrite call and a second Generate) and partly a slower Generate this run (19.0 s vs 17.1 s). Generate time varies between runs, so compare several runs before concluding.

