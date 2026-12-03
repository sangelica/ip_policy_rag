
## 2026-12-03 — R26: lead-in chunks + OCR-tolerant quote matching (68 / 68)

**Files:** `eval/output/2026-12-03/summary_1719.json` (log `r26.txt`, readable report `r26_readable.md`). First R26 run: `summary_1409.json` (same result, before the `repair` → `ocr_tolerant` rename). Baseline R24: `summary_0933.json`.
**Settings:** Ollama (qwen2.5:7b), hybrid retrieval, chunk 700/100, `candidates_k` 10, `fused_k` 10, reranker on (bge-reranker-base), `top_k` 4, `max_retries` 1, `citations.match: loose`, `retrieval.neighbours: 1`. **New:** `ingest.lead_in: true` (re-ingested), `citations.ocr_tolerant: true`. Golden set v2.1: 68 questions (10 unanswerable).

### Headline metrics

| Metric | R24 (0933) | R26 (1409) | R26 rerun (1719) |
|---|---|---|---|
| Passed | 66 / 68 | **68 / 68** | **68 / 68** |
| Failed | Q5, Q8 | none | none |
| hit@4 | 1.000 | 1.000 | 1.000 |
| rank1_rate | 0.897 | 0.897 | 0.897 |
| mrr@4 | 0.945 | 0.948 | 0.948 |
| refusal_accuracy | 1.000 | 1.000 | 1.000 |
| false_refusals | 2 | **0** | **0** |
| fallbacks | 1 | **0** | **0** |
| rewrites | 11 | 10 | 10 |
| avg / max total (s) | 25.0 / 38.2 | 26.7 / 53.9 | 36.9 / 71.2 |
| avg generate (s) | 22.3 | 24.2 | 33.6 |

### What's good
- **Q8 fixed by the lead-in.** The answer chunk 0002 p4-c4 starts at "b. Coordination…", so the words the question uses were only in the lead-in in p4-c3. With the lead-in copied in ("3. Upon receiving the written notice… the concerned PhilHealth Regional Office (PRO) shall…"), p4-c4 went from vector rank 16 / BM25 rank 10 (not in the fused 10) to vector 1, BM25 3, reranker 1st. No `candidates_k: 20` needed, so R23's distractor problem (Q18, Q36) does not come back.
- **Q5 fixed by OCR-tolerant matching.** The model's quote "…delayed beyond sixty (60) calendar days…" was dropped in every run since R21 because chunk p3-c0 reads "beyon ixty". Accepted now (coverage ≈ 0.98, "60" in both, no guard words), citing the chunk's own text on page 3.
- **The new levels are narrow.** Across the run there were 3 loose matches: `ocr` (Q5), `gapped` (0021 p5-c1) and `spaces` (0020 p10-t1); the last two were already accepted in R22–R24. One quote was still dropped (Q6, a quote with a hole); Q6 passed on its other citation.
- **All 10 unanswerable questions refused; no false refusals, no fallbacks.** 45 of 630 text chunks got a lead-in (avg 154 chars, max 482); stitching fired 108 times.

### What to look at
1. **Latency.** Generate time rose from 22.3 s (R24) to 24.2 s (R26), probably from the longer chunks with lead-ins. The rerun with identical code took 33.6 s, so most of that jump is machine load, not the change. Compare several runs before drawing conclusions about speed.
2. **Rank-1 misses, unchanged since R24:** Q18, Q20, Q22, Q36, Q48, Q57 have an expected page at rank 2. All pass.
3. **OCR-tolerant matching is validated on one real case.** An offline test on 6 other OCR-damaged passages (edge cuts found by `scripts/ocr_loss_check.py`) accepted clean quotes for 5. The 6th (0022 p27-c2) was wrongly rejected: a stray 5-character match earlier in the chunk stretched the passage past the length limit. Not fixed yet.
4. **Answers the eval can't grade.** Q40 adds "PHP 614,000 for the closure with severe pulmonary stenosis" (from the next table row) to the correct 498,000; earlier, Q36 read "shall not affect" as a denial ground. Answer-contains checks pass these; an LLM-as-judge check would catch them.
5. **10 rewrites, all on unanswerable questions,** where they can't help (same as R14).


---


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
