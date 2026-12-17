# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A local, citation-first RAG agent over PhilHealth circulars/advisories (PDFs in `data/raw/`, not committed). It must cite source/page/quote verified in code, and refuse (empty citations) when the excerpts don't support an answer. Runs fully on Ollama (`qwen2.5:7b`, `nomic-embed-text`); Bedrock is a planned config-only switch.

Development follows a **walking skeleton + upgrade loop** (docs/PHASE1_PLAN.md, docs/DECISIONS.md): every graph node is wired, some are still stubs, and pieces are upgraded one at a time with an eval run after each change. Results and lessons are recorded in `docs/LEARNING_LOG.md`, decisions as ADRs in `docs/DECISIONS.md`.

**README updates:** for significant commits (a node going from stub to real, a retrieval/ingest/eval change, a new eval run result, new documents ingested), propose the matching `README.md` edits (status line, "What's built so far", "Results so far" table, "What's next" checklist) and **apply them only after the user approves**. Don't edit the README for minor fixes, and don't commit README changes without approval.

## Commands

Run everything from the project root with modules (`python -m ...`), using the `.venv` (Python 3.12). Ollama must be running; Tesseract is needed for scanned PDFs.

```bash
python -m scripts.check_providers      # smoke test: LLM reply + embedding size (768)
python -m scripts.check_schemas        # smoke test: Pydantic schemas
python -m src.ingest                   # build the Chroma index from data/raw/*.pdf
python -m src.state_machine            # run one built-in sample question
streamlit run app.py                   # minimal UI

python -m pytest eval/test_run_eval.py -s       # full golden-set eval (~6–7 min, 22 questions)
python -m pytest eval/test_run_eval.py -s -x    # stop at first failure
python -m pytest eval/test_run_eval.py -s --eval-run R27 --tags hybrid,rerank   # label files + LangSmith traces
python -m pytest eval/test_run_eval.py -s -k "test_golden_data[test_query3]"   # single question (parametrize index)
```

There is no linter or build step configured.

## Architecture

LangGraph pipeline (`src/state_machine.py` compiles `app`):
`guard → retrieve → grade →(relevant)→ generate → check →(grounded)→ END`, with `grade →(not relevant)→ rewrite → retrieve` and `check →(unsupported)→ fallback → END`.

- **State** (`src/schemas.py`, `QueryState` TypedDict): nodes return only the keys they change. `timings` uses a `merge` reducer, so every node returns `{"timings": {"<node>": secs}}` and they accumulate.
- **Real vs stub nodes** (`src/nodes.py`): `retrieve` and `generate` are real; `grade` reranks with a cross-encoder only when `rerank.enabled` (otherwise always `relevant: True`); `guard`, `rewrite`, `check`, `fallback` are stubs. The `is_relevant` router hardcodes `retries >= 2` rather than reading `graph.max_retries`.
- **Retrieval** (`src/retriever.py`): `retrieval.mode: hybrid` runs vector + BM25 (each `candidates_k`) fused with RRF. It returns `top_k` chunks, or `fused_k` when the reranker is on (the reranker in `grade` then cuts to `top_k`). The BM25 index is built from all chunks in Chroma and `lru_cache`d per process; restart after re-ingesting.
- **Citation check** (in `generate`): the LLM's structured `Answer` (answer, citations, found) is untrusted. Each quote is normalised with `strip_space()` (case, quotes, punctuation, OCR `o`→`0`) and must be a substring of a retrieved chunk; `source`/`page` are taken from the matched chunk, not the LLM. Unmatched citations are dropped. Pydantic `Field` descriptions are sent to the LLM as part of the schema, so they are written as instructions to the model.
- **Provider abstraction** (`src/config.py`): `get_llm()` / `get_embeddings()` are the only code that knows the provider. Don't import provider SDKs elsewhere. `CONFIG` is loaded once at import; changes to `config.yaml` need a process restart.
- **Vector store** (`src/vector_store.py`): single cached Chroma at `data/chroma/<provider>/` (one folder per provider, since embedding dimensions differ).
- **Ingest** (`src/ingest.py`): PyMuPDF text, Tesseract OCR fallback when a page has < 50 chars (cached at `data/ocr/<file>/`), whitespace clean-up, abbreviation expansion from `config.yaml`, list-aware recursive splitting, metadata `source/page/chunk/ocr/doc_part`. Chunk IDs are deterministic (`<stem>-p<page>-c<i>`). The `__main__` block currently skips `PC2024-0013.pdf` (OCR doc not yet indexed).

## Eval

`eval/test_run_eval.py` is parametrized over `eval/golden_set.jsonl` (switch `test_data_path` to use `golden_set_pc2024_0013.jsonl`). Each line: `q`, `answerable`, `answer`, `must_contain_any`, `expected_pages`. Answerable questions pass if the normalised answer (currency, thousands separators, trailing zeros) appears in the output **and** at least one cited page is in `expected_pages`; unanswerable ones pass only if citations are empty. A correct answer can still fail on its citation.

## Gotchas

- After changing chunk settings or ingest logic, delete `data/chroma/ollama/` before re-ingesting. A stale index silently changes eval results (see run R5 in README).
- When comparing settings, change one thing per eval run and use the config switches (`retrieval.mode`, `rerank.enabled`, `ingest.list_aware_split`) to keep old behaviour available.
- Generated/local files are git-ignored: `data/chroma/`, `data/ocr/`, `data/raw/*.pdf`, eval output `*.xlsx` and `2025_*.txt` run logs at the root, `Claude outputs/`, `docs/PHASE2_PLAN.md`, `*.backup.md`.
