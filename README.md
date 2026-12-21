# PhilHealth Policy & Benefits RAG Agent

A local, citation-first assistant that answers questions about PhilHealth (Philippine Health Insurance Corporation) circulars and advisories with page-level citations, verifies every quote against the source text in code, and refuses when the documents don't support an answer.

| | |
|---|---|
| **Result (R26)** | 68/68 golden questions pass · hit@4 1.00 · MRR 0.948 · 10/10 unanswerable questions refused |
| **Corpus** | 6 PhilHealth circulars, 218 pages, mostly scanned with flawed OCR |
| **How** | LangGraph state machine · vector + BM25 with RRF retrieval · bge cross-encoder reranker · docling + Vision OCR ingestion · structured output with code-checked citations |
| **Also** | MCP server exposing the retriever · pytest eval harness · per-node timings |
| **Stack** | Python, LangGraph, Chroma, Ollama (qwen2.5:7b), Streamlit |


---

## Background

Insurance policy documents are long, dense and full of exact numbers: rates, floors and ceilings, day limits, deadlines. A wrong figure in an answer is worse than no answer. PhilHealth publishes these rules as PDF circulars and advisories. Most are scanned images with an OCR text layer added by the publisher, and that layer has errors: glued words ("ofthree"), misread digits ("sixty (6o)") and tables flattened into a stream of words.

This project is a Retrieval-Augmented Generation (RAG) agent built around three requirements that matter in insurance:

- **Verified citations.** Every answer must point to a source document, a page and a quote, and the quote is checked against the retrieved text in code. The model's word isn't taken for it.
- **Compliance-minded refusals.** If the excerpts don't contain the answer, the agent says so and returns no citations, rather than guessing.
- **Measured quality.** Every change is evaluated against a golden set of questions with known answers and pages, so improvements (and regressions) are visible.

It's built **skeleton first**: a thin end-to-end pipeline came first, then pieces were upgraded one at a time, with an eval run after each change. All model access goes through one config file, so the same code can later run on AWS Bedrock.

**Documents** (public PhilHealth issuances):

| File | What it is | Pages | Text |
|---|---|---|---|
| PA2025-0002.pdf | Advisory: premium contribution for direct contributors, CY 2025 | 1 | Digital text |
| PC2026-0002.pdf | Circular: PhilHealth GAMOT supplemental guidelines (temporary deactivation) | 28 | Scanned, publisher OCR layer |
| PC2026-0019.pdf | Circular: Z Benefits Package for Kidney Transplantation (Revision 1) | 42 | Scanned, publisher OCR layer |
| PC2026-0020.pdf | Circular: Z Benefits Package for Open Heart Surgeries (Revision 1) | 71 | Scanned, publisher OCR layer |
| PC2026-0021.pdf | Circular: payment validation of premiums by Accredited Collecting Agents (Revision 1) | 5 | Scanned, publisher OCR layer |
| PC2026-0022.pdf | Circular: PhilHealth GAMOT nationwide implementation (Revision 1), incl. the fixed fee schedule | 71 | Scanned, publisher OCR layer |
| PC2024-0013.pdf | Circular: PhilHealth Konsulta benefit package | 32 | Scanned; golden set written, not yet in the index |

---

## Latest results

<table>
  <tr>
    <td width="50%"><img src="docs/demo-answer.gif" alt="Asked for the 2025 premium rate for direct contributors, the assistant shows its search and writing steps, then answers 5.0% in a green box and opens the cited quote from PA 2025-0002 page 1"></td>
    <td width="50%"><img src="docs/demo-refusal.gif" alt="Asked for the Z Benefits package rate for a liver transplant, the assistant searches, rewords the question and searches again, then shows 'Not found in the indexed circulars' in a gold box"></td>
  </tr>
  <tr>
    <td><b>Cited answer.</b> The quote is checked against the retrieved text before it is shown.</td>
    <td><b>Refusal.</b> No circular sets a Z Benefits rate for a liver transplant, so after a second search the assistant says so instead of guessing.</td>
  </tr>
</table>

Waits are shortened in these recordings; a real answer takes 12–35 s on a laptop.

**Full golden set** (68 questions, 6 documents, 218 pages):

| Run | Main change | Passed | hit@4 | Rank 1 | MRR | Refusals | Avg time |
|---|---|---|---|---|---|---|---|
| R26 | List lead-ins copied into mid-list chunks; OCR-tolerant quote matching | **68 / 68 (100%)** | 1.000 | 0.897 | 0.948 | 1.0 | 26.7 s |

**Latest run (R26), in detail:**

| Measure | Value |
|---|---|
| Pass rate | 100% (68 / 68) |
| Expected page in the 4 chunks the LLM saw, hit@4 | 100% (58 / 58) |
| Expected page ranked 1st | 90% (52 / 58) |
| MRR@4 | 0.948 |
| Unanswerable questions refused (`found: False`, no citations) | 100% (10 / 10) |
| False refusals / fallbacks | 0 / 0 |
| Rewrites | 10, all on unanswerable questions |
| Average time per question | 26.7 s, almost all generation (a rerun under heavier machine load averaged 36.9 s) |

The full run history, known limits and lessons are in [Results history](#results-history).

---

## What's built so far

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__("question")
	guard("guard<br/>stub")
	retrieve("retrieve<br/>vector + BM25, RRF fusion")
	grade("grade<br/>cross-encoder rerank to top 4,<br/>rejoin lists split across two chunks")
	generate("generate<br/>structured Answer, quote check")
	rewrite("rewrite<br/>LLM rewords the question, max 1")
	check_grounded("check_grounded<br/>found vs citations")
	fallback("fallback<br/>standard refusal")
	__end__("answer + verified citations")
	__start__ --> guard;
	guard --> retrieve;
	retrieve -->|"fused top 10"| grade;
	grade -.->|"relevant"| generate;
	grade -.->|"not relevant, gate not enabled yet"| rewrite;
	generate -.->|"found = False, retry left"| rewrite;
	generate -.->|"found, or retry used"| check_grounded;
	rewrite --> retrieve;
	check_grounded -.->|"grounded"| __end__;
	check_grounded -.->|"inconsistent"| fallback;
	fallback --> __end__;
	classDef default fill:#e8e4ff,stroke:#534AB7,stroke-width:1.5px,color:#1e1a3d,line-height:1.2
	classDef first fill:#ffffff,stroke:#534AB7,stroke-width:1.5px,color:#1e1a3d
	classDef last fill:#bfb6fc,stroke:#534AB7,stroke-width:1.5px,color:#1e1a3d
	class __start__ first
	class __end__ last
```

Solid arrows always run; dotted arrows are conditional routes. Every node adds its run time to the state, so each answer comes with per-node timings.

| Area | What it does now |
|---|---|
| **Pipeline** | The agent is a LangGraph state machine. Retrieve, Grade, Generate, Rewrite, Check and Fallback do real work, while Guard is still a stub. When Generate reports that the answer wasn't found, Rewrite rewords the question once and retrieval runs again. |
| **Ingest: parsing** | Digital PDFs are read with PyMuPDF. Scanned PDFs, detected from their OCR text layer, go through [docling](https://github.com/docling-project/docling) twice. The prose comes from a fresh macOS Vision OCR of the page images, which has far fewer glued and misread words than the publisher's layer. The tables come from docling's table model reading the PDF's own text layer, because a fresh OCR leaves many table cells empty. Misread peso amounts are repaired, for example "P4-75" becomes "P4.75". |
| **Ingest: tables** | Each table row is written as one line with its column labels, for example "Package Code: Z030A; Services: CABG Surgery - Standard Risk; Package Rate (PHP): 660,000". Whole rows are packed into their own chunks, and each chunk starts with the table's section heading and caption. |
| **Ingest: chunking** | Text is split at paragraphs first, then at numbered items, lettered items and sentences, into chunks of up to 700 characters with a 100-character overlap. When a chunk starts in the middle of a list, the sentence that introduces the list (such as "…shall be composed of the following:") is copied into it, so the chunk still says what the list is about. |
| **Ingest: context** | A hand-written registry (`data/registry.yaml`) adds a header to every chunk, such as "PC 2026-0019 · Z Benefits Package for Kidney Transplantation (Revision 1) › Annex C". The same registry fills the chunk metadata: circular type, year, number, title, annex, main body or annex, text or table, and which parser was used. |
| | Abbreviations listed in the config (PRO, ACPS, ACA, VSD, CABG and others) are expanded, so a search finds both the short and the long form. Chunk IDs are built from the file, page and position (`<file>-p<page>-c<i>` for text, `-t<j>` for tables), so re-ingesting overwrites chunks instead of duplicating them. |
| **Retrieval** | Retrieval combines vector search and keyword search (BM25). Each returns its top 10 chunks, and the two lists are merged with Reciprocal Rank Fusion (RRF, k=60). |
| **Reranker (Grade)** | A cross-encoder model (`BAAI/bge-reranker-base`) re-scores the 10 merged chunks against the question and keeps the best 4. If a kept chunk ends partway through a list and the next chunk on the same page continues it, the two chunks are joined, so the model sees the whole list. |
| **Generation** | The LLM answers in one call with a fixed structure: the answer, a `found` flag, and citations made of source, page and quote. The `found` flag comes before the citations, so the model decides whether the answer is in the excerpts before it starts citing. |
| **Citation check** | Every quote must appear in one of the retrieved chunks, and the source and page are taken from that chunk rather than from the LLM. The match ignores differences in spacing, quote marks, punctuation and case. In `loose` mode it also tolerates list markers, small omissions and OCR damage in the chunk, as long as at least 95% matches and the numbers agree. Quotes that fail are dropped, and the reason is logged. |
| **Grounding check + fallback** | The check passes only when the `found` flag and the citations agree. Otherwise the user gets the standard refusal message instead of the model's answer. |
| **Telemetry** | Every node records how long it took, and the timings are collected in the graph state. |
| **Eval** | A pytest harness runs the 68-question golden set. For each question it checks the answer, the cited source and page, and the `found` flag; for unanswerable questions it checks that no citations were returned. Each run writes a summary (pass rate, hit@4, rank-1 rate, MRR, refusal accuracy, false refusals, rewrites, fallbacks and timings) and a readable report per question. |
| **UI** | The Streamlit page is protected by a password, which is stored in the git-ignored file `.streamlit/secrets.toml`. The agent only runs once a question has been entered. |

---

## Important files

| File | Description |
|---|---|
| `config.yaml` | This file holds all the settings: the model provider (Ollama or Bedrock), the models, the parser, chunking, lead-ins, abbreviations, citation matching, retrieval, the reranker and the graph. Each upgrade has its own switch, so earlier runs can be reproduced. |
| `src/config.py` | This module loads the config. Its `get_llm()` and `get_embeddings()` functions are the only code that knows which provider is in use. |
| `src/ingest.py` | This module builds the index. It reads each PDF's text and tables, cleans them up, expands abbreviations, splits them into chunks with headers and metadata, and stores the chunks in Chroma. |
| `src/docling_parser.py` | This module parses scanned PDFs with docling. It takes the prose from a Vision OCR run and the tables from the PDF's text layer, writes each table row as a sentence, and repairs misread prices. |
| `data/registry.yaml` | This file has one entry per PDF, giving the circular type, number and title that go into the chunk headers. |
| `src/vector_store.py` | This module creates one shared Chroma instance, stored under `data/chroma/<provider>/`. |
| `src/retriever.py` | This module runs vector, BM25 and hybrid (RRF) search, and rejoins lists that were split across two chunks. |
| `src/reranker.py` | This module holds the cross-encoder reranker, which is loaded once and then reused. |
| `src/schemas.py` | This module defines the Pydantic `Citation` and `Answer` models and the LangGraph `QueryState`. |
| `src/nodes.py` | This module contains the graph nodes, including the citation matching (`match_quote` and `ocr_tolerant_match`). |
| `src/state_machine.py` | This module connects the nodes and edges and compiles the graph as `app`. |
| `app.py` | This is the Streamlit UI, which opens with a password screen. |
| `eval/test_run_eval.py` | This pytest file runs the eval over the golden set. It normalises answers before comparing them and writes the run summary. |
| `eval/golden_set_v2.jsonl` | This golden set has 68 questions over the 6 indexed documents: 58 answerable and 10 unanswerable. |
| `eval/golden_set.jsonl`, `eval/golden_set_pc2024_0013.jsonl` | The first file is the original 23-question set used in R1–R14. The second has 30 questions on PC2024-0013, which will be used once that document is ingested. |
| `eval/RESULTS_ANALYSIS.md` | This file analyses individual eval runs: their metrics, what went well and what to look at next. |
| `scripts/ocr_quality.py`, `scripts/ocr_loss_check.py` | The first script scores the OCR text layer of every page. The second finds text that was lost at the edges of scanned pages. |
| `scripts/compare_parsers.py`, `scripts/compare_tables.py` | These scripts compare parsers (PyMuPDF, docling, Vision and Tesseract) on the pages behind failing questions, for prose and for tables. |
| `scripts/format_eval_log.py` | This script turns an eval log into a readable report, one section per question. |
| `scripts/check_providers.py`, `scripts/check_schemas.py` | These smoke tests check the connection to the models and the Pydantic schemas. |
| `docs/PHASE1_PLAN.md` | This is the build plan, listing the stages and upgrades and how each one is measured. |
| `docs/LEARNING_LOG.md` | This is a dated journal of what was built, what was surprising and what was learned. |
| `docs/DECISIONS.md` | This file records the architecture decisions and the reasons for them. |
| `CLAUDE.md` | This file gives Claude Code the project's commands, architecture and known pitfalls. |

---

## Results history

Runs are listed newest first.

### Full golden set (68 questions, 6 documents, 218 pages)

Adding four long scanned circulars with rate tables and fee schedules made the problem much harder, so these runs are kept separate from the original set below.

| Run | Main change | Passed | hit@4 | Rank 1 | MRR | Refusals | Avg time |
|---|---|---|---|---|---|---|---|
| R26 | List lead-ins copied into mid-list chunks; OCR-tolerant quote matching | **68 / 68 (100%)** | 1.000 | 0.897 | 0.948 | 1.0 | 26.7 s |
| R24 | Rejoin lists split across two chunks; `candidates_k` back to 10 | 66 / 68 (97%) | 1.000 | 0.897 | 0.945 | 1.0 | 25.0 s |
| R23 | Golden set v2.1; `candidates_k` 20 (later reverted) | 65 / 68 (96%) | 1.000 | 0.897 | 0.943 | 1.0 | 25.5 s |
| R22 | Loose quote matching (list markers, spaces, short omissions) | 63 / 68 (93%) | 1.000 | 0.897 | 0.941 | 0.9 | 23.3 s |
| R21 | Reranker on; more abbreviations (ACA, VSD, CABG, …) | 60 / 68 (88%) | 1.000 | 0.897 | 0.941 | 0.9 | 25.7 s |
| R20 | TODO: what changed from R19 | 60 / 68 (88%) | 0.966 | 0.741 | 0.826 | 0.9 | 20.4 s |
| R19 | Hybrid parser: docling + Vision OCR for prose, text layer for tables | 56 / 68 (82%) | 0.966 | 0.759 | 0.832 | 0.9 | 31.0 s |
| R17 | Context header (circular number and title) on every chunk | 56 / 68 (82%) | 0.983 | 0.724 | 0.836 | 0.8 | 25.2 s |
| R16 | 6 documents, new 68-question golden set | 49 / 68 (72%) | 0.845 | 0.655 | 0.731 | 0.7 | 23.6 s |

hit@4, Rank 1 and MRR are over the 58 answerable questions; Refusals is the share of the 10 unanswerable questions refused correctly.

### Original golden set (23 questions, 3 documents)

| Run | Settings | Main change | Passed | Avg time / question |
|---|---|---|---|---|
| R14 | 700 / 100, hybrid | Rewrite loop when `found` is False | 23 / 23 (100%) | 19.9 s |
| R12 | 700 / 100, hybrid + reranker | Cross-encoder reranker on | 21 / 23 (91%) | ~21 s |
| R11 | 700 / 100, hybrid | Q22 added; `found` flag, moved before `citations` | 22 / 23 (96%) | 17.3 s |
| R8 | 700 / 100, hybrid | Quote-based citation check with `strip_space()` normalisation | 21 / 22 (95%) | 17.4 s |
| R6 | 700 / 100, hybrid | BM25 + RRF, clean re-ingest | 20 / 22 (91%) | 17.7 s |
| R4 | 700 / 100, vector | List-aware split, abbreviations, `doc_part`, citation prompt and filter | 18 / 22 (82%) | 14.9 s |
| R2 | 600 / 100, vector | Bigger chunks, whitespace clean-up, lists of valid pages in the golden set | 16 / 22 (73%) | 22.4 s |
| R1 | 200 / 50, vector | Baseline, one expected page per question | 11 / 22 (50%) | 13.3 s |

R3, R5, R7, R9, R10 and R13 are in [docs/LEARNING_LOG.md](docs/LEARNING_LOG.md).

### Known limits
- The eval checks that the answer *contains* the expected value, so it can't catch extra wrong details (e.g. a second table row added to a correct rate). An LLM-as-judge check would.
- Six questions have their expected page ranked 2nd rather than 1st. They pass, but have less margin.
- Rewrites only fire on unanswerable questions, where they can't help.
- Answers take 25–35 s on a laptop GPU with a 7B model.

### Main lessons
- **Chunk boundaries decide whether a fact can be found.** If the subject and the number land in different chunks, neither matches the question. Copying a list's lead-in into mid-list chunks fixed the last retrieval miss (R26).
- **Vector and keyword search fail on different questions.** Combining them with RRF fixed questions either missed alone.
- **With many similar documents, chunks need to say where they come from.** A header with the circular number and title on every chunk raised hit@4 from 0.85 to 0.98 (R17).
- **A publisher's OCR layer is not ground truth.** Glued words and flattened tables broke search and quotes. Fresh OCR is better for prose but worse for tables, so the parser uses each where it's strongest, and tables become one labelled row per line.
- **A component can be wrong for one dataset and right for another.** The reranker hurt on 23 questions (R12) but lifted rank-1 from 0.74 to 0.90 on the larger corpus (R21).
- **Never trust LLM-written filenames or quotes as-is, but don't demand perfection either.** Exact matching rejected real quotes over spacing, list markers and OCR damage. Tolerant matching with guards (numbers must agree) recovered them without accepting invented quotes.
- **Structured output is filled in field order.** With `found` before `citations`, the model decides whether the answer is there before it cites.
- **A stale index silently changes results.** Always rebuild from empty after ingest changes.
- **Latency is almost all generation, and it varies with machine load.** Compare several runs before concluding anything about speed.

More detail is in [eval/RESULTS_ANALYSIS.md](eval/RESULTS_ANALYSIS.md) and [docs/LEARNING_LOG.md](docs/LEARNING_LOG.md).

---

## How to run

**Requirements:** macOS (the scanned-PDF parser uses macOS Vision OCR; on Linux, docling falls back to Tesseract, untested), Python 3.12, [Ollama](https://ollama.com) and [Tesseract](https://github.com/tesseract-ocr/tesseract). Tested on an M1 with 16 GB RAM.

1. **Install Ollama, the models and Tesseract**
   ```bash
   brew install ollama tesseract
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
   ```
   Keep Ollama running (the Ollama app, or `ollama serve`).

2. **Create the environment** (includes docling and its models, so the first install is large)
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Check the setup**
   ```bash
   python -m scripts.check_providers   # a model reply, then 768 (embedding size)
   python -m scripts.check_schemas
   ```

4. **Add the documents.** Download the PDFs listed above from the PhilHealth website into `data/raw/`. PDFs aren't committed to the repo.

5. **Build the index.** Run every command from the project root. With `parser: hybrid`, a full ingest takes about 10 minutes (docling on 217 scanned pages).
   ```bash
   python -m src.ingest
   ```
   After changing parsing or chunk settings, delete `data/chroma/ollama/` first so old chunks don't linger.

6. **Ask a question**
   ```bash
   python -m src.state_machine        # runs a built-in sample question
   streamlit run app.py --server.address localhost   # browser UI
   ```
   The UI asks for a password: create `.streamlit/secrets.toml` with `APP_PASSWORD = "<your password>"`.

7. **Run the eval**
   ```bash
   python -m pytest eval/test_run_eval.py -s                  # full golden set
   python -m pytest eval/test_run_eval.py -s -x               # stop at the first failure
   python -m pytest eval/test_run_eval.py -s --eval-run R27 --tags hybrid,rerank   # name the run
   python -m pytest eval/test_run_eval.py -s -k "test_golden_data[test_query3]"   # one question
   ```
   A full run of 68 questions takes about 30 minutes locally. Each run writes two files to `eval/output/<date>/`: a log (`run_<time>[_<run>].log`) and a summary (`summary_<time>[_<run>].json`). `--eval-run` adds the run name to both file names, and `--tags` labels the LangSmith traces. Tracing is optional: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`.

   To turn a run into a readable report, one section per question:
   ```bash
   python -m scripts.format_eval_log eval/output/<date>/run_<time>_R27.log eval/output/<date>/summary_<time>_R27.json
   ```
   This writes `<log name>_readable.md` next to the summary.

8. **Lint**
   ```bash
   ruff check .
   ruff format --check .
   ```

---

## What's next
> Status: **Phase 1, Stage 2 (upgrade loop) complete; Stage 3 (packaging) next.** Runs fully locally on Ollama. Latest eval (R26): **68 / 68 golden questions pass** across 6 documents (218 pages), with every expected page retrieved and all 10 unanswerable questions refused.


**Finish Phase 1 (local)**
- [x] Hybrid retrieval, reranker, rewrite loop, grounding check with fallback refusal
- [x] Eval summary report: hit@k, rank-1, MRR, refusal accuracy
- [x] Scanned-PDF parsing with docling (prose and tables)
- [ ] **Stage 3, packaging:** architecture diagram, demo GIF (one cited answer, one refusal)
- [ ] Ingest PC2024-0013 (Konsulta) and run its 30-question golden set
- [ ] **Guard**: mask PhilHealth ID numbers, refuse off-topic questions
- [ ] Deterministic **premium calculator**: rate × salary, clamped to the floor and ceiling from the circular
- [ ] LLM-as-judge check for answers the contains-check can't grade
- [ ] Cache docling output, so re-ingesting doesn't re-run OCR
- [ ] Unit tests for the parser, chunking and quote matching
- [ ] Reduce latency; show citations and timings in the Streamlit page

**Phase 2 (cloud)**
- An MCP server exposing the retriever and calculator as tools
- Tracing and cost per request
- Move the LLM and embeddings to AWS Bedrock, then compare quality, latency and cost with the local setup
- Serverless deployment (Lambda behind an IAM-secured API) with CI running an eval subset on every push

---

## Copyright

© 2026 the repository owner. **All rights reserved.**

This repository is public for viewing as a portfolio project only. No licence is granted: the code, documentation and evaluation data may not be copied, modified, distributed or used without prior written permission.

The PhilHealth circulars and advisories referred to here are public documents owned by the Philippine Health Insurance Corporation. They are not included in this repository. This project is independent and not affiliated with or endorsed by PhilHealth.
