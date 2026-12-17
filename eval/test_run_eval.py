from src.state_machine import app as IP_AGENT
from src.config import PROJECT_ROOT, CONFIG
from src.reranker import get_reranker
from pathlib import Path
from datetime import datetime

import json, os, time, pytest
import re
import statistics

from src.log import get_logger

logger = get_logger(__name__)

# One dict per question, filled by test_golden_data and summarised by eval_summary()
# at the end of the session.
RESULTS = []


@pytest.fixture(scope="session", autouse=True)
def warm_up_reranker():
    """Load the reranker once before any test, so Q0's grade time isn't inflated by model loading."""
    if CONFIG.get("rerank", {}).get("enabled"):
        get_reranker().predict([("warm", "up")])   # dummy pair: also pays the first-predict setup cost

# golden test data path
test_data_path = PROJECT_ROOT / "eval" / "golden_set_v2.jsonl"     # 63 questions, 6 documents
#test_data_path = PROJECT_ROOT / "eval" / "golden_set.jsonl"       # v1: 23 questions, 2 documents
#test_data_path = PROJECT_ROOT / "eval" / "golden_set_pc2024_0013.jsonl"

# Curly quotes and dashes from the PDF → plain ASCII, so quotes match what the model writes.
_PUNCT = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})

def compact(text: str) -> str:
    """normalize() with all spaces removed. For quote checks: PDF text has breaks
    like "Pre mium" that the model may quote as "Premium"."""
    return normalize(text).replace(" ", "")

def contains(phrase: str, text: str) -> bool:
    """Normalised substring match that won't match a number inside a bigger number."""
    p, t = normalize(phrase), normalize(text)
    return re.search(rf"(?<!\d){re.escape(p)}(?!\d)", t) is not None

def normalize(text: str) -> str:
    """Lowercase and strip formatting so equivalent answers compare equal.

    "₱100,000.00", "P100,000", "PHP 100,000" -> "100000"
    "5.0%" -> "5%"
    """
    text = text.lower().translate(_PUNCT)
    text = text.replace("₱", "")
    text = re.sub(r"\b(?:php|p)\s?(?=\d)", "", text)   # currency prefix before a number
    text = re.sub(r"(?<=\d),(?=\d)", "", text)         # thousands separators: 100,000 -> 100000
    text = re.sub(r"(\d)\.0+\b", r"\1", text)          # trailing zeros: 500.00 -> 500, 5.0 -> 5
    text = re.sub(r"\s+", " ", text).strip()           # collapse spaces/newlines
    return text


def load_jsonl():
    data = []
    with open(test_data_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip(): # skip empty or whitespace only
                continue
            data.append(json.loads(line))
    return data


GOLDEN = load_jsonl()


def allowed_locations(test_query) -> set[tuple[str, int]]:
    """Every (source, page) that counts as a correct place for the answer: the expected
    source and pages, plus any alt_expected entries (other documents that also answer it).
    With several documents, a page number alone is ambiguous: page 5 exists in all of them."""
    locs = {(test_query.get("expected_source"), p) for p in test_query["expected_pages"]}
    for alt in test_query.get("alt_expected", []):
        locs |= {(alt["source"], p) for p in alt["pages"]}
    return locs


def first_expected_rank(chunks, allowed):
    """Rank (1-based) of the first retrieved chunk on an allowed (source, page), or None.
    Page-level relevance, as in the R11/R12 analyses."""
    for rank, d in enumerate(chunks, start=1):
        if (d.metadata["source"], d.metadata["page"]) in allowed:
            return rank
    return None


@pytest.fixture(scope="session", autouse=True)
def eval_summary(run_info):
    """After all tests: print the run's metrics and save them, with one row per question,
    to eval/output/<YYYY-MM-DD>/summary_<HHMM>[_<eval run>].json (--eval-run, see conftest.py)."""
    yield                                            # all tests run here
    if not RESULTS:
        return

    ans = [r for r in RESULTS if r["answerable"]]
    una = [r for r in RESULTS if not r["answerable"]]
    ranks = [r["first_rank"] for r in ans]
    mean = lambda xs: float(statistics.mean(xs)) if xs else 0.0   # float: a mean of bools is an int
    totals = [r["total_s"] for r in RESULTS]

    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "golden_set": test_data_path.name,
        "questions": len(RESULTS),
        "passed": sum(r["passed"] for r in RESULTS),
        "failed": sum(not r["passed"] for r in RESULTS),
        "pass_rate": mean([r["passed"] for r in RESULTS]),
        "hit_at_k": mean([rk is not None for rk in ranks]),            # expected page in the final top k
        "rank1_rate": mean([rk == 1 for rk in ranks]),                 # expected page ranked 1st
        "mrr_at_k": mean([1 / rk if rk else 0 for rk in ranks]),
        "refusal_accuracy": mean([not r["found"] and r["n_citations"] == 0 for r in una]),
        "false_refusals": sum(not r["found"] for r in ans),            # answerable but found=False
        "answers_without_citation": sum(r["found"] and r["n_citations"] == 0 for r in ans),
        "rewrites": sum(r["retries"] > 0 for r in RESULTS),
        "fallbacks": sum("fallback" in r["timings"] for r in RESULTS),
        "avg_total_s": mean(totals),
        "median_total_s": statistics.median(totals),
        "max_total_s": max(totals),
        "avg_generate_s": mean([r["timings"].get("generate", 0) for r in RESULTS]),
        "avg_retrieve_s": mean([r["timings"].get("retrieve", 0) for r in RESULTS]),
        "failed_questions": [f"Q{r['id']}" for r in RESULTS if not r["passed"]],
        "settings": {
            "provider": CONFIG["provider"],
            "retrieval_mode": CONFIG["retrieval"]["mode"],
            "top_k": CONFIG["retrieval"]["top_k"],
            "candidates_k": CONFIG["retrieval"]["candidates_k"],
            "rerank": CONFIG["rerank"]["enabled"],
            "chunk": f'{CONFIG["ingest"]["chunk_size"]}/{CONFIG["ingest"]["chunk_overlap"]}',
            "max_retries": CONFIG["graph"]["max_retries"],
        },
    }

    k = CONFIG["retrieval"]["top_k"]
    print("\n================ EVAL SUMMARY ================")
    for key, v in summary.items():
        label = key.replace("_at_k", f"@{k}")
        if isinstance(v, float):
            print(f"{label:<26} {v:.3f}")
        else:
            print(f"{label:<26} {v}")

    # eval/output/<YYYY-MM-DD>/summary_<HHMM>[_<eval run>].json, one folder per day
    run_name = run_info["eval_run"]
    now = datetime.now()
    day_dir = PROJECT_ROOT / "eval" / "output" / now.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    out = day_dir / f"summary_{now:%H%M}{'_' + run_name if run_name else ''}.json"
    out.write_text(json.dumps({"summary": summary, "rows": RESULTS}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"saved {out.relative_to(PROJECT_ROOT)}")



@pytest.mark.parametrize(
        "test_query",
        GOLDEN
)


def test_golden_data(test_query, run_info):

    #print(test_query)

    #start_time = time.perf_counter()
    # config labels the run for LangSmith (ignored unless LANGSMITH_TRACING=true); it doesn't
    # change the answer. --eval-run and --tags come from the command line (conftest.py).
    qs_obj = IP_AGENT.invoke(
        {"query": test_query["q"]},
        config={"run_name": "eval",
                "tags": ["eval", *run_info["tags"]],
                "metadata": {"eval_run": run_info["eval_run"],
                             "provider": CONFIG["provider"],
                             "golden_set": test_data_path.name,
                             "question": test_query["q"],
                             "answerable": test_query["answerable"]}})
    #end_time = time.perf_counter()
    
    logger.info("%s", qs_obj)          # starts with "{'query':", which format_eval_log.py looks for
    logger.info("===============================")

    # get the answer field (Answer obj) from QueryState structure
    answer_obj = qs_obj['answer']
    chunks = qs_obj["chunks"]

    passed, error = False, ""
    try:
        check_answer(test_query, answer_obj)
        passed = True
    except AssertionError as e:
        error = (str(e).splitlines() or ["AssertionError"])[0]
        raise                                    # keep the normal pytest failure
    finally:
        # Recorded whether the question passed or failed, for eval_summary().
        RESULTS.append({
            "id": GOLDEN.index(test_query),
            "q": test_query["q"],
            "answerable": test_query["answerable"],
            "passed": passed,
            "error": error,
            "answer": answer_obj["answer"],
            "found": answer_obj["found"],
            "n_citations": len(answer_obj["citations"]),
            "cited": sorted({f'{c["source"]} p{c["page"]}' for c in answer_obj["citations"]}),
            "expected": sorted(f"{s} p{p}" for s, p in allowed_locations(test_query)),
            "chunks": [d.id for d in chunks],
            "first_rank": first_expected_rank(chunks, allowed_locations(test_query)),
            "retries": qs_obj.get("retries", 0),
            "rewritten_query": qs_obj.get("rewritten_query"),
            "timings": qs_obj["timings"],
            "total_s": sum(qs_obj["timings"].values()),
        })
        for node, secs in qs_obj['timings'].items():
            logger.info("%-10s %.3fs", node, secs)
        logger.info("%-10s %.3fs", "total", sum(qs_obj["timings"].values()))


def check_answer(test_query, answer_obj):
    """The pass/fail rules for one golden question. Citations are checked as
    (source, page) pairs, so a right page number in the wrong document fails."""
    if test_query['answerable']:
        # check actual "answer" of llm from object
        is_contained = False
        if test_query['must_contain_any']:
            for p in test_query["must_contain_any"]:
                if contains(p, answer_obj['answer']):
                    is_contained = True
                    break
            

        answer_found = normalize(test_query['answer']) in normalize(answer_obj['answer'])    

        assert answer_found or is_contained

        # pass if at least one citation is on an allowed (source, page): the expected
        # document and pages, or an alt_expected document that also answers the question
        cited = {(c['source'], c['page']) for c in answer_obj['citations']}
        allowed = allowed_locations(test_query)
        assert cited & allowed, \
            f"cited {sorted(cited)}, expected any of {sorted(allowed)}"

        # check that answer found flag is True, this is set by the model.
        assert answer_obj['found']

        # grounding: every quote really exists in a retrieved chunk
        #chunk_texts = [compact(d.page_content) for d in chunks]
        #for c in answer_obj['citations']:
        #    assert any(compact(c["quote"]) in t for t in chunk_texts), f"invented quote: {c['quote']!r}"

    else:
        assert answer_obj['citations'] == []
        assert answer_obj['found'] == False
        # how to force llm to reply in specific manner when info is not answerable
