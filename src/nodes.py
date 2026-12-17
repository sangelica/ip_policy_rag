import difflib, itertools, re, time
from langsmith import traceable
from src.vector_store import get_vector_store
from src.schemas import QueryState, Answer, RewrittenQuery
from src.config import get_llm,CONFIG
from src.retriever import add_neighbours, hybrid_search, vector_search
from src.reranker import rerank
from src.log import get_logger

logger = get_logger(__name__)


def guard(state: QueryState) -> dict:
    start = time.perf_counter()
    # best practice, this should return elements that changed
    return {"retries": 0,
            "timings": {"guard": time.perf_counter() - start}} # no change yet, return query as is

def retrieve(state: QueryState) -> dict:
    start = time.perf_counter()
    cfg = CONFIG["retrieval"]

    if state["retries"] > 0:
        query = state['rewritten_query']
    else:
        query =  state['query']

    logger.debug("QUERY %s", query)

    if cfg.get("mode") == "hybrid":
        if CONFIG['rerank']['enabled']:
            ret_k = CONFIG["retrieval"]["fused_k"]
        else:
            ret_k = CONFIG["retrieval"]["top_k"]
        docs = hybrid_search(query, ret_k)
    else:
        docs = vector_search(query, CONFIG["retrieval"]["top_k"])

    # without the reranker these are the final chunks: stitch list continuations now
    if cfg.get("neighbours", 0) and not CONFIG['rerank']['enabled']:
        docs = add_neighbours(docs)

    return {"chunks": docs, "timings": {"retrieve": time.perf_counter() - start}}


def grade(state: QueryState) -> dict:
    start = time.perf_counter()

    if state["retries"] > 0:
        query = state['rewritten_query']
    else:
        query =  state['query']

    logger.debug("QUERY %s", query)

    # if reranker turned on, rerank top 'fused_k' elements
    if CONFIG["rerank"]["enabled"]:
        top_k_chunks = rerank(query, state["chunks"], CONFIG["retrieval"]["top_k"])

        for doc, score in top_k_chunks:                       # log while you calibrate
            logger.debug("RERANK %.4f %s", score, doc.id)

        chunks = [d for d, _ in top_k_chunks]
        if CONFIG["retrieval"].get("neighbours", 0):
            chunks = add_neighbours(chunks)     # after reranking: stitch list continuations

        return {"chunks": chunks,
                #"rerank_scores": [float(s) for _, s in top_k_chunks],
                "relevant": True,                       # keep True until rewrite exists
                "timings": {"grade": time.perf_counter() - start}}
    else:
        # just return true if no need for reranker
        return {"relevant": True, "timings": {"grade": time.perf_counter() - start}}  # stub

def rewrite_s(state: QueryState) -> dict:
    """
    node placeholder for potential rewrite after check
    """
    start = time.perf_counter()
    return {"timings": {"rewrite_s": time.perf_counter() - start}} # no change yet, return query as is


def strip_space(s):
    s = s.lower()
    s = re.sub(r"[‘’“”'\"□]", "", s)               # 1. remove quote marks and the □ checkbox
    s = re.sub(r"(?<=\d)o|o(?=\d)", "0", s)        # 2. OCR fix: letter o next to a digit -> 0 ("6o" -> "60")
    s = re.sub(r"[^\w\s%.]", " ", s)               # 3. other punctuation ; : ( ) [ ] , - -> space
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)      # 4. full stops -> space, but keep decimals like 5.0
    return re.sub(r"\s+", " ", s).strip()          # 5. collapse spaces


NUMBER = re.compile(r"\d+(?:\.\d+)?")
# A list label at the start of a quote, after strip_space: "2 ", "a 1 ", "a 2 3 ", "iv ".
LIST_MARKER = re.compile(r"^(?:(?:[a-z]|\d{1,2}|[ivx]{1,4}) ){1,3}(?=[a-z])")
# Words that must never fall in a skipped stretch: leaving them out can flip the meaning.
GUARD_WORDS = {"not", "no", "never", "except", "unless", "without", "nor", "only", "neither"}
MAX_GAPS = 2         # skipped stretches allowed in a gapped match
MAX_GAP_WORDS = 8    # longest skipped stretch, in words
MIN_PIECE_WORDS = 3  # each matched piece is at least this long (no stitching of single words)


def gapped_match(quote: str, text: str) -> bool:
    """True if every word of the quote appears in order in the text with at most MAX_GAPS
    short skipped stretches, none of them containing a GUARD_WORD. The quote may leave
    text out ("(banks, non-banks and LGUs)") but cannot add or change a word."""
    q, t = quote.split(), text.split()
    blocks = [b for b in difflib.SequenceMatcher(None, q, t, autojunk=False).get_matching_blocks() if b.size]
    if sum(b.size for b in blocks) != len(q) or any(b.size < MIN_PIECE_WORDS for b in blocks):
        return False
    gaps = [t[a.b + a.size:b.b] for a, b in itertools.pairwise(blocks)]
    return (all(a.a + a.size == b.a for a, b in itertools.pairwise(blocks))   # quote itself has no holes
            and len([g for g in gaps if g]) <= MAX_GAPS
            and all(len(g) <= MAX_GAP_WORDS and not GUARD_WORDS & set(g) for g in gaps))


def cited_page(quote: str, chunk) -> int:
    """The page to cite for a quote matched in this chunk. Normally the chunk's page; but if
    the quote lies entirely inside the lead-in copied in at ingest (metadata lead_in), the
    page that lead-in is printed on, which can be the page before. quote is strip_space()d."""
    lead = strip_space(chunk.metadata.get("lead_in", ""))
    if lead and (quote in lead or LIST_MARKER.sub("", quote) in lead):
        return chunk.metadata.get("lead_in_page") or chunk.metadata["page"]
    return chunk.metadata["page"]


def match_quote(quote: str, chunks) -> tuple:
    """-> (chunk, how) for the first chunk that supports the quote, else (None, None).
    quote is already strip_space()d. citations.match in config.yaml: "strict" = exact
    substring only (R21 and earlier); "loose" also tries, in order:
      marker  a leading list label removed ("2 standard risk..." vs "1 standard risk...")
      spaces  spaces ignored ("package rate" vs OCR'd "packagerate")
      gapped  short omissions (see gapped_match)
      ocr     OCR-damaged chunk text, if citations.ocr_tolerant is true (see ocr_tolerant_match)
    Loose matches must not add numbers: every number in the quote is in the chunk."""
    texts = [(c, strip_space(c.page_content)) for c in chunks]
    for c, text in texts:
        if quote in text:
            return c, "exact"
    if CONFIG.get("citations", {}).get("match", "strict") != "loose":
        return None, None

    body = LIST_MARKER.sub("", quote)
    if len(body) < 20:   # too little left to tell where it came from
        return None, None
    for c, text in texts:
        if not set(NUMBER.findall(body)) <= set(NUMBER.findall(text)):
            continue
        if body in text:
            return c, "marker"
        if body.replace(" ", "") in text.replace(" ", ""):
            return c, "spaces"
        if gapped_match(body, text):
            return c, "gapped"
    if CONFIG.get("citations", {}).get("ocr_tolerant", False):
        for c, text in texts:
            if ocr_tolerant_match(quote, text):
                return c, "ocr"
    return None, None


OCR_MIN_COVERAGE = 0.95   # share of the quote's characters found, in order, in the passage
OCR_MAX_LENGTH_DIFF = 0.10   # passage length within 10% of the quote's
OCR_MIN_CHARS = 40        # shorter quotes are too easy to near-match by chance
OCR_MIN_BLOCK = 4         # ignore stray 1-3 character matches when lining the quote up


def ocr_tolerant_match(quote: str, text: str) -> str | None:
    """The passage of text (both strip_space()d) that the quote is a slightly damaged copy
    of, else None. For chunks whose OCR lost or changed a few letters: R21-R25 Q5, quote
    "delayed beyond sixty (60) calendar days" vs chunk "delayed beyon ixty (60) calendar days".
    Accepted only if: the quote is at least OCR_MIN_CHARS long; the passage covers at
    least OCR_MIN_COVERAGE of it; the two lengths differ by at most OCR_MAX_LENGTH_DIFF;
    every number in the quote is in the passage; and both have the same GUARD_WORDS."""
    if len(quote) < OCR_MIN_CHARS:
        return None
    blocks = [b for b in difflib.SequenceMatcher(None, quote, text, autojunk=False).get_matching_blocks()
              if b.size >= OCR_MIN_BLOCK]
    if not blocks or sum(b.size for b in blocks) / len(quote) < OCR_MIN_COVERAGE:
        return None
    start, end = blocks[0].b, blocks[-1].b + blocks[-1].size
    while start < end and text[start] == " ":     # a match can begin or end on a space
        start += 1
    while end > start and text[end - 1] == " ":
        end -= 1
    # widen to whole words, so a passage never starts or ends inside a word
    while start > 0 and text[start - 1] != " ":
        start -= 1
    while end < len(text) and text[end] != " ":
        end += 1
    passage = text[start:end]
    if abs(len(passage) - len(quote)) > OCR_MAX_LENGTH_DIFF * len(quote):
        return None
    if not set(NUMBER.findall(quote)) <= set(NUMBER.findall(passage)):
        return None
    if GUARD_WORDS & set(quote.split()) != GUARD_WORDS & set(passage.split()):
        return None
    return passage


def original_span(passage: str, original: str) -> str:
    """The chunk's own text for a strip_space()d passage, so an OCR-tolerant citation quotes
    exactly what is in the index. Words are matched in order with any punctuation or
    spacing between them; falls back to the normalised passage if that fails."""
    words = [re.escape(w).replace("0", "[0o]") for w in passage.split()]
    m = re.search(r"[^\w%]+".join(words), original, re.IGNORECASE)
    return m.group(0) if m else passage


def drop_reason(quote: str, chunks) -> str:
    """Diagnostic only, for a quote that failed the exact match: the closest retrieved chunk,
    how much of the quote it covers, and a likely cause. Does not change what is accepted.

    coverage = share of the quote's characters found in order in the chunk (difflib).
    """
    best_id, best_cov, best_text = None, 0.0, ""
    for chunk in chunks:
        text = strip_space(chunk.page_content)
        m = difflib.SequenceMatcher(None, quote, text, autojunk=False)
        cov = sum(b.size for b in m.get_matching_blocks()) / len(quote)
        if cov > best_cov:
            best_id, best_cov, best_text = chunk.id, cov, text
    missing_numbers = sorted(set(re.findall(r"\d+(?:\.\d+)?", quote)) - set(re.findall(r"\d+(?:\.\d+)?", best_text)))
    if best_cov >= 0.999 and not missing_numbers:
        cause = "quote has holes: model left text out or changed a label"
    elif best_cov >= 0.9 and not missing_numbers:
        cause = "near match: chunk text likely damaged (OCR)"
    elif best_cov >= 0.9:
        cause = f"near match but numbers differ {missing_numbers}"
    elif best_cov >= 0.6:
        cause = "partial: model paraphrased, merged or filled in text"
    else:
        cause = "not in retrieved chunks"
    return f"best={best_id} coverage={best_cov:.3f} -> {cause}"


@traceable   # a LangSmith span when LANGSMITH_TRACING=true, else a no-op
def verify_citation(raw_quote: str, chunks) -> dict | None:
    """The verified citation for a quote, else None if no chunk supports it.

    The quote is normalised (strip_space) and matched against the chunks (match_quote).
    source and page come from the matched chunk, never from the caller. For an OCR-tolerant
    match the quote becomes the chunk's own text. Used by generate() and the MCP verify_quote tool.
    """
    quote = strip_space(raw_quote)
    if not quote:
        return None

    match, how = match_quote(quote, chunks)
    if not match:
        return None
    if how != "exact":
        logger.debug("LOOSE MATCH %s %s", how, match.id)

    cited_quote = raw_quote
    if how == "ocr":
        # cite the chunk's own text (OCR damage and all), not the model's cleaner copy
        cited_quote = original_span(ocr_tolerant_match(quote, strip_space(match.page_content)),
                                    match.page_content)
        quote = strip_space(cited_quote)
        logger.debug("OCR TOLERANT model: %r\n             chunk: %r", raw_quote, cited_quote)

    return {"source": match.metadata["source"],
            "page": cited_page(quote, match),
            "quote": cited_quote}


def generate(state: QueryState) -> dict:
    start = time.perf_counter()
    llm = get_llm().with_structured_output(Answer)

    context = "\n\n".join(
        f"[{doc.metadata['source']} p.{doc.metadata['page']}]\n{doc.page_content}"
        for doc in state["chunks"])

    prompt = f"""You answer questions using ONLY the excerpts below.

                Excerpts: {context}
                Question: {state['query']}

                Rules:
                1. If the excerpts contain the answer to the question, write the answer and add at least one citation
                which includes source and page exactly as in the excerpt label, and a quote copied word for word. The quote must include the sentence that states the answer; don't skip text in the middle of a quote.
                2. If the excerpts do not provide any answer to the question, say so in the answer, and return citations as an empty list.
                """

    #print(context)
    #print(prompt)

    ans = llm.invoke(prompt).model_dump()     # Answer object -> plain dict

    # make output dor citations deterministic
    retrieved = {(d.metadata["source"], d.metadata["page"]) for d in state["chunks"]}

    # compose the citations list
    citations_list = []

    logger.debug("RAW ANSWER %s", ans["answer"])
    logger.debug("RAW %s", ans["citations"])
    for citation in ans["citations"]:
        verified = verify_citation(citation["quote"], state["chunks"])
        if verified:
            citations_list.append(verified)
        elif strip_space(citation["quote"]):     # empty quotes are skipped silently
            logger.warning("dropped %s", citation)
            logger.warning("DROP REASON %s",
                           drop_reason(strip_space(citation["quote"]), state["chunks"]))

    ans["citations"] = citations_list

    return {"answer": ans, "timings": {"generate": time.perf_counter() - start}}

def rewrite(state: QueryState) -> dict:
    start = time.perf_counter()
    llm = get_llm().with_structured_output(RewrittenQuery)

    prompt = f"""You are a search query optimizer for a PhilHealth (Philippine Health Insurance Corporation) policy knowledge base.
                    Your job is to rewrite user questions so they match the direct, active-voice phrasing used in official PhilHealth circulars and GAMOT facility guidelines.

                    Rules:
                    1. Convert passive or noun-heavy phrasing into direct, active-voice questions (e.g., change "payments made to X" to "how X is paid").
                    2. Make the implicit institutional actor explicit (e.g., insert "PhilHealth" as the payer, regulator, or provider when omitted).
                    3. Keep all domain acronyms intact (e.g., GAMOT, PhilHealth, KonSuLtA).
                    4. Output ONLY the rewritten query, with no explanation.
                    5. Do not output the same sentence.

                    Examples:
                    User: How are payments to GAMOT facilities made?
                    Rewrite: How are GAMOT facilities paid by PhilHealth?

                    User: What is the process for accreditation renewal?
                    Rewrite: How does PhilHealth renew facility accreditation?

                    User: {state["query"]}
                    Rewrite:

                """

    ans = llm.invoke(prompt).model_dump()     # Answer object -> plain dict

    logger.info("REWRITE %s | key terms %s | retry %d", ans["rewritten_query"], ans["key_terms"],
                state["retries"] + 1)

    return {"rewritten_query" : ans["rewritten_query"],
            "key_terms": ans["key_terms"] ,
            "retries" : state["retries"] + 1,
            "timings": {"rewrite": time.perf_counter() - start}} # no change yet, return query as is

def check_grounded(state: QueryState) -> dict:
    start = time.perf_counter()
    isGrounded = False

    if state["answer"]["found"]:
        logger.debug("check says found")
    else:
        logger.debug("check says not found")

    # found flag and citations should be consistent
    # if found, there should be citations, otherwise found flag is false and citations empty
    isGrounded = bool((state["answer"]["found"] and len(state["answer"]["citations"])) or
                (not state["answer"]["found"] and not len(state["answer"]["citations"])))

    logger.debug("grounded %s", isGrounded)
    return {"grounded": isGrounded, "timings": {"check_grounded": time.perf_counter() - start}}  # stub

def fallback(state: QueryState) -> dict:
    start = time.perf_counter()

    # fallback answer when grounded flag is false, i.e., there's inconsistency with
    # answers from llm.

    logger.info("refusal reached!")

    # refusal = state["answer"] # TODO REMOVE
    # Comment code below to catch defects
    refusal = {
        "answer": "Not enough information in the provided documents to answer this question.",
        "citations": [],
        "found": False,
    }

    return {"answer": refusal, "timings": {"fallback": time.perf_counter() - start}}
