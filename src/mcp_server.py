"""MCP server: offers the PhilHealth assistant as tools to any MCP client (Claude Desktop,
Claude Code, the MCP Inspector).

Tools: search_policy (raw passages), ask_policy (full pipeline, verified citations),
verify_quote (the citation check on its own), lookup_circular (what is indexed).

Transport is stdio: the client starts this file as a subprocess and they exchange JSON-RPC
messages over stdin/stdout. stdout therefore carries protocol messages only; all logging goes
to stderr (src/log.py).

Run:      python -m src.mcp_server
Inspect:  npx @modelcontextprotocol/inspector .venv/bin/python -m src.mcp_server
"""
from mcp.server.mcpserver import MCPServer  # mcp 2.x name for FastMCP

from src.config import CONFIG
from src.log import get_logger, setup_logging
from src.nodes import verify_citation
from src.reranker import rerank
from src.retriever import add_neighbours, hybrid_search
from src.state_machine import app
from src.vector_store import get_vector_store, load_chunks

logger = get_logger(__name__)
mcp = MCPServer("philhealth-policy")


def find_chunks(query: str) -> list:
    """The app's retrieval: hybrid search, then (if enabled) the reranker keeps the best top_k,
    then a list split across two chunks is rejoined. Mirrors the retrieve and grade nodes."""
    cfg = CONFIG["retrieval"]
    if CONFIG["rerank"]["enabled"]:
        candidates = hybrid_search(query, cfg["fused_k"])
        docs = [d for d, _ in rerank(query, candidates, cfg["top_k"])]
    else:
        docs = hybrid_search(query, cfg["top_k"])
    return add_neighbours(docs) if cfg.get("neighbours", 0) else docs


@mcp.tool()
def search_policy(query: str) -> list[dict]:
    """Search PhilHealth circulars and advisories for passages relevant to a question.

    Returns up to 4 passages, best first, each with the circular's file name, the page
    number and the passage text. Quote from the text and cite the file and page.
    """
    logger.info("search_policy: %s", query)
    docs = find_chunks(query)
    return [{"source": d.metadata["source"], "page": d.metadata["page"], "text": d.page_content}
            for d in docs]


@mcp.tool()
def ask_policy(question: str) -> dict:
    """Answer a PhilHealth policy question with citations checked against the circulars.

    Runs the full pipeline (search, rerank, answer, citation check). Returns answer, found
    and citations (source, page, quote). Every quote has been verified to appear in the
    circular. Empty citations means the circulars do not support an answer: say so rather
    than answering from general knowledge. Slower than search_policy (it calls an LLM).
    """
    logger.info("ask_policy: %s", question)
    return app.invoke({"query": question})["answer"]


@mcp.tool()
def verify_quote(quote: str, source: str, page: int) -> dict:
    """Check that a quote really appears in a PhilHealth circular at the given page.

    Use it before citing a circular. Matching ignores case, spacing and punctuation.
    Returns supported (true/false) and, if supported, the citation with the source and
    page where the quote was found; that page can differ from the one given (the
    'page_matches' field says so). Cite the returned source and page; if the quote only
    matched despite scanning (OCR) errors, the returned quote is the circular's own text.
    """
    logger.info("verify_quote: %s p.%s", source, page)
    # neighbouring pages too: a chunk can carry a lead-in copied from the page before
    chunks = load_chunks({"$and": [{"source": source},
                                   {"page": {"$in": [page - 1, page, page + 1]}}]})
    citation = verify_citation(quote, chunks)
    return {"supported": citation is not None,
            "page_matches": citation is not None and citation["page"] == page,
            "citation": citation}


@mcp.tool()
def lookup_circular(name: str = "") -> list[dict]:
    """List the PhilHealth circulars that can be searched, with title, type, year and page count.

    Leave name empty to list them all, or give part of a file name or title
    (e.g. "PA2025-0002" or "premium") to look one up.
    """
    circulars = {}
    for m in get_vector_store().get(include=["metadatas"])["metadatas"]:
        c = circulars.setdefault(m["source"],
                                 {"source": m["source"],
                                  "title": m.get("title", ""),
                                  "type": m.get("circular_type", ""),
                                  "year": m.get("circular_year", ""),
                                  "pages": set(),
                                  "scanned_pages": set()})
        c["pages"].add(m["page"])
        if m.get("ocr"):
            c["scanned_pages"].add(m["page"])

    needle = name.lower()
    return [{**c, "pages": len(c["pages"]), "scanned_pages": len(c["scanned_pages"])}
            for src, c in sorted(circulars.items())
            if needle in src.lower() or needle in c["title"].lower()]


if __name__ == "__main__":
    setup_logging(level="WARNING")   # stderr only; LOG_LEVEL=INFO shows each search
    mcp.run()                        # stdio transport
