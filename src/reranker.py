from functools import lru_cache
from langsmith import traceable
from sentence_transformers import CrossEncoder
from src.config import CONFIG
from src.log import get_logger

logger = get_logger(__name__)

@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load the model once; later calls reuse it."""
    return CrossEncoder(CONFIG["rerank"]["model"])

@traceable   # a LangSmith span when LANGSMITH_TRACING=true, else a no-op
def rerank(query: str, docs: list, top_k: int) -> list[tuple]:
    """Score each (query, chunk) pair together; return the best top_k as (doc, score)."""
    pairs = [(query, d.page_content) for d in docs]
    scores = get_reranker().predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    logger.debug("ALL RANKS %s", [(d.id, round(float(s), 4)) for d, s in ranked])
    return ranked[:top_k]

# used to call reranker once
if __name__ == "__main__":
    get_reranker()