from langchain_chroma import Chroma
from langchain_core.documents import Document
from functools import lru_cache

from src.config import CONFIG, PROJECT_ROOT, get_embeddings

# One folder per provider: Ollama (768-dim) and Bedrock Titan vectors are not
# comparable, so they must never share a collection.
CHROMA_DIR = PROJECT_ROOT / CONFIG["ingest"]["chroma_dir"] / CONFIG["provider"]

# Only one instance for all modules
@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    return Chroma(collection_name = CONFIG["ingest"]["collection"],
                      embedding_function = get_embeddings(),
                      persist_directory = str(CHROMA_DIR))


def load_chunks(where: dict | None = None) -> list[Document]:
    """Chunks from Chroma as Documents, optionally filtered by metadata
    (e.g. {"source": "PA2025-0002.pdf"}). Chroma's .get() returns parallel lists,
    so rebuild Documents, keeping the id (hybrid_search matches chunks by id)."""
    data = get_vector_store().get(where=where) if where else get_vector_store().get()
    return [Document(id=i, page_content=t, metadata=m)
            for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])]

