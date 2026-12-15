from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env.rag.example", override=False)
@dataclass(frozen=True)
class Settings:
    kb_dir: Path = ROOT / os.getenv("ACTIVE_KB_DIR", "knowledge-base")
    persist_dir: Path = ROOT / os.getenv("CHROMA_PERSIST_DIR", ".chroma")
    collection: str = os.getenv("CHROMA_COLLECTION", "korea-study")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    dense_weight: float = float(os.getenv("DENSE_WEIGHT", "0.5"))
    bm25_weight: float = float(os.getenv("BM25_WEIGHT", "0.5"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    candidate_k: int = int(os.getenv("RETRIEVAL_CANDIDATES", "20"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", "4"))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "14000"))
settings = Settings()
