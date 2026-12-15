"""Run the four V2 configurations: Dense/Hybrid x Original/Updated KB.

The workbook provides reference answers but no gold source labels. This script
therefore reports answer Exact Match/Token F1 and timing, not Recall/MRR/nDCG.
Run a small smoke evaluation first:
    python -m evaluation.run_rag_v2_benchmark --limit 3
Full run (up to 800 Groq generations):
    python -m evaluation.run_rag_v2_benchmark --limit 0
"""
import argparse
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag.config import ROOT, settings
from rag.ingestion import load_documents
from rag.chunking import chunk_documents
from rag.vector_store import VectorStore
from rag.retrieval import DenseRetriever, HybridRetriever
from rag.generation import generate_answer

load_dotenv(ROOT / ".env")
DATASET = ROOT / "bo_200_cau_hoi_va_tra_loi_du_hoc_Han_Quoc.xlsx"
RESULTS = ROOT / "evaluation" / "results" / "rag_v2"
KB_PATHS = {
    "original": ROOT / "knowledge-base",
    "updated": ROOT / "knowledge-base - update",
}


def tokens(value):
    return re.findall(r"[^\\W_]+", str(value or "").casefold(), flags=re.UNICODE)


def normalize(value):
    return re.sub(
        r"\\s+", " ", unicodedata.normalize("NFKC", str(value or "")).casefold()
    ).strip()


def exact_match(prediction, reference):
    return int(normalize(prediction) == normalize(reference))


def token_f1(prediction, reference):
    predicted, expected = tokens(prediction), tokens(reference)
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    from collections import Counter
    p, r = Counter(predicted), Counter(expected)
    overlap = sum((p & r).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3,
                        help="Number of questions; 0 means all.")
    args = parser.parse_args()
    if args.limit < 0:
        raise ValueError("--limit must be >= 0")
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY missing from project .env")
    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    frame = pd.read_excel(DATASET, sheet_name="Q&A Du học Hàn Quốc")
    required = ["Thứ tự", "Câu hỏi", "Câu trả lời"]
    if not all(column in frame.columns for column in required):
        raise ValueError(f"Workbook must contain columns: {required}")
    frame = frame[required].dropna().copy()
    if args.limit:
        frame = frame.head(args.limit)
    RESULTS.mkdir(parents=True, exist_ok=True)

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    embedder = SentenceTransformer(settings.embedding_model)
    reranker = CrossEncoder(settings.reranker_model)
    resources = {}

    # Build each KB once. Dense and Hybrid share the same Chroma collection.
    for key, path in KB_PATHS.items():
        docs = load_documents(path)
        chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
        store = VectorStore(
            collection_name=f"korea-study-v2-{key}",
            persist_dir=settings.persist_dir,
            embedder=embedder,
        )
        store.index_chunks(chunks)
        resources[key] = {
            "dense": DenseRetriever(store, chunks, reranker=reranker),
            "hybrid": HybridRetriever(store, chunks, reranker=reranker),
        }
        print(f"{key}: {len(docs)} docs, {len(chunks)} chunks")

    summary = []
    for kb_key in ("original", "updated"):
        for method in ("dense", "hybrid"):
            retriever = resources[kb_key][method]
            output = RESULTS / f"{method}_{kb_key}.csv"
            rows = []
            for position, (_, row) in enumerate(frame.iterrows(), 1):
                question = str(row["Câu hỏi"])
                reference = str(row["Câu trả lời"])
                start = time.perf_counter()
                retrieval_start = time.perf_counter()
                hits = retriever.retrieve_and_rerank([question])
                retrieval_seconds = time.perf_counter() - retrieval_start
                generation_start = time.perf_counter()
                generated = generate_answer(client, question, hits)
                generation_seconds = time.perf_counter() - generation_start
                rows.append({
                    "id": row["Thứ tự"],
                    "kb": kb_key,
                    "method": method,
                    "question": question,
                    "reference_answer": reference,
                    "generated_answer": generated,
                    "retrieved_sources": json.dumps(
                        [h.get("metadata", {}).get("source", "") for h in hits],
                        ensure_ascii=False,
                    ),
                    "retrieval_seconds": retrieval_seconds,
                    "generation_seconds": generation_seconds,
                    "total_seconds": time.perf_counter() - start,
                    "exact_match": exact_match(generated, reference),
                    "token_f1": token_f1(generated, reference),
                    "error": "",
                })
                print(
                    f"[{kb_key}/{method}] {position}/{len(frame)} "
                    f"F1={rows[-1]['token_f1']:.3f} "
                    f"retrieval={retrieval_seconds:.2f}s"
                )
                pd.DataFrame(rows).to_csv(
                    output, index=False, encoding="utf-8-sig"
                )
            valid = pd.DataFrame(rows)
            summary.append({
                "kb": kb_key,
                "method": method,
                "questions": len(valid),
                "exact_match_rate": valid["exact_match"].mean(),
                "token_f1": valid["token_f1"].mean(),
                "retrieval_seconds_avg": valid["retrieval_seconds"].mean(),
                "generation_seconds_avg": valid["generation_seconds"].mean(),
                "total_seconds_avg": valid["total_seconds"].mean(),
            })

    summary_path = RESULTS / "summary.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"Saved benchmark: {summary_path}")


if __name__ == "__main__":
    main()
