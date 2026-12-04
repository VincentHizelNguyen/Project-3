
"""Evaluate Dense vs Hybrid retrieval for Korea Study RAG."""

from pathlib import Path
from datetime import datetime
import argparse
import json
import os
import re
import time
import unicodedata

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
EXCEL_PATH = ROOT / "bo_200_cau_hoi_va_tra_loi_du_hoc_Han_Quoc.xlsx"

load_dotenv(ROOT / ".env")

KB_DIR_NAME = os.getenv("KB_DIR", "knowledge-base")
KB = ROOT / KB_DIR_NAME

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TOP_K = int(os.getenv("TOP_K", "2"))
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.5"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.5"))
RRF_K = int(os.getenv("RRF_K", "60"))

EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

TEMPERATURE = 0.2
MAX_TOKENS = 700
MAX_CONTEXT_CHARS = 18000
MAX_DOC_CHARS = 6000

client = None


# =========================================================
# 2. LOAD KNOWLEDGE BASE AND MODELS
# =========================================================

def load_documents():
    if not KB.exists():
        raise FileNotFoundError(f"Knowledge Base not found: {KB}")

    docs = []

    for path in sorted(KB.rglob("*.md")):
        content = path.read_text(
            encoding="utf-8",
            errors="ignore"
        ).strip()

        if content:
            docs.append({
                "name": path.stem,
                "path": str(path.relative_to(ROOT)),
                "text": content
            })

    if not docs:
        raise RuntimeError(f"No Markdown documents found in {KB}")

    return docs


def tokenize(text):
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)


def load_resources():
    print(f"Knowledge Base: {KB}")
    print(f"LLM: {MODEL}")
    print(f"TOP_K: {TOP_K}")

    docs = load_documents()
    print(f"Loaded {len(docs)} Markdown documents.")

    print("Loading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print("Creating document embeddings...")
    embeddings = embedder.encode(
        [doc["text"] for doc in docs],
        normalize_embeddings=True,
        show_progress_bar=True
    )

    print("Creating BM25 index...")
    tokenized_docs = [tokenize(doc["text"]) for doc in docs]
    bm25 = BM25Okapi(tokenized_docs)

    return docs, embedder, embeddings, bm25


# =========================================================
# 3. RETRIEVAL METHODS
# =========================================================

def dense_retrieve(query, docs, embedder, embeddings):
    query_vector = embedder.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = embeddings @ query_vector
    indexes = np.argsort(scores)[::-1][:TOP_K]

    return [
        {
            "index": int(index),
            "score": float(scores[index]),
            "document": docs[index]
        }
        for index in indexes
    ]


def hybrid_retrieve(query, docs, embedder, embeddings, bm25):
    query_vector = embedder.encode(
        [query],
        normalize_embeddings=True
    )[0]

    dense_scores = embeddings @ query_vector
    dense_indexes = np.argsort(dense_scores)[::-1]

    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_indexes = np.argsort(bm25_scores)[::-1]

    fused_scores = {}

    # Dense ranking: same ranking logic as app_groq.py
    for rank, index in enumerate(dense_indexes, start=1):
        index = int(index)
        fused_scores[index] = (
            fused_scores.get(index, 0.0)
            + DENSE_WEIGHT / (RRF_K + rank)
        )

    # BM25 ranking: only documents with positive keyword scores
    bm25_rank = 0

    for index in bm25_indexes:
        index = int(index)

        if bm25_scores[index] <= 0:
            continue

        bm25_rank += 1
        fused_scores[index] = (
            fused_scores.get(index, 0.0)
            + BM25_WEIGHT / (RRF_K + bm25_rank)
        )

    ranked_indexes = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )[:TOP_K]

    return [
        {
            "index": index,
            "score": float(fused_scores[index]),
            "document": docs[index]
        }
        for index in ranked_indexes
    ]


# =========================================================
# 4. COMMON PROMPT AND ANSWER GENERATION
# =========================================================

def build_context(hits):
    parts = []

    for hit in hits:
        doc = hit["document"]
        parts.append(
            f"[{doc['name']}]\n{doc['text'][:MAX_DOC_CHARS]}"
        )

    return "\n\n".join(parts)[:MAX_CONTEXT_CHARS]



def generate_answer(question, context):
    prompt = f"""You are Korea Study's helpful education assistant.
Answer in the user's language.
Use only the supplied context when making factual claims.
If the context is insufficient, say so clearly.

CONTEXT:
{context or '(No knowledge-base documents found.)'}

USER QUESTION:
{question}"""

    max_attempts = 5
    response = None

    for attempt in range(1, max_attempts + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            break

        except Exception as exc:
            status_code = getattr(exc, "status_code", None)

            # Only retry rate-limit errors (HTTP 429).
            if status_code != 429 or attempt == max_attempts:
                raise

            # Prefer the retry delay supplied by the API.
            headers = getattr(
                getattr(exc, "response", None),
                "headers",
                {}
            ) or {}

            retry_after = (
                headers.get("retry-after")
                or headers.get("Retry-After")
            )

            try:
                wait_seconds = float(retry_after)
            except (TypeError, ValueError):
                wait_seconds = 5 * (2 ** (attempt - 1))

            print(
                f"  Rate limit reached. "
                f"Retry {attempt}/{max_attempts - 1} "
                f"after {wait_seconds:.1f}s..."
            )

            time.sleep(wait_seconds)

    answer_text = response.choices[0].message.content or ""

    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    completion_tokens = (
        getattr(usage, "completion_tokens", None) if usage else None
    )

    return answer_text, prompt_tokens, completion_tokens

# =========================================================
# 5. METRICS
# =========================================================

def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(prediction, reference):
    return int(normalize_text(prediction) == normalize_text(reference))


def token_f1(prediction, reference):
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens and not ref_tokens:
        return 1.0

    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts = {}
    ref_counts = {}

    for token in pred_tokens:
        pred_counts[token] = pred_counts.get(token, 0) + 1

    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1

    overlap = sum(
        min(count, ref_counts.get(token, 0))
        for token, count in pred_counts.items()
    )

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)

    return 2 * precision * recall / (precision + recall)


# =========================================================
# 6. EVALUATION LOOP
# =========================================================

def evaluate_method(
    method,
    dataset,
    docs,
    embedder,
    embeddings,
    bm25,
    limit
):
    output_path = RESULTS_DIR / f"{method}_results.csv"

    if method == "dense":
        retrieve = lambda q: dense_retrieve(
            q, docs, embedder, embeddings
        )
    else:
        retrieve = lambda q: hybrid_retrieve(
            q, docs, embedder, embeddings, bm25
        )

    results = []

    if limit is not None:
        dataset = dataset.head(limit)

    total = len(dataset)

    for position, (_, row) in enumerate(dataset.iterrows(), start=1):
        question = str(row["Câu hỏi"])
        reference = str(row["Câu trả lời"])
        question_id = row["Thứ tự"]

        print(f"\n[{method.upper()}] {position}/{total} | ID {question_id}")

        record = {
            "id": question_id,
            "method": method,
            "question": question,
            "reference_answer": reference,
            "generated_answer": "",
            "retrieved_documents": "",
            "retrieval_scores": "",
            "retrieval_time_seconds": None,
            "generation_time_seconds": None,
            "total_time_seconds": None,
            "exact_match": None,
            "token_f1": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "error": ""
        }

        total_start = time.perf_counter()

        try:
            retrieval_start = time.perf_counter()
            hits = retrieve(question)
            retrieval_time = time.perf_counter() - retrieval_start

            context = build_context(hits)

            generation_start = time.perf_counter()
            answer_text, prompt_tokens, completion_tokens = (
                generate_answer(question, context)
            )
            generation_time = time.perf_counter() - generation_start

            record.update({
                "generated_answer": answer_text,
                "retrieved_documents": json.dumps(
                    [hit["document"]["path"] for hit in hits],
                    ensure_ascii=False
                ),
                "retrieval_scores": json.dumps(
                    [hit["score"] for hit in hits]
                ),
                "retrieval_time_seconds": retrieval_time,
                "generation_time_seconds": generation_time,
                "exact_match": exact_match(answer_text, reference),
                "token_f1": token_f1(answer_text, reference),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens
            })

            print(
                f"  Retrieval: {retrieval_time:.3f}s | "
                f"Generation: {generation_time:.3f}s | "
                f"F1: {record['token_f1']:.3f}"
            )

        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  ERROR: {record['error']}")

        record["total_time_seconds"] = (
            time.perf_counter() - total_start
        )

        results.append(record)

        # Save after every question to protect completed results.
        pd.DataFrame(results).to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

    print(f"\nSaved: {output_path}")
    return pd.DataFrame(results)


# =========================================================
# 7. MAIN
# =========================================================

def main():
    global client

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Number of questions to evaluate. Use 0 for all."
    )
    parser.add_argument(
        "--method",
        choices=["dense", "hybrid", "both"],
        default="both"
    )
    args = parser.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {EXCEL_PATH}")

    if TOP_K < 1:
        raise ValueError("TOP_K must be at least 1.")

    if DENSE_WEIGHT < 0 or BM25_WEIGHT < 0:
        raise ValueError("Retrieval weights cannot be negative.")

    if DENSE_WEIGHT + BM25_WEIGHT <= 0:
        raise ValueError("At least one retrieval weight must be positive.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_excel(EXCEL_PATH, sheet_name="Q&A Du học Hàn Quốc")

    required_columns = ["Thứ tự", "Câu hỏi", "Câu trả lời"]
    if not all(column in dataset.columns for column in required_columns):
        raise ValueError(
            f"Dataset must contain columns: {required_columns}"
        )

    dataset = dataset[required_columns].dropna().copy()

    limit = None if args.limit == 0 else args.limit

    print("=" * 60)
    print("KOREA STUDY RAG - RETRIEVAL EVALUATION")
    print("=" * 60)
    print(f"Dataset rows: {len(dataset)}")
    print(f"Questions in this run: {min(limit, len(dataset)) if limit else len(dataset)}")
    print(f"Methods: {args.method}")
    print(f"Started: {datetime.now().isoformat(timespec='seconds')}")

    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    docs, embedder, embeddings, bm25 = load_resources()

    methods = ["dense", "hybrid"] if args.method == "both" else [args.method]

    for method in methods:
        evaluate_method(
            method,
            dataset,
            docs,
            embedder,
            embeddings,
            bm25,
            limit
        )

    print("\nEvaluation run completed.")
    print(f"Results directory: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
