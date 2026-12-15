"""Resumable four-way RAG V2 benchmark.

Run one batch:
  python -m evaluation.run_rag_v2_benchmark --start 1 --limit 10
Then:
  --start 11 --limit 10, --start 21 --limit 10, --start 31 --limit 10

Successful question IDs are saved after each answer and skipped on reruns.
If an API/network error occurs, the run stops safely; rerun the same command.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd
from rag.groq_retry import QuotaWaitExceeded, RotatingGroqClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag.config import ROOT, settings
from rag.ingestion import load_documents
from rag.chunking import chunk_documents
from rag.vector_store import VectorStore
from rag.retrieval import DenseRetriever, HybridRetriever
from rag.generation import generate_answer
from evaluation.rag_v2_quality_metrics import (
    rouge_l_f1, create_bert_scorer, bert_score_f1, judge_rag_quality,
)

DATASET = ROOT / "bo_200_cau_hoi_va_tra_loi_du_hoc_Han_Quoc.xlsx"
RESULTS = ROOT / "evaluation" / "results" / "rag_v2"
KB_PATHS = {
    "original": ROOT / "knowledge-base",
    "updated": ROOT / "knowledge-base - update",
}
CONFIGS = [(kb, method) for kb in ("original", "updated") for method in ("dense", "hybrid")]
METRIC_COLUMNS = (
    "token_f1", "rouge_l", "bert_score_f1",
    "context_precision", "context_recall", "faithfulness", "answer_relevancy",
)
RESULT_COLUMNS = [
    "id", "kb", "method", "question", "reference_answer", "generated_answer",
    "retrieved_sources", "retrieved_contexts", "retrieval_seconds", "generation_seconds",
    "total_seconds", "token_f1", "rouge_l", "bert_score_f1",
    "context_precision", "context_recall", "faithfulness", "answer_relevancy",
    "evaluation_error", "error",
]


def tokens(value):
    return re.findall(r"[^\W_]+", str(value or "").casefold(), flags=re.UNICODE)


def normalize(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or "")).casefold()).strip()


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


def output_path(kb, method):
    return RESULTS / f"{method}_{kb}.csv"


def read_existing(path):
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    try:
        data = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    # Backward-compatible loading of checkpoints created before the expanded
    # quality-metric columns were introduced.
    for column in RESULT_COLUMNS:
        if column not in data.columns:
            data[column] = None
    return data[RESULT_COLUMNS]



def is_complete_result(row):
    """A row is complete only when it has an answer and every required metric."""
    answer = row.get("generated_answer")
    if answer is None or pd.isna(answer) or not str(answer).strip():
        return False
    for error_column in ("error", "evaluation_error"):
        error_value = row.get(error_column)
        if error_value is not None and not pd.isna(error_value) and str(error_value).strip():
            return False
    for column in METRIC_COLUMNS:
        value = row.get(column)
        if pd.isna(value):
            return False
        try:
            if not math.isfinite(float(value)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def save_summary():
    summaries = []
    for kb, method in CONFIGS:
        data = read_existing(output_path(kb, method))
        if data.empty:
            continue
        # Only fully evaluated rows contribute to summaries. A failed or missing
        # metric means the question is incomplete and must not affect averages.
        valid = data[data.apply(is_complete_result, axis=1)]
        if valid.empty:
            continue
        metric_columns = (
            "token_f1", "rouge_l", "bert_score_f1",
            "context_precision", "context_recall", "faithfulness",
            "answer_relevancy", "retrieval_seconds", "generation_seconds",
            "total_seconds",
        )
        for col in metric_columns:
            if col in valid.columns:
                valid[col] = pd.to_numeric(valid[col], errors="coerce")
        summaries.append({
            "kb": kb,
            "method": method,
            "questions": int(valid["id"].nunique()),
            "token_f1": valid["token_f1"].mean(),
            "rouge_l": valid["rouge_l"].mean(),
            "bert_score_f1": valid["bert_score_f1"].mean(),
            "context_precision": valid["context_precision"].mean(),
            "context_recall": valid["context_recall"].mean(),
            "faithfulness": valid["faithfulness"].mean(),
            "answer_relevancy": valid["answer_relevancy"].mean(),
            "retrieval_seconds_avg": valid["retrieval_seconds"].mean(),
            "generation_seconds_avg": valid["generation_seconds"].mean(),
            "total_seconds_avg": valid["total_seconds"].mean(),
        })
    if summaries:
        pd.DataFrame(summaries).to_csv(RESULTS / "summary.csv", index=False, encoding="utf-8-sig")
        print("\nCurrent cumulative summary:")
        print(pd.DataFrame(summaries).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Resumable RAG V2 four-way benchmark")
    parser.add_argument("--start", type=int, default=1, help="1-based question position in workbook")
    parser.add_argument("--limit", type=int, default=10, help="Questions in this batch; default 10; 0 means through the end")
    args = parser.parse_args()
    if args.start < 1 or args.limit < 0:
        parser.error("--start must be >= 1 and --limit must be >= 0")
    if not any(os.getenv(f"GROQ_API_KEY_{index}") for index in range(1, 11)) and not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Add GROQ_API_KEY_1 through GROQ_API_KEY_10 to the environment.")
    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    frame = pd.read_excel(DATASET, sheet_name="Q&A Du học Hàn Quốc")
    required = ["Thứ tự", "Câu hỏi", "Câu trả lời"]
    if not all(column in frame.columns for column in required):
        raise ValueError(f"Workbook must contain columns: {required}")
    frame = frame[required].dropna().reset_index(drop=True)
    batch = frame.iloc[args.start - 1:]
    if args.limit:
        batch = batch.head(args.limit)
    if batch.empty:
        print("No questions in the requested range.")
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"Batch: workbook rows {args.start}–{args.start + len(batch) - 1} ({len(batch)} questions)")
    client = RotatingGroqClient.from_env(timeout=90.0)
    print(f"Configured Groq API keys: {client.key_count}")
    print("Loading shared embedding and reranker models...")
    embedder = SentenceTransformer(settings.embedding_model)
    reranker = CrossEncoder(settings.reranker_model)
    print("Loading Vietnamese BERTScore model...")
    bert_scorer = create_bert_scorer()
    resources = {}

    for kb, path in KB_PATHS.items():
        docs = load_documents(path)
        chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
        store = VectorStore(
            collection_name=f"korea-study-v2-{kb}",
            persist_dir=settings.persist_dir,
            embedder=embedder,
        )
        store.index_chunks(chunks)
        resources[kb] = {
            "dense": DenseRetriever(store, chunks, reranker=reranker),
            "hybrid": HybridRetriever(store, chunks, reranker=reranker),
        }
        print(f"{kb}: {len(docs)} documents, {len(chunks)} chunks")

    for kb, method in CONFIGS:
        retriever = resources[kb][method]
        path = output_path(kb, method)
        existing = read_existing(path)
        done_ids = set(
            existing.loc[existing.apply(is_complete_result, axis=1), "id"].astype(str)
        ) if not existing.empty else set()
        print(f"\\n[{kb}/{method}] {len(done_ids)} fully evaluated questions already saved.")
        for batch_position, (_, row) in enumerate(batch.iterrows(), 1):
            question_id = str(row["Thứ tự"])
            if question_id in done_ids:
                print(f"[{kb}/{method}] skip ID {question_id} (already completed)")
                continue

            question = str(row["Câu hỏi"])
            reference = str(row["Câu trả lời"])
            started = time.perf_counter()
            try:
                retrieval_started = time.perf_counter()
                hits = retriever.retrieve_and_rerank([question])
                retrieval_seconds = time.perf_counter() - retrieval_started
                generation_started = time.perf_counter()
                generated = generate_answer(client, question, hits)
                generation_seconds = time.perf_counter() - generation_started
                record = {
                    "id": row["Thứ tự"], "kb": kb, "method": method,
                    "question": question, "reference_answer": reference,
                    "generated_answer": generated,
                    "retrieved_sources": json.dumps(
                        [h.get("metadata", {}).get("source", "") for h in hits],
                        ensure_ascii=False,
                    ),
                    "retrieved_contexts": json.dumps(
                        [h.get("text", "") for h in hits],
                        ensure_ascii=False,
                    ),
                    "retrieval_seconds": retrieval_seconds,
                    "generation_seconds": generation_seconds,
                    "total_seconds": time.perf_counter() - started,
                    "token_f1": token_f1(generated, reference),
                    "rouge_l": rouge_l_f1(generated, reference),
                    "bert_score_f1": bert_score_f1(
                        bert_scorer, generated, reference
                    ),
                    "context_precision": None,
                    "context_recall": None,
                    "faithfulness": None,
                    "answer_relevancy": None,
                    "evaluation_error": "",
                    "error": "",
                }
                try:
                    judge_scores = judge_rag_quality(
                        client, question, reference, generated,
                        [h.get("text", "") for h in hits],
                    )
                    record.update(judge_scores)
                except QuotaWaitExceeded:
                    raise
                except Exception as judge_exc:
                    record["evaluation_error"] = (
                        f"{type(judge_exc).__name__}: {judge_exc}"
                    )
                    print(
                        f"[{kb}/{method}] WARNING: LLM quality judge failed: "
                        f"{record['evaluation_error']}"
                    )
                # Replace any prior incomplete/duplicate checkpoint row for this ID.
                # It becomes skippable only if every metric is now valid.
                existing = existing[existing["id"].astype(str) != question_id]
                existing = pd.concat([existing, pd.DataFrame([record])], ignore_index=True)
                existing.to_csv(path, index=False, encoding="utf-8-sig")
                if is_complete_result(record):
                    done_ids.add(question_id)
                else:
                    done_ids.discard(question_id)
                print(
                    f"[{kb}/{method}] {batch_position}/{len(batch)} ID={question_id} "
                    f"F1={record['token_f1']:.3f} total={record['total_seconds']:.1f}s"
                )
                save_summary()
            except Exception as exc:
                print(f"\nSTOPPED at [{kb}/{method}] question ID {question_id}: {type(exc).__name__}: {exc}")
                print("Completed rows are saved. Fix quota/network issue and rerun the SAME command; successful IDs will be skipped.")
                save_summary()
                if isinstance(exc, QuotaWaitExceeded):
                    delay = exc.retry_after_seconds
                    # If the provider did not expose a reset time, retry on the next hourly schedule.
                    resume_in = max(3600, float(delay or 0) + 60)
                    resume_at = datetime.now(timezone.utc) + timedelta(seconds=resume_in)
                    marker = RESULTS / ".resume_after"
                    marker.write_text(resume_at.isoformat(), encoding="utf-8")
                    print(f"Quota wait budget reached. Checkpoint saved; manual workflow rerun can resume after {resume_at.isoformat()}.")
                    return 75
                return 1

    save_summary()
    print(f"\nBatch finished. CSV results: {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
