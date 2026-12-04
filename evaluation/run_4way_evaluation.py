"""Four-way evaluation: Dense/Hybrid x Original/Updated Knowledge Base.

Run from the project root:
    python evaluation/run_4way_evaluation.py --limit 0

Optional:
    python evaluation/run_4way_evaluation.py --limit 20
    python evaluation/run_4way_evaluation.py --limit 0 --kb-variants original=knowledge-base "updated=knowledge-base - update"

Each configuration writes to a separate CSV. Existing successful rows are
reused when --resume is enabled (default), so interrupted runs can continue.
"""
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

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
EXCEL_PATH = ROOT / "bo_200_cau_hoi_va_tra_loi_du_hoc_Han_Quoc.xlsx"

load_dotenv(ROOT / ".env")

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TOP_K = int(os.getenv("TOP_K", "2"))
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.5"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.5"))
RRF_K = int(os.getenv("RRF_K", "60"))
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TEMPERATURE = 0.2
MAX_TOKENS = 700
MAX_CONTEXT_CHARS = 18000
MAX_DOC_CHARS = 6000

def tokenize(value):
    return re.findall(r"\w+", str(value or "").lower(), flags=re.UNICODE)

def normalize_text(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", value).strip()

def exact_match(prediction, reference):
    return int(normalize_text(prediction) == normalize_text(reference))

def token_f1(prediction, reference):
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    pc, rc = {}, {}
    for t in pred: pc[t] = pc.get(t, 0) + 1
    for t in ref: rc[t] = rc.get(t, 0) + 1
    overlap = sum(min(n, rc.get(t, 0)) for t, n in pc.items())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)

def load_kb(kb_path):
    path = ROOT / kb_path
    if not path.exists():
        raise FileNotFoundError(f"Knowledge Base not found: {path}")
    docs = []
    for file in sorted(path.rglob("*.md")):
        content = file.read_text(encoding="utf-8", errors="ignore").strip()
        if content:
            docs.append({
                "name": file.stem,
                "path": str(file.relative_to(ROOT)),
                "text": content
            })
    if not docs:
        raise RuntimeError(f"No Markdown documents found in {path}")
    return docs

def build_resources(docs):
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = embedder.encode(
        [d["text"] for d in docs],
        normalize_embeddings=True,
        show_progress_bar=True
    )
    bm25 = BM25Okapi([tokenize(d["text"]) for d in docs])
    return embedder, embeddings, bm25

def dense_retrieve(query, docs, embedder, embeddings):
    q = embedder.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ q
    indexes = np.argsort(scores)[::-1][:TOP_K]
    return [{"index": int(i), "score": float(scores[i]), "document": docs[int(i)]}
            for i in indexes]

def hybrid_retrieve(query, docs, embedder, embeddings, bm25):
    q = embedder.encode([query], normalize_embeddings=True)[0]
    dense_scores = embeddings @ q
    dense_indexes = np.argsort(dense_scores)[::-1]
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_indexes = np.argsort(bm25_scores)[::-1]
    fused = {}
    for rank, idx in enumerate(dense_indexes, start=1):
        idx = int(idx)
        fused[idx] = fused.get(idx, 0.0) + DENSE_WEIGHT / (RRF_K + rank)
    rank = 0
    for idx in bm25_indexes:
        idx = int(idx)
        if bm25_scores[idx] <= 0:
            continue
        rank += 1
        fused[idx] = fused.get(idx, 0.0) + BM25_WEIGHT / (RRF_K + rank)
    indexes = sorted(fused, key=fused.get, reverse=True)[:TOP_K]
    return [{"index": i, "score": float(fused[i]), "document": docs[i]} for i in indexes]

def build_context(hits):
    return "\n\n".join(
        f"[{h['document']['name']}]\n{h['document']['text'][:MAX_DOC_CHARS]}"
        for h in hits
    )[:MAX_CONTEXT_CHARS]

def call_llm(client, question, context):
    prompt = f"""You are Korea Study's helpful education assistant.
Answer in the user's language.
Use only the supplied context when making factual claims.
If the context is insufficient, say so clearly.
Do not invent information.

CONTEXT:
{context or '(No knowledge-base documents found.)'}

USER QUESTION:
{question}"""
    for attempt in range(6):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            answer = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            return (
                answer,
                getattr(usage, "prompt_tokens", None) if usage else None,
                getattr(usage, "completion_tokens", None) if usage else None
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status != 429 or attempt == 5:
                raise
            headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
            retry = headers.get("retry-after") or headers.get("Retry-After")
            try:
                wait = float(retry)
            except (TypeError, ValueError):
                wait = min(60, 5 * (2 ** attempt))
            print(f"429 rate limit; waiting {wait:.1f}s")
            time.sleep(wait)

def evaluate_one(method, kb_key, dataset, docs, embedder, embeddings, bm25,
                 client, limit, resume):
    output = RESULTS_DIR / f"{method}_{kb_key}_results.csv"
    if limit:
        dataset = dataset.head(limit).copy()

    old = pd.read_csv(output) if resume and output.exists() else pd.DataFrame()
    done = set()
    if not old.empty and "id" in old.columns:
        done = set(old.loc[old["error"].fillna("").eq(""), "id"].tolist())

    rows = old.to_dict("records") if not old.empty else []
    retrieve = dense_retrieve if method == "dense" else hybrid_retrieve

    for pos, (_, row) in enumerate(dataset.iterrows(), start=1):
        qid = row["Thứ tự"]
        if qid in done:
            print(f"[{kb_key}/{method}] {pos}/{len(dataset)} ID={qid}: already done")
            continue
        question, reference = str(row["Câu hỏi"]), str(row["Câu trả lời"])
        print(f"\n[{kb_key}/{method}] {pos}/{len(dataset)} ID={qid}")
        started = time.perf_counter()
        rec = {
            "id": qid, "knowledge_base": kb_key, "method": method,
            "question": question, "reference_answer": reference,
            "generated_answer": "", "retrieved_documents": "",
            "retrieval_scores": "", "retrieval_time_seconds": None,
            "generation_time_seconds": None, "total_time_seconds": None,
            "exact_match": None, "token_f1": None,
            "prompt_tokens": None, "completion_tokens": None, "error": ""
        }
        try:
            t0 = time.perf_counter()
            if method == "dense":
                hits = retrieve(question, docs, embedder, embeddings)
            else:
                hits = retrieve(question, docs, embedder, embeddings, bm25)
            retrieval_time = time.perf_counter() - t0
            context = build_context(hits)
            t1 = time.perf_counter()
            answer, prompt_tokens, completion_tokens = call_llm(client, question, context)
            generation_time = time.perf_counter() - t1
            rec.update({
                "generated_answer": answer,
                "retrieved_documents": json.dumps([h["document"]["path"] for h in hits], ensure_ascii=False),
                "retrieval_scores": json.dumps([h["score"] for h in hits]),
                "retrieval_time_seconds": retrieval_time,
                "generation_time_seconds": generation_time,
                "exact_match": exact_match(answer, reference),
                "token_f1": token_f1(answer, reference),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens
            })
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            print("ERROR:", rec["error"])
        rec["total_time_seconds"] = time.perf_counter() - started
        rows.append(rec)
        pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig")
        print(f"Saved checkpoint: {output}")
    return output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0,
                        help="0 means all 200 questions")
    parser.add_argument("--kb-variants", nargs="+",
                        default=["original=knowledge-base", "updated=knowledge-base - update"],
                        help='Pairs such as original=knowledge-base "updated=knowledge-base - update"')
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY missing in project .env")
    if TOP_K < 1 or DENSE_WEIGHT < 0 or BM25_WEIGHT < 0 or DENSE_WEIGHT + BM25_WEIGHT <= 0:
        raise ValueError("Invalid TOP_K or retrieval weights")

    if not EXCEL_PATH.exists():
        raise FileNotFoundError(EXCEL_PATH)
    data = pd.read_excel(EXCEL_PATH, sheet_name="Q&A Du học Hàn Quốc")
    required = ["Thứ tự", "Câu hỏi", "Câu trả lời"]
    if any(c not in data.columns for c in required):
        raise ValueError(f"Dataset must contain columns: {required}")
    data = data[required].dropna().copy()
    if data["Thứ tự"].duplicated().any():
        raise ValueError("Question IDs must be unique")
    if args.limit < 0:
        raise ValueError("--limit must be >= 0")

    variants = {}
    for item in args.kb_variants:
        if "=" not in item:
            raise ValueError(f"Invalid KB variant: {item}")
        key, path = item.split("=", 1)
        variants[key.strip()] = path.strip()
    if len(variants) < 2:
        raise ValueError("Provide at least two KB variants")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print("=" * 70)
    print("FOUR-WAY RAG EVALUATION")
    print(f"Dataset: {len(data)} questions | Model: {MODEL} | TOP_K: {TOP_K}")
    print(f"Runs: {len(variants)} KBs x 2 methods x {min(args.limit, len(data)) if args.limit else len(data)} questions")
    print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
    print("=" * 70)

    for kb_key, kb_path in variants.items():
        print(f"\n### KB: {kb_key} ({kb_path})")
        docs = load_kb(kb_path)
        print(f"Loaded {len(docs)} Markdown documents")
        embedder, embeddings, bm25 = build_resources(docs)
        for method in ["dense", "hybrid"]:
            evaluate_one(method, kb_key, data, docs, embedder, embeddings,
                         bm25, client, args.limit, args.resume)

    print("\nAll requested configurations processed.")
    print("Check each CSV's error column before interpreting averages.")
    print("Outputs: evaluation/results/{dense,hybrid}_{original,updated}_results.csv")

if __name__ == "__main__":
    main()
