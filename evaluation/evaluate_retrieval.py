"""Evaluate final hybrid+rerkanked retrieval using manually labeled source paths.

JSONL row: {"question":"...","relevant_sources":["visas/d2.md"]}
Run: python -m evaluation.evaluate_retrieval --input evaluation/retrieval_test.jsonl --k 5
"""
import argparse,json
from pathlib import Path
from rag.config import settings
from rag.ingestion import load_documents
from rag.chunking import chunk_documents
from rag.vector_store import VectorStore
from rag.retrieval import HybridRetriever
from evaluation.retrieval_metrics import recall_at_k,mrr,ndcg_at_k

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",required=True)
    parser.add_argument("--k",type=int,default=5)
    args=parser.parse_args()
    rows=[json.loads(x) for x in Path(args.input).read_text(encoding="utf-8").splitlines() if x.strip()]
    docs=load_documents(settings.kb_dir)
    chunks=chunk_documents(docs,settings.chunk_size,settings.chunk_overlap)
    store=VectorStore()
    store.index_chunks(chunks)
    retriever=HybridRetriever(store,chunks)
    metrics={"Recall@K":[],"MRR":[],"nDCG@K":[]}
    for row in rows:
        hits=retriever.retrieve_and_rerank([row["question"]])
        ranked=[h.get("metadata",{}).get("source") for h in hits]
        relevant=row["relevant_sources"]
        metrics["Recall@K"].append(recall_at_k(ranked,relevant,args.k))
        metrics["MRR"].append(mrr(ranked,relevant))
        metrics["nDCG@K"].append(ndcg_at_k(ranked,relevant,args.k))
    print("Questions:",len(rows))
    for name,values in metrics.items():
        print(f"{name}: {sum(values)/len(values):.4f}" if values else f"{name}: n/a")
if __name__=="__main__":main()
