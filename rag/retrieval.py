import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from .config import settings


def tokenize(text):
    return re.findall(r"[^\\W_]+", text.casefold(), flags=re.UNICODE)


class _RerankedRetriever:
    def __init__(self, store, chunks, reranker=None):
        self.store = store
        self.chunks = chunks
        self.reranker = reranker or CrossEncoder(settings.reranker_model)

    def rerank(self, query, candidates):
        if not candidates:
            return []
        candidates = candidates[:settings.candidate_k]
        scores = self.reranker.predict(
            [(query, hit["text"]) for hit in candidates],
            show_progress_bar=False,
        )
        for hit, score in zip(candidates, scores):
            hit["rerank_score"] = float(score)
        return sorted(
            candidates, key=lambda hit: hit["rerank_score"], reverse=True
        )[:settings.rerank_top_k]

    def rewrite_queries(self, question, history, client):
        if not history:
            return [question]
        transcript = "\\n".join(
            f"{item['role']}: {item['content']}" for item in history[-8:]
        )
        prompt = (
            "Rewrite the latest question as a standalone search query using "
            "conversation context to resolve references. Preserve all intents. "
            "Return one query only; do not answer.\\n"
            + transcript + "\\nLatest question: " + question
        )
        try:
            response = client.chat.completions.create(
                model=settings.groq_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=160,
            )
            rewritten = (response.choices[0].message.content or "").strip()
            return list(dict.fromkeys([question, rewritten])) if rewritten else [question]
        except Exception as exc:
            print(f"[rewrite] fallback: {exc}")
            return [question]


class DenseRetriever(_RerankedRetriever):
    """Dense-only candidate retrieval followed by the shared cross-encoder."""

    def retrieve_and_rerank(self, queries):
        merged = {}
        for query in queries:
            for hit in self.store.search(query, settings.candidate_k):
                previous = merged.get(hit["id"])
                if previous is None or hit["score"] > previous["score"]:
                    merged[hit["id"]] = hit
        candidates = sorted(
            merged.values(), key=lambda hit: hit["score"], reverse=True
        )
        return self.rerank(queries[0], candidates)


class HybridRetriever(_RerankedRetriever):
    """Dense + BM25 candidate retrieval, weighted RRF, then shared reranking."""

    def __init__(self, store, chunks, reranker=None):
        super().__init__(store, chunks, reranker=reranker)
        self.bm25 = (
            BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])
            if chunks else None
        )

    def retrieve(self, query):
        dense = self.store.search(query, settings.candidate_k)
        lexical = []
        tokens = tokenize(query)
        if self.bm25 and tokens:
            scores = self.bm25.get_scores(tokens)
            for index in sorted(
                range(len(scores)), key=lambda item: scores[item], reverse=True
            )[:settings.candidate_k]:
                if scores[index] > 0:
                    chunk = self.chunks[index]
                    lexical.append({
                        "id": chunk["id"],
                        "text": chunk["text"],
                        "metadata": {
                            key: value for key, value in chunk.items()
                            if key not in ("id", "text")
                        },
                        "score": float(scores[index]),
                    })

        fused = {}
        for results, weight in (
            (dense, settings.dense_weight),
            (lexical, settings.bm25_weight),
        ):
            for rank, hit in enumerate(results, 1):
                item = fused.setdefault(
                    hit["id"], {**hit, "rrf_score": 0.0}
                )
                item["rrf_score"] += weight / (settings.rrf_k + rank)
        return sorted(
            fused.values(), key=lambda item: item["rrf_score"], reverse=True
        )

    def retrieve_and_rerank(self, queries):
        merged = {}
        for query in queries:
            for hit in self.retrieve(query):
                previous = merged.get(hit["id"])
                if previous is None or hit["rrf_score"] > previous["rrf_score"]:
                    merged[hit["id"]] = hit
        candidates = sorted(
            merged.values(),
            key=lambda hit: hit["rrf_score"],
            reverse=True,
        )
        return self.rerank(queries[0], candidates)
