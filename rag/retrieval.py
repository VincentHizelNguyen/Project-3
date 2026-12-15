import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from .config import settings
def tokenize(text):return re.findall(r"[^\W_]+",text.casefold(),flags=re.UNICODE)
class HybridRetriever:
    def __init__(self,store,chunks):
        self.store,self.chunks=store,chunks
        self.bm25=BM25Okapi([tokenize(c["text"]) for c in chunks]) if chunks else None
        self.reranker=CrossEncoder(settings.reranker_model)
    def rewrite_queries(self,question,history,client):
        if not history:return [question]
        transcript="\n".join(f"{m['role']}: {m['content']}" for m in history[-8:])
        prompt=("Rewrite the latest question as a standalone search query using conversation context to resolve references. Preserve all intents. Return one query only; do not answer.\n"+transcript+"\nLatest question: "+question)
        try:
            response=client.chat.completions.create(model=settings.groq_model,messages=[{"role":"user","content":prompt}],temperature=0,max_tokens=160)
            rewritten=(response.choices[0].message.content or "").strip()
            return list(dict.fromkeys([question,rewritten])) if rewritten else [question]
        except Exception as exc:
            print(f"[rewrite] fallback: {exc}")
            return [question]
    def retrieve(self,query):
        dense=self.store.search(query,settings.candidate_k);lexical=[];tokens=tokenize(query)
        if self.bm25 and tokens:
            scores=self.bm25.get_scores(tokens)
            for i in sorted(range(len(scores)),key=lambda x:scores[x],reverse=True)[:settings.candidate_k]:
                if scores[i]>0:
                    c=self.chunks[i];lexical.append({"id":c["id"],"text":c["text"],"metadata":c,"score":float(scores[i])})
        fused={}
        for results,weight in ((dense,settings.dense_weight),(lexical,settings.bm25_weight)):
            for rank,hit in enumerate(results,1):
                item=fused.setdefault(hit["id"],{**hit,"rrf_score":0.0})
                item["rrf_score"]+=weight/(settings.rrf_k+rank)
        return sorted(fused.values(),key=lambda x:x["rrf_score"],reverse=True)
    def retrieve_and_rerank(self,queries):
        merged={}
        for query in queries:
            for hit in self.retrieve(query):
                if hit["id"] not in merged or hit["rrf_score"]>merged[hit["id"]]["rrf_score"]:merged[hit["id"]]=hit
        candidates=sorted(merged.values(),key=lambda x:x["rrf_score"],reverse=True)[:settings.candidate_k]
        if not candidates:return []
        scores=self.reranker.predict([(queries[0],h["text"]) for h in candidates],show_progress_bar=False)
        for hit,score in zip(candidates,scores):hit["rerank_score"]=float(score)
        return sorted(candidates,key=lambda x:x["rerank_score"],reverse=True)[:settings.rerank_top_k]
