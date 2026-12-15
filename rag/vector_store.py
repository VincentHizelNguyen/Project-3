import chromadb
from sentence_transformers import SentenceTransformer
from .config import settings
class VectorStore:
    def __init__(self):
        self.embedder=SentenceTransformer(settings.embedding_model)
        self.client=chromadb.PersistentClient(path=str(settings.persist_dir))
        self.collection=self.client.get_or_create_collection(name=settings.collection,metadata={"hnsw:space":"cosine"})
    def index_chunks(self,chunks,batch_size=128):
        expected={c["id"] for c in chunks}
        existing=self.collection.get(include=[])["ids"]
        stale=list(set(existing)-expected)
        if stale:self.collection.delete(ids=stale)
        total=0
        for start in range(0,len(chunks),batch_size):
            batch=chunks[start:start+batch_size]
            vectors=self.embedder.encode([c["text"] for c in batch],normalize_embeddings=True,convert_to_numpy=True).tolist()
            self.collection.upsert(ids=[c["id"] for c in batch],documents=[c["text"] for c in batch],embeddings=vectors,metadatas=[{k:v for k,v in c.items() if k not in ("id","text")} for c in batch])
            total+=len(batch)
        return total
    def search(self,query,k):
        count=self.collection.count()
        if not count:return []
        vector=self.embedder.encode([query],normalize_embeddings=True).tolist()[0]
        result=self.collection.query(query_embeddings=[vector],n_results=min(k,count),include=["documents","metadatas","distances"])
        return [{"id":result["ids"][0][i],"text":result["documents"][0][i],"metadata":result["metadatas"][0][i] or {},"score":1.0-float(result["distances"][0][i])} for i in range(len(result["ids"][0]))]
