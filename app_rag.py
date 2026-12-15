import os
import uuid
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag.config import ROOT, settings
from rag.ingestion import load_documents
from rag.chunking import chunk_documents
from rag.vector_store import VectorStore
from rag.retrieval import DenseRetriever, HybridRetriever
from rag.memory import ConversationMemory
from rag.generation import generate_answer

load_dotenv(ROOT / ".env")
if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("Missing GROQ_API_KEY in .env")

KB_PATHS = {
    "Original": ROOT / "knowledge-base",
    "Updated": ROOT / "knowledge-base - update",
}
client = Groq(api_key=os.environ["GROQ_API_KEY"])
memory = ConversationMemory()

print("Loading shared multilingual embedding model...")
embedder = SentenceTransformer(settings.embedding_model)
print("Loading shared cross-encoder reranker...")
reranker = CrossEncoder(settings.reranker_model)

RESOURCES = {}
for kb_label, kb_path in KB_PATHS.items():
    print(f"\\nPreparing {kb_label} KB: {kb_path}")
    documents = load_documents(kb_path)
    chunks = chunk_documents(
        documents, settings.chunk_size, settings.chunk_overlap
    )
    collection = "korea-study-v2-" + kb_label.lower()
    store = VectorStore(
        collection_name=collection,
        persist_dir=settings.persist_dir,
        embedder=embedder,
    )
    indexed = store.index_chunks(chunks)
    RESOURCES[kb_label] = {
        "documents": documents,
        "chunks": chunks,
        "store": store,
        "dense": DenseRetriever(store, chunks, reranker=reranker),
        "hybrid": HybridRetriever(store, chunks, reranker=reranker),
    }
    print(
        f"{kb_label}: {len(documents)} documents, {len(chunks)} chunks, "
        f"{indexed} indexed in {collection}"
    )


def answer(message, history, kb_label, method, session_id):
    question = (message or "").strip()
    if not question:
        return "Vui lòng nhập câu hỏi."
    resource = RESOURCES[kb_label]
    session_key = f"{session_id}:{kb_label}:{method}"
    prior = memory.recent(session_key)
    retriever = resource[method.lower()]
    queries = retriever.rewrite_queries(question, prior, client)
    hits = retriever.retrieve_and_rerank(queries)
    result = generate_answer(client, question, hits)
    memory.add(session_key, "user", question)
    memory.add(session_key, "assistant", result)
    return result


with gr.Blocks() as demo:
    gr.Markdown("# Korea Study AI — RAG V2 Benchmark")
    gr.Markdown(
        "So sánh Dense và Hybrid trên cùng pipeline V2, với hai KB độc lập. "
        "Cả hai phương pháp dùng chung embedding, chunking, reranker, Groq và prompt."
    )
    with gr.Row():
        kb_choice = gr.Dropdown(
            choices=["Original", "Updated"],
            value="Original",
            label="Knowledge Base",
        )
        method_choice = gr.Dropdown(
            choices=["Dense", "Hybrid"],
            value="Hybrid",
            label="Retrieval method",
        )
    session = gr.State(lambda: str(uuid.uuid4()))
    gr.ChatInterface(
        fn=answer,
        title="RAG V2 — Chat experiment",
        additional_inputs=[kb_choice, method_choice, session],
        examples=[
            ["Korea Study cung cấp những dịch vụ gì?", "Original", "Hybrid", str(uuid.uuid4())],
            ["So sánh visa D-2 và D-4.", "Updated", "Dense", str(uuid.uuid4())],
            ["Học phí KAIST là bao nhiêu?", "Updated", "Hybrid", str(uuid.uuid4())],
        ],
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
