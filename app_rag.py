import os,uuid
import gradio as gr
from dotenv import load_dotenv
from groq import Groq
from rag.config import settings
from rag.ingestion import load_documents
from rag.chunking import chunk_documents
from rag.vector_store import VectorStore
from rag.retrieval import HybridRetriever
from rag.memory import ConversationMemory
from rag.generation import generate_answer
load_dotenv()
if not os.getenv("GROQ_API_KEY"):raise RuntimeError("Missing GROQ_API_KEY in .env")
docs=load_documents(settings.kb_dir)
chunks=chunk_documents(docs,settings.chunk_size,settings.chunk_overlap)
print(f"Loaded {len(docs)} documents; built {len(chunks)} chunks.")
store=VectorStore()
print(f"Upserted {store.index_chunks(chunks)} chunks to persistent ChromaDB.")
retriever=HybridRetriever(store,chunks);client=Groq(api_key=os.environ["GROQ_API_KEY"]);memory=ConversationMemory()
def answer(message,history,session_id):
    question=(message or "").strip()
    if not question:return "Vui lòng nhập câu hỏi."
    prior=memory.recent(session_id)
    queries=retriever.rewrite_queries(question,prior,client)
    hits=retriever.retrieve_and_rerank(queries)
    result=generate_answer(client,question,hits)
    memory.add(session_id,"user",question);memory.add(session_id,"assistant",result)
    return result

with gr.Blocks() as demo:
    gr.Markdown("# Korea Study AI Assistant")
    gr.Markdown(
        "ChromaDB · Dense + BM25 · Weighted RRF · "
        "Cross-encoder reranking · Conversation memory"
    )

    session = gr.State(lambda: str(uuid.uuid4()))

    gr.ChatInterface(
        fn=answer,
        title="Study in Korea assistant",
        additional_inputs=[session],
        examples=[
            ["Korea Study cung cấp những dịch vụ gì?", str(uuid.uuid4())],
            ["So sánh visa D-2 và D-4.", str(uuid.uuid4())],
            ["Học phí KAIST là bao nhiêu?", str(uuid.uuid4())],
        ],
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())

