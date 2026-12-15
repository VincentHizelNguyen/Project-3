
"""Korea Study Dense RAG assistant with chunk-level retrieval."""

from pathlib import Path
import os
import numpy as np
import gradio as gr

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =========================================================
# 1. CONFIGURATION
# =========================================================

load_dotenv()

ROOT = Path(__file__).resolve().parent
# =========================
# KNOWLEDGE BASE CONFIG
# =========================

KB_VERSION = os.getenv("KB_VERSION", "original").strip().lower()

KB_OPTIONS = {
    "original": "knowledge-base",
    "updated": "knowledge-base - update",
}

if KB_VERSION not in KB_OPTIONS:
    raise ValueError(
        f"Invalid KB_VERSION: {KB_VERSION}. "
        f"Choose one of: {list(KB_OPTIONS.keys())}"
    )

KB = ROOT / KB_OPTIONS[KB_VERSION]

if not KB.exists():
    raise FileNotFoundError(
        f"Knowledge Base not found: {KB}"
    )

print(f"Knowledge Base: {KB_VERSION}")
print(f"Knowledge Base path: {KB}")

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TOP_K = int(os.getenv("TOP_K", "4"))

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("Missing GROQ_API_KEY. Add it to your .env file.")

client = Groq(api_key=os.environ["GROQ_API_KEY"])

print("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)


# =========================================================
# 2. LOAD MARKDOWN DOCUMENTS
# =========================================================

def load_documents():
    documents = []

    if not KB.exists():
        print(f"Knowledge base not found: {KB}")
        return documents

    for path in sorted(KB.rglob("*.md")):
        try:
            text = path.read_text(
                encoding="utf-8",
                errors="ignore"
            ).strip()

            if not text:
                continue

            relative_path = path.relative_to(KB)

            documents.append({
                "name": path.stem,
                "path": str(relative_path),
                "doc_type": path.parent.name,
                "text": text
            })

        except Exception as e:
            print(f"Error loading {path}: {e}")

    print(f"Loaded {len(documents)} Markdown documents.")

    return documents


documents = load_documents()


# =========================================================
# 3. CHUNKING
# =========================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""]
)


def create_chunks(documents):
    chunks = []

    for doc in documents:
        split_texts = text_splitter.split_text(doc["text"])

        for index, chunk_text in enumerate(split_texts):
            chunks.append({
                "name": doc["name"],
                "path": doc["path"],
                "doc_type": doc["doc_type"],
                "chunk_index": index,
                "text": chunk_text
            })

    return chunks


chunks = create_chunks(documents)
print("\n========== SERVICES CHUNKS ==========")

for chunk in chunks:
    if chunk["path"].replace("\\", "/") == "company/services.md":
        print(f"\nChunk index: {chunk['chunk_index']}")
        print(chunk["text"])
        print("-" * 80)

print("=====================================\n")

print(f"Created {len(chunks)} chunks.")
print(
    f"Chunk configuration: "
    f"size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}"
)


# =========================================================
# 4. DENSE EMBEDDING
# =========================================================

if chunks:
    print("Generating chunk embeddings...")

    embeddings = embedder.encode(
        [chunk["text"] for chunk in chunks],
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

else:
    embeddings = np.empty(
        (0, 384),
        dtype=np.float32
    )

print(f"Embedding matrix shape: {embeddings.shape}")


# =========================================================
# 5. DENSE RETRIEVAL
# =========================================================

def retrieve(query, top_k=None):
    if not chunks:
        return []

    query_embedding = embedder.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = embeddings @ query_embedding

    k = min(top_k or TOP_K, len(chunks))
    indexes = np.argsort(scores)[::-1][:k]

    results = []

    for index in indexes:
        results.append((
            chunks[index],
            float(scores[index])
        ))

    return results


# =========================================================
# 6. GENERATE ANSWER
# =========================================================

def answer(message, history):
    debug_hits = retrieve(message, top_k=10)

    print("\n========== RETRIEVAL DEBUG ==========")
    print(f"Question: {message}")

    for rank, (chunk, score) in enumerate(debug_hits, 1):
        selected = rank <= TOP_K

        print(f"\nRank: {rank} | Used: {selected}")
        print(f"Document: {chunk['path']}")
        print(f"Chunk index: {chunk['chunk_index']}")
        print(f"Similarity: {score:.4f}")
        print(f"Content:\n{chunk['text']}")

    print("=====================================\n")

    hits = debug_hits[:TOP_K]

    MAX_CONTEXT_CHARS = 18000

    context_parts = []

    for chunk, score in hits:
        context_parts.append(
            f"""
[Source: {chunk['name']}]
[Category: {chunk['doc_type']}]
[Chunk: {chunk['chunk_index']}]
[Relevance Score: {score:.4f}]

{chunk['text']}
"""
        )

    context = "\n\n".join(context_parts)
    context = context[:MAX_CONTEXT_CHARS]

    prompt = f"""You are Korea Study's helpful education assistant.

Answer in the same language as the user's question.

Use only the supplied context when making factual claims.
Do not invent information that is not supported by the context.
If the context is insufficient, clearly state that you do not have enough information.

Provide clear, accurate and concise answers.

CONTEXT:
{context or '(No knowledge-base chunks found.)'}

USER QUESTION:
{message}
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=700
    )

    answer_text = (
        response.choices[0].message.content
        or "I could not generate an answer."
    )

    if hits:
        unique_sources = list(dict.fromkeys(
            chunk["name"] for chunk, _ in hits
        ))

        sources = (
            "\n\n**Nguồn tham khảo:** "
            + ", ".join(unique_sources)
        )

        answer_text += sources

    return answer_text


# =========================================================
# 7. GRADIO UI
# =========================================================

css = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto;
}

#title {
    text-align: center;
    margin-bottom: 0.5rem;
}

#subtitle {
    text-align: center;
    opacity: 0.75;
}
"""

with gr.Blocks(
    css=css,
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        "# 🎓 Korea Study AI Assistant",
        elem_id="title"
    )

    gr.Markdown(
        "Ask about schools, employees, services and Korean study visas.",
        elem_id="subtitle"
    )

    gr.ChatInterface(
        fn=answer,
        title="Chat with your study assistant",
        examples=[
            "What services does Korea Study provide?",
            "Compare D-2 and D-4 visas.",
            "Tell me about KAIST."
        ]
    )


# =========================================================
# 8. LAUNCH
# =========================================================

if __name__ == "__main__":
    print("\n========== DENSE RAG CONFIGURATION ==========")
    print(f"Knowledge base: {KB}")
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")
    print(f"Top K: {TOP_K}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Groq model: {MODEL}")
    print("=============================================\n")

    demo.launch()
