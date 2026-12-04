
"""Korea Study RAG assistant with Hybrid Retrieval (Dense + BM25 + RRF)."""

from pathlib import Path
import os
import re
import numpy as np
import gradio as gr

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# =========================================================
# 1. CONFIGURATION
# =========================================================

load_dotenv()

ROOT = Path(__file__).resolve().parent
KB = ROOT / os.getenv("KB_DIR", "knowledge-base")

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TOP_K = int(os.getenv("TOP_K", "2"))

DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.5"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.5"))
RRF_K = int(os.getenv("RRF_K", "60"))

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("Missing GROQ_API_KEY. Add it to your .env file.")

if DENSE_WEIGHT < 0 or BM25_WEIGHT < 0 or DENSE_WEIGHT + BM25_WEIGHT == 0:
    raise ValueError("Retrieval weights must be non-negative and not both zero.")

client = Groq(api_key=os.environ["GROQ_API_KEY"])

print(f"Knowledge Base: {KB}")
print(f"LLM: {MODEL}")
print(f"TOP_K: {TOP_K}")
print("Loading embedding model...")

embedder = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# =========================================================
# 2. DOCUMENT LOADING
# =========================================================

def load_documents():
    docs = []

    if not KB.exists():
        raise FileNotFoundError(f"Knowledge Base not found: {KB}")

    for path in sorted(KB.rglob("*.md")):
        text = path.read_text(
            encoding="utf-8",
            errors="ignore"
        ).strip()

        if text:
            docs.append({
                "name": path.stem,
                "path": str(path.relative_to(ROOT)),
                "text": text
            })

    return docs


documents = load_documents()

if not documents:
    raise RuntimeError(f"No Markdown documents found in {KB}")

print(f"Loaded {len(documents)} documents.")

# =========================================================
# 3. DENSE RETRIEVAL
# =========================================================

print("Creating dense embeddings...")

embeddings = embedder.encode(
    [doc["text"] for doc in documents],
    normalize_embeddings=True,
    show_progress_bar=True
)

def dense_retrieve(query):
    query_embedding = embedder.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = embeddings @ query_embedding
    indexes = np.argsort(scores)[::-1]

    return [
        (int(index), float(scores[index]))
        for index in indexes
    ]


# =========================================================
# 4. BM25 KEYWORD RETRIEVAL
# =========================================================

def tokenize(text):
    """Normalize and tokenize Vietnamese/Korean/English text."""
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


print("Creating BM25 index...")

tokenized_documents = [
    tokenize(doc["text"])
    for doc in documents
]

bm25 = BM25Okapi(tokenized_documents)


def bm25_retrieve(query):
    tokens = tokenize(query)
    scores = bm25.get_scores(tokens)

    indexes = np.argsort(scores)[::-1]

    return [
        (int(index), float(scores[index]))
        for index in indexes
        if scores[index] > 0
    ]


# =========================================================
# 5. HYBRID RETRIEVAL - RECIPROCAL RANK FUSION
# =========================================================

def hybrid_retrieve(query):
    dense_results = dense_retrieve(query)
    bm25_results = bm25_retrieve(query)

    fused_scores = {}

    # Dense ranking
    for rank, (index, score) in enumerate(dense_results, start=1):
        fused_scores[index] = (
            fused_scores.get(index, 0)
            + DENSE_WEIGHT / (RRF_K + rank)
        )

    # BM25 ranking
    for rank, (index, score) in enumerate(bm25_results, start=1):
        fused_scores[index] = (
            fused_scores.get(index, 0)
            + BM25_WEIGHT / (RRF_K + rank)
        )

    ranked_indexes = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    return [
        {
            "document": documents[index],
            "score": fused_scores[index]
        }
        for index in ranked_indexes[:TOP_K]
    ]


# =========================================================
# 6. ANSWER GENERATION
# =========================================================

def answer(message, history):
    hits = hybrid_retrieve(message)

    MAX_CONTEXT_CHARS = 18000

    context_parts = []

    for hit in hits:
        doc = hit["document"]

        context_parts.append(
            f"[{doc['name']}]\n{doc['text'][:6000]}"
        )

    context = "\n\n".join(context_parts)[:MAX_CONTEXT_CHARS]

    prompt = f"""You are Korea Study's helpful education assistant.
Answer in the user's language.

Use only the supplied context when making factual claims.
If the context is insufficient, say so clearly.
Do not invent information.

CONTEXT:
{context or '(No knowledge-base documents found.)'}

USER QUESTION:
{message}"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=700,
    )

    answer_text = (
        response.choices[0].message.content
        or "I could not generate an answer."
    )

    if hits:
        sources = ", ".join(
            hit["document"]["name"]
            for hit in hits
        )

        answer_text += (
            "\n\n**Nguồn tham khảo:** " + sources
        )

    return answer_text


# =========================================================
# 7. GRADIO INTERFACE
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

with gr.Blocks() as demo:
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


if __name__ == "__main__":
    demo.launch(
        css=css,
        theme=gr.themes.Soft()
    )
