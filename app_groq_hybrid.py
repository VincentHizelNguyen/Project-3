
"""Korea Study RAG assistant with Chunk-level Hybrid Retrieval.

Pipeline:
Markdown -> Markdown-aware chunking -> Chunk embeddings + BM25
         -> Dense/BM25 retrieval -> Weighted RRF -> Groq LLM
"""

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

# Select Knowledge Base
KB_DIR_ORIGINAL = os.getenv(
    "KB_DIR_ORIGINAL", "knowledge-base"
)

KB_DIR_UPDATED = os.getenv(
    "KB_DIR_UPDATED", "knowledge-base - update"
)

ACTIVE_KB = os.getenv("ACTIVE_KB", "original").strip().lower()

if ACTIVE_KB == "original":
    KB = ROOT / KB_DIR_ORIGINAL

elif ACTIVE_KB == "updated":
    KB = ROOT / KB_DIR_UPDATED

else:
    raise ValueError(
        "ACTIVE_KB must be 'original' or 'updated'"
    )

print(f"Active KB: {ACTIVE_KB}")
print(f"Knowledge Base: {KB}")

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "4"))
RETRIEVAL_CANDIDATES = int(
    os.getenv("RETRIEVAL_CANDIDATES", "20")
)

DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.5"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.5"))
RRF_K = int(os.getenv("RRF_K", "60"))

# Context
MAX_CONTEXT_CHARS = int(
    os.getenv("MAX_CONTEXT_CHARS", "12000")
)

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError(
        "Missing GROQ_API_KEY. Add it to your .env file."
    )

if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be positive.")

if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        "CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE."
    )

if TOP_K <= 0 or RETRIEVAL_CANDIDATES <= 0:
    raise ValueError("TOP_K and RETRIEVAL_CANDIDATES must be positive.")

if RRF_K <= 0:
    raise ValueError("RRF_K must be positive.")

if DENSE_WEIGHT < 0 or BM25_WEIGHT < 0:
    raise ValueError("Retrieval weights cannot be negative.")

weight_sum = DENSE_WEIGHT + BM25_WEIGHT

if weight_sum == 0:
    raise ValueError("Dense and BM25 weights cannot both be zero.")

# Normalize weights
DENSE_WEIGHT /= weight_sum
BM25_WEIGHT /= weight_sum

client = Groq(api_key=os.environ["GROQ_API_KEY"])

print("=" * 60)
print("KOREA STUDY - CHUNK LEVEL HYBRID RAG")
print("=" * 60)
print(f"Knowledge Base: {KB}")
print(f"LLM: {MODEL}")
print(f"Chunk size: {CHUNK_SIZE}")
print(f"Chunk overlap: {CHUNK_OVERLAP}")
print(f"TOP_K: {TOP_K}")
print(f"Retrieval candidates: {RETRIEVAL_CANDIDATES}")
print(f"Dense weight: {DENSE_WEIGHT}")
print(f"BM25 weight: {BM25_WEIGHT}")
print(f"RRF K: {RRF_K}")


# =========================================================
# 2. DOCUMENT LOADING
# =========================================================

def load_documents():
    """Load all Markdown files from the knowledge base."""

    if not KB.exists():
        raise FileNotFoundError(
            f"Knowledge Base not found: {KB}"
        )

    docs = []

    for path in sorted(KB.rglob("*.md")):
        text = path.read_text(
            encoding="utf-8",
            errors="ignore"
        ).strip()

        if not text:
            continue

        relative_path = path.relative_to(KB).as_posix()

        docs.append({
            "name": path.stem,
            "path": relative_path,
            "text": text
        })

    return docs


documents = load_documents()

if not documents:
    raise RuntimeError(
        f"No Markdown documents found in {KB}"
    )

print(f"Loaded {len(documents)} Markdown documents.")


# =========================================================
# 3. MARKDOWN-AWARE CHUNKING
# =========================================================

def extract_sections(document):
    """
    Split Markdown into sections using heading levels.

    Each section retains its heading hierarchy.
    """

    lines = document["text"].splitlines()

    heading_stack = []
    current_lines = []
    sections = []

    def save_section():
        body = "\n".join(current_lines).strip()

        if body:
            sections.append({
                "section": " > ".join(heading_stack) or "General",
                "text": body
            })

    for line in lines:
        heading_match = re.match(
            r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$",
            line
        )

        if heading_match:
            save_section()
            current_lines.clear()

            level = len(heading_match.group(1))
            heading = heading_match.group(2).strip()

            heading_stack = heading_stack[:level - 1]
            heading_stack.append(heading)

        else:
            current_lines.append(line)

    save_section()

    return sections


def split_oversized_text(text, max_size):
    """
    Split a long paragraph while trying to preserve
    sentence and word boundaries.
    """

    text = text.strip()

    if len(text) <= max_size:
        return [text]

    pieces = []
    start = 0

    while start < len(text):
        end = min(start + max_size, len(text))

        if end < len(text):
            # Prefer a nearby sentence or paragraph boundary.
            search_start = start + int(max_size * 0.65)

            boundary = max(
                text.rfind("\n", search_start, end),
                text.rfind(". ", search_start, end),
                text.rfind("? ", search_start, end),
                text.rfind("! ", search_start, end),
                text.rfind("; ", search_start, end),
                text.rfind(" ", search_start, end)
            )

            if boundary > start:
                end = boundary + 1

        piece = text[start:end].strip()

        if piece:
            pieces.append(piece)

        if end >= len(text):
            break

        start = end

    return pieces


def get_overlap_text(text, overlap):
    """Get a word-boundary-aware suffix for the next chunk."""

    if overlap <= 0:
        return ""

    if len(text) <= overlap:
        return text

    result = text[-overlap:]

    # Avoid starting the overlap in the middle of a word.
    first_space = result.find(" ")

    if first_space != -1 and first_space < 30:
        result = result[first_space + 1:]

    return result.strip()


def chunk_section(section_text):
    """
    Create chunks from paragraphs.

    Small paragraphs are grouped together.
    Long paragraphs are split into smaller pieces.
    """

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", section_text)
        if p.strip()
    ]

    units = []

    for paragraph in paragraphs:
        units.extend(
            split_oversized_text(paragraph, CHUNK_SIZE)
        )

    chunks = []
    current = ""

    for unit in units:
        candidate = (
            current + "\n\n" + unit
            if current else unit
        )

        if len(candidate) <= CHUNK_SIZE:
            current = candidate
            continue

        if current:
            chunks.append(current)

        overlap_text = get_overlap_text(
            current,
            CHUNK_OVERLAP
        )

        current = (
            overlap_text + "\n\n" + unit
            if overlap_text else unit
        )

        # Safety: handle a unit that is still too large.
        if len(current) > CHUNK_SIZE:
            sub_chunks = split_oversized_text(
                current,
                CHUNK_SIZE
            )

            chunks.extend(sub_chunks[:-1])
            current = sub_chunks[-1]

    if current.strip():
        chunks.append(current.strip())

    return chunks


def make_chunk_id(source, index):
    """Generate a stable ID from the source path and chunk index."""

    source_name = Path(source).with_suffix("").as_posix()

    slug = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        source_name
    ).strip("_").lower()

    return f"{slug}_{index:03d}"


def build_chunks(docs):
    """Convert Markdown documents into indexed chunks."""

    all_chunks = []

    for doc in docs:
        sections = extract_sections(doc)
        document_chunk_index = 0

        for section in sections:
            body_chunks = chunk_section(section["text"])

            for body in body_chunks:
                document_chunk_index += 1

                section_name = section["section"]

                # Keep heading information in the actual
                # text sent to both retrievers and the LLM.
                chunk_text = (
                    f"Document: {doc['name']}\n"
                    f"Section: {section_name}\n\n"
                    f"{body}"
                )

                all_chunks.append({
                    "chunk_id": make_chunk_id(
                        doc["path"],
                        document_chunk_index
                    ),
                    "name": doc["name"],
                    "source": doc["path"],
                    "section": section_name,
                    "text": chunk_text
                })

    return all_chunks


print("\nCreating chunks...")

chunks = build_chunks(documents)

if not chunks:
    raise RuntimeError("Chunking produced no chunks.")

print(f"Created {len(chunks)} chunks.")

print("\nSample chunks:")

for chunk in chunks[:3]:
    print(
        f"- {chunk['chunk_id']} | "
        f"{chunk['source']} | "
        f"{len(chunk['text'])} characters"
    )


# =========================================================
# 4. EMBEDDING INDEX - ONE VECTOR PER CHUNK
# =========================================================

print("\nLoading embedding model...")

embedder = SentenceTransformer(EMBEDDING_MODEL)

print("Creating embeddings for chunks...")

embeddings = embedder.encode(
    [chunk["text"] for chunk in chunks],
    normalize_embeddings=True,
    show_progress_bar=True,
    batch_size=32,
    convert_to_numpy=True
)

embeddings = np.asarray(
    embeddings,
    dtype=np.float32
)

print(f"Embedding matrix shape: {embeddings.shape}")


# =========================================================
# 5. BM25 INDEX - ONE ENTRY PER CHUNK
# =========================================================

def tokenize(text):
    """
    Unicode-aware tokenization for Vietnamese, Korean and English.

    Keeps accented characters and numbers.
    """

    return re.findall(
        r"[^\W_]+",
        text.lower(),
        flags=re.UNICODE
    )


print("\nCreating BM25 index...")

tokenized_chunks = [
    tokenize(chunk["text"])
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_chunks)

print("BM25 index ready.")


# =========================================================
# 6. DENSE RETRIEVAL
# =========================================================

def dense_retrieve(query, limit=None):
    """Retrieve the highest-scoring chunks using cosine similarity."""

    if limit is None:
        limit = RETRIEVAL_CANDIDATES

    query_embedding = embedder.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )[0]

    scores = embeddings @ query_embedding

    limit = min(limit, len(chunks))

    indexes = np.argsort(-scores)[:limit]

    return [
        {
            "index": int(index),
            "score": float(scores[index])
        }
        for index in indexes
    ]


# =========================================================
# 7. BM25 RETRIEVAL
# =========================================================

def bm25_retrieve(query, limit=None):
    """Retrieve the highest-scoring chunks using BM25."""

    if limit is None:
        limit = RETRIEVAL_CANDIDATES

    tokens = tokenize(query)

    if not tokens:
        return []

    scores = bm25.get_scores(tokens)

    limit = min(limit, len(chunks))

    indexes = np.argsort(-scores)[:limit]

    return [
        {
            "index": int(index),
            "score": float(scores[index])
        }
        for index in indexes
        if scores[index] > 0
    ]


# =========================================================
# 8. HYBRID RETRIEVAL - WEIGHTED RRF
# =========================================================

def hybrid_retrieve(query):
    """
    Combine Dense and BM25 rankings using
    Weighted Reciprocal Rank Fusion.

    RRF score:
        weight / (RRF_K + rank)
    """

    dense_results = dense_retrieve(
        query,
        RETRIEVAL_CANDIDATES
    )

    bm25_results = bm25_retrieve(
        query,
        RETRIEVAL_CANDIDATES
    )

    fused_scores = {}
    dense_scores = {}
    bm25_scores = {}

    # Dense contribution
    for rank, result in enumerate(
        dense_results,
        start=1
    ):
        index = result["index"]

        dense_scores[index] = result["score"]

        fused_scores[index] = (
            fused_scores.get(index, 0.0)
            + DENSE_WEIGHT / (RRF_K + rank)
        )

    # BM25 contribution
    for rank, result in enumerate(
        bm25_results,
        start=1
    ):
        index = result["index"]

        bm25_scores[index] = result["score"]

        fused_scores[index] = (
            fused_scores.get(index, 0.0)
            + BM25_WEIGHT / (RRF_K + rank)
        )

    ranked_indexes = sorted(
        fused_scores,
        key=lambda index: fused_scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indexes[:TOP_K]:
        results.append({
            "chunk": chunks[index],
            "score": float(fused_scores[index]),
            "dense_score": dense_scores.get(index),
            "bm25_score": bm25_scores.get(index)
        })

    return results


# =========================================================
# 9. CONTEXT BUILDING
# =========================================================

def build_context(hits):
    """Build a context from retrieved chunks within a character budget."""

    context_parts = []
    used_chars = 0

    for hit in hits:
        chunk = hit["chunk"]

        part = (
            f"[Chunk ID: {chunk['chunk_id']}]\n"
            f"[Source: {chunk['source']}]\n"
            f"[Section: {chunk['section']}]\n"
            f"{chunk['text']}"
        )

        remaining = MAX_CONTEXT_CHARS - used_chars

        if remaining <= 0:
            break

        if len(part) > remaining:
            if remaining < 200:
                break

            part = part[:remaining]

        context_parts.append(part)
        used_chars += len(part)

    return "\n\n---\n\n".join(context_parts)


# =========================================================
# 10. ANSWER GENERATION
# =========================================================

def answer(message, history):
    """Retrieve relevant chunks and generate an answer with Groq."""

    message = (message or "").strip()

    if not message:
        return "Please enter a question."

    hits = hybrid_retrieve(message)

    context = build_context(hits)

    prompt = f"""You are Korea Study's helpful education assistant.

Your task is to answer questions about studying in South Korea.

LANGUAGE:
- Answer in the same language as the user's question.
- Use clear, natural and helpful language.

GROUNDING RULES:
1. Use only the supplied knowledge-base context for factual claims.
2. Do not invent names, fees, dates, percentages, phone numbers,
   email addresses or visa requirements.
3. If the context contains an exact number or value, preserve it accurately.
4. If the context is insufficient, clearly say that the information
   is not available in the provided knowledge base.
5. Do not confuse information from different sections or sources.
6. Prefer specific information over vague general statements.
7. Do not claim that a policy is current unless the context establishes it.
8. Do not expose internal retrieval scores or technical details.

CONTEXT:
{context if context else "(No relevant chunks found.)"}

USER QUESTION:
{message}

ANSWER:
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1,
        max_tokens=700,
    )

    answer_text = (
        response.choices[0].message.content
        or "I could not generate an answer."
    )

    if hits:
        source_lines = []

        for hit in hits:
            chunk = hit["chunk"]

            source_lines.append(
                f"- `{chunk['chunk_id']}` "
                f"({chunk['source']})"
            )

        answer_text += (
            "\n\n**Nguồn tham khảo:**\n"
            + "\n".join(source_lines)
        )

    return answer_text


# =========================================================
# 11. GRADIO INTERFACE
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
            "Tell me about KAIST.",
            "What is the group Korean class fee?"
        ]
    )


if __name__ == "__main__":
    print("\nStarting Gradio application...")

    demo.launch()
