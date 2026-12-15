# Modular RAG v2

New modular pipeline added alongside the original Dense and Hybrid apps. The original entry points remain unchanged.

## Architecture
- Ingestion: Markdown, PDF and DOCX with source/category/type metadata.
- Chunking: Markdown heading hierarchy, paragraph-aware splitting and overlap.
- Vector store: persistent ChromaDB using multilingual SentenceTransformer embeddings.
- Retrieval: dense Chroma search + BM25 + weighted Reciprocal Rank Fusion.
- Query rewriting: Groq rewrites follow-up questions using stored conversation history.
- Reranking: multilingual cross-encoder \`BAAI/bge-reranker-v2-m3\`.
- Generation: Groq with strict grounding and source attribution.
- Memory: SQLite per Gradio session.
- Evaluation: Recall@K, MRR and nDCG@K from manually labeled relevant source paths.

## Setup (PowerShell)
\`\`\`powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements-rag.txt
Copy-Item .env.rag.example .env
# Edit .env and set GROQ_API_KEY
python app_rag.py
\`\`\`

Set \`ACTIVE_KB_DIR\` to \`knowledge-base - update\` to use the updated corpus.
Chroma data is stored under \`.chroma/\`; do not commit it. The first run downloads embedding and reranker models.

## Retrieval evaluation
Create \`evaluation/retrieval_test.jsonl\` with human-labeled source paths:
\`\`\`json
{"question":"How much is the D-2 visa fee?","relevant_sources":["visas/d2.md"]}
\`\`\`
Use paths relative to the selected knowledge-base directory.
\`\`\`powershell
python -m evaluation.evaluate_retrieval --input evaluation/retrieval_test.jsonl --k 5
\`\`\`
Metrics are only meaningful when relevant source labels are curated. For answer correctness, separately label answer quality or use a reviewed LLM-as-judge protocol; lexical Exact Match/Token F1 alone is not sufficient.

## Notes
- Existing \`app_groq_dense.py\` and \`app_groq_hybrid.py\` are retained for comparison.
- BM25 tokenization is Unicode-aware but not a Vietnamese/Korean morphological tokenizer.
- The SQLite memory is local development storage; deploy with authenticated session IDs and retention controls before exposing publicly.
- Changing the embedding model requires rebuilding the Chroma collection with a new collection name or clearing the old local index.
