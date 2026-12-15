# Korea Study AI Assistant — RAG V2

A Retrieval-Augmented Generation (RAG) chatbot and benchmark for Korean study-abroad consultation. V2 is developed separately from the existing V1 applications and compares retrieval strategies across the original and updated knowledge bases.

The project evaluates four configurations:

- **Dense + Original KB** — semantic retrieval over the original knowledge base.
- **Hybrid + Original KB** — dense and BM25 retrieval combined with weighted Reciprocal Rank Fusion.
- **Dense + Updated KB** — semantic retrieval over the updated knowledge base.
- **Hybrid + Updated KB** — hybrid retrieval over the updated knowledge base.

All four configurations use the same chunking settings, multilingual embedding model, reranker, generation model, prompt, and evaluation questions. The original and updated knowledge bases use separate Chroma collections to prevent cross-contamination.

## Features

- Vietnamese, English, and Korean study-abroad question answering.
- Independent V2 Gradio chatbot; V1 applications remain available and unchanged.
- Original and updated knowledge-base selection.
- Dense and Hybrid retrieval selection.
- Separate vector indexes for original and updated knowledge bases.
- Shared chunking, embedding, reranking, and generation settings for fair comparison.
- Resumable four-configuration benchmark with incremental CSV checkpoints.
- Streamlit dashboard for comparing answer quality and latency.

## Project structure

```text
Project-3/
├── app_groq_dense.py                  # Existing V1 Dense chatbot
├── app_groq_hybrid.py                 # Existing V1 Hybrid chatbot
├── app_rag.py                         # V2 Gradio chatbot
├── app_rag_dashboard.py               # V2 evaluation dashboard
├── requirements.txt                   # Existing V1 dependencies
├── requirements-rag.txt               # V2 dependencies
├── .env.example
├── .env.rag.example                   # Local-only environment file (git-ignored)
├── bo_200_cau_hoi_va_tra_loi_du_hoc_Han_Quoc.xlsx
├── knowledge-base/                    # Original knowledge base
├── knowledge-base - update/            # Updated knowledge base
├── rag/
│   ├── config.py
│   ├── ingestion.py
│   ├── chunking.py
│   ├── vector_store.py
│   ├── retrieval.py
│   └── generation.py
└── evaluation/
    ├── run_rag_v2_benchmark.py
    ├── rag_v2_quality_metrics.py
    └── results/
        └── rag_v2/                     # CSV results and summary
```

## Requirements

- Python 3.10 or newer (the project has been tested with Python 3.12).
- A Groq API key.
- Internet access for Groq API calls and first-time model downloads.
- Sufficient disk space for embedding/reranker models and Chroma indexes.

## Installation

### 1. Clone the repository and switch to the V2 branch

```powershell
git clone https://github.com/VincentHizelNguyen/Project-3.git
cd Project-3
git switch feature/rag-architecture-v2
```

### 2. Create and activate a virtual environment

```powershell
py -3.12 -m venv .venv-rag312
.\.venv-rag312\Scripts\Activate.ps1
```

If PowerShell blocks script execution, allow locally created scripts for the current Windows user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements-rag.txt
```

### 4. Configure environment variables

The project already uses `.env.rag.example`. Open the existing file in the project root:

```powershell
notepad .env.rag.example
```

Keep the existing configuration settings. Check that the file contains the variables below, and replace only `your_groq_api_key_here` with your own Groq API key if it is still a placeholder:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
ACTIVE_KB_DIR=knowledge-base
CHROMA_PERSIST_DIR=.chroma
CHROMA_COLLECTION=korea-study
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
CHUNK_SIZE=900
CHUNK_OVERLAP=120
RETRIEVAL_CANDIDATES=20
TOP_K=5
RERANK_TOP_K=4
DENSE_WEIGHT=0.5
BM25_WEIGHT=0.5
RRF_K=60
MAX_CONTEXT_CHARS=14000
```

Do not create a second environment file. V2 loads the existing `.env.rag.example` through `rag/config.py`. Keep your real API key private and never commit it. GitHub Actions receives `GROQ_API_KEY` separately from the repository Actions secret.

## Run the chatbot

Run from the project root after activating the V2 virtual environment:

```powershell
python app_rag.py
```

Choose the knowledge-base version (Original or Updated) and retrieval method (Dense or Hybrid) in the interface. The first run may download models and build the Chroma indexes. Persistent index files are stored locally under the configured Chroma directory.

The Streamlit evaluation dashboard can be launched with:

```powershell
streamlit run app_rag_dashboard.py
```

## Evaluation

### Four-way experimental matrix

| Configuration | Retrieval method | Knowledge base |
|---|---|---|
| Dense Original | Dense | Original |
| Hybrid Original | Hybrid (Dense + BM25 + weighted RRF) | Original |
| Dense Updated | Dense | Updated |
| Hybrid Updated | Hybrid (Dense + BM25 + weighted RRF) | Updated |

The workbook `bo_200_cau_hoi_va_tra_loi_du_hoc_Han_Quoc.xlsx` is the evaluation dataset only. It supplies the questions and reference answers; it is not ingested into either knowledge base. The expected worksheet is `Q&A Du học Hàn Quốc`, with columns `Thứ tự`, `Câu hỏi`, and `Câu trả lời`.

### Run in small batches

The benchmark defaults to 10 questions per batch. Each question is evaluated against all four configurations. A full batch can make up to 40 Groq answer-generation calls plus up to 40 additional LLM-judge calls for quality scoring. BERTScore is calculated locally.

Run the first batch:

```powershell
python -m evaluation.run_rag_v2_benchmark
```

Run subsequent batches:

```powershell
python -m evaluation.run_rag_v2_benchmark --start 11 --limit 10
python -m evaluation.run_rag_v2_benchmark --start 21 --limit 10
python -m evaluation.run_rag_v2_benchmark --start 31 --limit 10
```

Continue by increasing `--start` by 10 until all 200 questions have been processed. To run a different range, use `--start` for the 1-based starting row and `--limit` for the number of questions.

### Resume after interruption

Successful answer rows are checkpointed to CSV after each question. If an LLM-judge call fails, the generated answer is still saved; its evaluator error is recorded in `evaluation_error` and its judge scores remain blank. If answer generation or another critical benchmark step fails, resolve the issue and rerun the same command. Previously completed question IDs are skipped, and unfinished questions are retried. Batching makes progress easier to manage but does not increase the Groq account's token quota. On GitHub Actions, checkpoint persistence between separate workflow runs depends on successful cache restoration and saving; verify the cache steps in the Actions logs rather than assuming persistence is guaranteed.

Results are saved under `evaluation/results/rag_v2/`:

- `dense_original.csv`
- `hybrid_original.csv`
- `dense_updated.csv`
- `hybrid_updated.csv`
- `summary.csv`

### Metrics and limitations

The four-way benchmark reports answer-quality, RAG-quality, and performance metrics for every configuration.

**Reference-answer metrics**

| Metric | What it measures | Important limitation |
|---|---|---|
| Exact Match | Whether the normalized generated answer exactly matches the reference answer | Very strict; valid answers with different wording receive no credit |
| Token F1 | Token-level overlap between the generated answer and reference answer | Lexical overlap does not guarantee semantic correctness |
| ROUGE-L F1 | Longest-common-subsequence overlap between generated and reference answers | Sensitive to wording and answer length |
| BERTScore F1 | Contextual semantic similarity between generated and reference answers, using multilingual XLM-RoBERTa | Similarity is not the same as factual correctness |

**RAG-quality metrics (LLM-as-a-judge)**

| Metric | What the evaluator assesses |
|---|---|
| Context Precision | Whether the retrieved contexts are useful for answering the question |
| Context Recall | Whether the retrieved contexts contain the information needed to answer the question |
| Faithfulness | Whether factual claims in the generated answer are supported by the retrieved contexts |
| Answer Relevancy | Whether the generated answer directly addresses the question |

These four scores are rubric-based estimates produced by the configured Groq LLM evaluator. They are **LLM-judge scores, not human judgments and not official RAGAS scores**. They may contain evaluator bias or mistakes, so inspect a sample of questions, retrieved contexts, and generated answers before drawing conclusions. If an evaluator call fails, the answer row is still saved and the error is recorded in `evaluation_error`; the affected metric values remain empty.

**Performance metrics**

- Retrieval latency: time spent retrieving and reranking contexts.
- Generation latency: time spent generating the answer.
- Total latency: elapsed time for the question's retrieval, generation, and answer-metric evaluation.

The workbook does not contain gold relevant-source labels. Therefore, **Recall@K, MRR, and nDCG@K are excluded from the main four-way benchmark summary**. They require a separately curated set of relevant source documents for each question; calculating them without those labels would produce misleading results. The repository may retain helper code for these metrics, but they are not reported as benchmark results.

**API usage and interpretation**

Each question/configuration normally requires one Groq call to generate an answer and one additional Groq call for the LLM quality evaluator. A batch of 10 questions across four configurations can therefore require up to approximately 80 Groq calls, excluding retries or other application calls. BERTScore runs locally and may require a first-time model download.

Do not use any single metric as proof that one configuration is better. Compare all four configurations on the same questions, examine the metric averages together, and manually review representative successes and failures.

## Notes

- V2 is a separate implementation and evaluation track. Do not remove or replace `app_groq_dense.py` or `app_groq_hybrid.py`.
- Original and updated knowledge bases are indexed separately.
- `.env.rag.example` is a local-only file and is git-ignored. Never commit or upload it or any real API key.
- Full evaluation of 200 questions across four configurations can require up to 800 Groq generation calls. Check model limits and account usage before running large batches.
- University admissions, tuition, visa rules, fees, and immigration requirements may change. Verify important decisions with official sources.
