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
├── .env.rag.example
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

Copy the example file and edit the local `.env` file:

```powershell
Copy-Item .env.rag.example .env
notepad .env
```

Set your own `GROQ_API_KEY` in `.env`. Never commit the real key. The example file contains placeholders only.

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

The benchmark defaults to 10 questions per batch. Each question is evaluated against all four configurations, so one batch can make up to 40 Groq generation calls.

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

Successful results are checkpointed to CSV after each question and retained across runs. If the process stops because of a quota, network, or API error, resolve the issue and rerun the same command. Previously completed question IDs are skipped, and unfinished questions are retried. Batching makes progress easier to manage but does not increase the Groq account's token quota.

Results are saved under `evaluation/results/rag_v2/`:

- `dense_original.csv`
- `hybrid_original.csv`
- `dense_updated.csv`
- `hybrid_updated.csv`
- `summary.csv`

### Metrics and limitations

The benchmark reports Exact Match, Token F1, retrieval latency, generation latency, and total latency. The workbook does not contain gold relevant-source labels, so Recall@K, MRR, and nDCG@K cannot be calculated honestly without a separately curated relevance-judgment dataset. Exact Match and Token F1 are lexical metrics and should not be treated as standalone measures of semantic correctness.

## Notes

- V2 is a separate implementation and evaluation track. Do not remove or replace `app_groq_dense.py` or `app_groq_hybrid.py`.
- Original and updated knowledge bases are indexed separately.
- Keep the real `.env` file private; do not upload API keys to GitHub.
- Full evaluation of 200 questions across four configurations can require up to 800 Groq generation calls. Check model limits and account usage before running large batches.
- University admissions, tuition, visa rules, fees, and immigration requirements may change. Verify important decisions with official sources.
