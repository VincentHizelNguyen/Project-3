# Korea Study AI Assistant

A Retrieval-Augmented Generation (RAG) chatbot for Korean study-abroad consultation. The system answers questions about universities, study programs, consulting services, staff, and student visa information using a Markdown knowledge base.

The project implements and compares two retrieval approaches:

- **Dense Retrieval** — retrieves relevant knowledge-base chunks using multilingual sentence embeddings and cosine similarity.
- **Hybrid Retrieval** — combines dense semantic retrieval with BM25 keyword retrieval using Weighted Reciprocal Rank Fusion (RRF).

Both approaches use a Groq-hosted language model to generate grounded answers and a Gradio interface for interactive use.

## Features

- Multilingual question answering for Vietnamese, English, and Korean content.
- Markdown knowledge-base ingestion and chunk-level retrieval.
- Dense retrieval using `paraphrase-multilingual-MiniLM-L12-v2`.
- Hybrid retrieval using Dense + BM25 with configurable RRF weights.
- Original and updated knowledge-base versions for experimentation.
- Source information displayed with generated answers.
- Four-configuration evaluation: Dense/Hybrid × Original/Updated knowledge base.
- Evaluation metrics including Exact Match, Token F1, retrieval time, generation time, and token usage.

## Project structure

```text
Project-3/
├── app_groq_dense.py                 # Dense RAG chatbot
├── app_groq_hybrid.py                # Hybrid RAG chatbot
├── app_sample.py                     # Sample application
├── requirements.txt
├── .env.example
├── .gitignore
├── bo_200_cau_hoi_va_tra_loi_du_hoc_Han_Quoc.xlsx
├── bo 30 cau hoi update kb.xlsx       # Additional updated-KB question set
├── knowledge-base/                   # Original knowledge base
│   ├── company/
│   ├── employees/
│   ├── schools/
│   └── visas/
├── knowledge-base - update/          # Updated knowledge base
│   ├── company/
│   ├── employees/
│   ├── schools/
│   └── visas/
└── evaluation/
    ├── run_evaluation.py
    ├── run_4way_evaluation.py         # Dense/Hybrid × Original/Updated
    ├── analyze_results.py
    ├── results/                       # CSV evaluation outputs
    ├── charts/                        # Generated charts
    └── reports/                       # Evaluation reports
```

## Requirements

- Python 3.10 or newer
- A Groq API key
- Internet access for the language-model API and the first download of the embedding model

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/VincentHizelNguyen/Project-3.git
cd Project-3
```

### 2. Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, you can allow locally created scripts for the current Windows user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install groq langchain-text-splitters rank-bm25 pandas openpyxl
```

The additional packages are used by the current Groq-based applications and evaluation scripts.

### 4. Configure environment variables

Copy the example file and edit the local `.env` file:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set your own Groq API key in `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
TOP_K=4

# Hybrid retrieval settings
ACTIVE_KB=original
KB_VERSION=original
CHUNK_SIZE=800
CHUNK_OVERLAP=100
RETRIEVAL_CANDIDATES=20
DENSE_WEIGHT=0.5
BM25_WEIGHT=0.5
RRF_K=60
MAX_CONTEXT_CHARS=12000
```

Keep the real `.env` file private. It is excluded from Git; only the placeholder configuration in `.env.example` should be committed.

## Run the chatbot

Run commands from the project root after activating the virtual environment.

### Dense RAG

```powershell
$env:KB_VERSION = "original"
python app_groq_dense.py
```

To use the updated knowledge base:

```powershell
$env:KB_VERSION = "updated"
python app_groq_dense.py
```

### Hybrid RAG

```powershell
$env:ACTIVE_KB = "original"
python app_groq_hybrid.py
```

To use the updated knowledge base:

```powershell
$env:ACTIVE_KB = "updated"
python app_groq_hybrid.py
```

After the application starts, open the local Gradio URL printed in the terminal (usually `http://127.0.0.1:7860`).

## Evaluation

The four-way evaluation compares:

| Configuration | Retrieval method | Knowledge base |
|---|---|---|
| Dense Original | Dense | Original |
| Hybrid Original | Hybrid (Dense + BM25 + Weighted RRF) | Original |
| Dense Updated | Dense | Updated |
| Hybrid Updated | Hybrid (Dense + BM25 + Weighted RRF) | Updated |

The evaluation script reads the 200-question workbook `bo_200_cau_hoi_va_tra_loi_du_hoc_Han_Quoc.xlsx` from the project root. It expects the worksheet `Q&A Du học Hàn Quốc` with the columns `Thứ tự`, `Câu hỏi`, and `Câu trả lời`.

Run a small test first:

```powershell
python evaluation/run_4way_evaluation.py --limit 5
```

Run the full dataset:

```powershell
python evaluation/run_4way_evaluation.py --limit 0
```

The script supports resuming by default. Completed successful rows are reused if the process is interrupted. To disable resume:

```powershell
python evaluation/run_4way_evaluation.py --limit 0 --no-resume
```

Results are saved separately under `evaluation/results/`:

- `dense_original_results.csv`
- `hybrid_original_results.csv`
- `dense_updated_results.csv`
- `hybrid_updated_results.csv`

Check the `error` column in each result file before interpreting evaluation metrics. Use the analysis script to summarize results and generate visualizations:

```powershell
python evaluation/analyze_results.py
```

## Notes

- The first run may take longer because the multilingual embedding model must be downloaded and loaded.
- Full evaluation makes many language-model API calls. Check your Groq rate limits and usage before running the entire dataset.
- The original and updated knowledge bases are separate experimental data versions. Select the intended version explicitly when launching each chatbot.
- The knowledge base is intended for educational and demonstration purposes. University admissions, tuition, visa rules, fees, and immigration requirements may change; verify important decisions with official sources.
