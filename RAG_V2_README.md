# RAG V2 — Four-way benchmark

V2 is an independent benchmark and chat application. It does not replace or
modify `app_groq_dense.py` or `app_groq_hybrid.py`.

## Experimental matrix

| Retrieval | Original KB | Updated KB |
|---|---|---|
| Dense | Dense + original | Dense + updated |
| Hybrid | Hybrid + original | Hybrid + updated |

The two KBs are loaded from the repository's existing folders:
- `knowledge-base/`
- `knowledge-base - update/`

Each KB has a separate Chroma collection (`korea-study-v2-original` and
`korea-study-v2-updated`). Dense and Hybrid share that KB's chunks and vectors.
Both methods use the same multilingual embedding model, chunking configuration,
candidate limit, cross-encoder reranker, Groq model and grounded answer prompt.
The only retrieval difference is candidate ranking: vector similarity for Dense,
versus vector + BM25 + weighted RRF for Hybrid.

## Setup (PowerShell)

```powershell
python -m venv .venv-rag312
.\.venv-rag312\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-rag.txt
Copy-Item .env.rag.example .env
notepad .env
```

Set `GROQ_API_KEY` in the local `.env`. Never commit the real key.

## Run the V2 chat app

```powershell
python app_rag.py
```

Choose Original/Updated KB and Dense/Hybrid retrieval in the interface.
The first run builds separate Chroma indexes and may download the reranker.
Persistent index files are stored under `.chroma/`.

## Run the four-way benchmark

The existing workbook `bo_200_cau_hoi_va_tra_loi_du_hoc_Han_Quoc.xlsx`
is used as the question/reference-answer dataset.

Start with a small run:
```powershell
python -m evaluation.run_rag_v2_benchmark --limit 3
```

Run all questions (four configurations, up to 800 Groq generations):
```powershell
python -m evaluation.run_rag_v2_benchmark --limit 0
```

CSV files and `summary.csv` are written under
`evaluation/results/rag_v2/`. Check API quota/cost before the full run.

## Metrics and limitations

The workbook contains reference answers but does not provide gold relevant-source
labels. The benchmark therefore reports Exact Match, token F1, retrieval latency,
generation latency and total latency. Exact Match/token F1 are lexical metrics,
not a reliable standalone measure of semantic correctness. Recall@K, MRR and
nDCG@K require a manually curated question-to-relevant-source judgment file;
they are intentionally not fabricated from answer text.

## Existing V1 applications

`app_groq_dense.py` and `app_groq_hybrid.py` remain unchanged. V2 is a
separate experimental application and benchmark.
