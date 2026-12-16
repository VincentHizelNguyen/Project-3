# RAG V2 benchmark on Airflow

## What it does

- DAG ID: `rag_v2_benchmark`.
- Runs the existing benchmark script in 20 sequential batches of 10 workbook rows.
- Each batch preserves the script's existing configuration order: Original Dense, Original Hybrid, Updated Dense, Updated Hybrid.
- The benchmark script's CSV completion checks remain the source of truth. Re-running a batch skips fully completed question/configuration rows.
- After a successful batch, Airflow commits and pushes `evaluation/results/rag_v2/` to `feature/rag-architecture-v2`.
- If all configured Groq keys are quota-limited (exit code 75), the task fails intentionally and Airflow retries the same batch after one hour. The worker slot is released while waiting. The next batch cannot start until the current batch succeeds.
- Retries are deliberately high (1,000) so the DAG can wait through repeated daily quota exhaustion. Stop the DAG manually if you want to cancel it.

Airflow does not increase Groq quotas. If the provider's daily quota has not reset, the batch will keep retrying hourly.

## Deployment requirements

This repository only contains the DAG; it does not provision an Airflow server. You need an always-on Airflow installation (VM/VPS, server, or managed Airflow) with:

1. Airflow 2.6+ or Airflow 3.x with the compatible Python operator API.
2. This full repository checked out on the Airflow worker at the same path as the DAG's parent directory. The `dags/` directory must be in Airflow's DAG search path. For Celery/Kubernetes executors, mount the same persistent checkout and results directory on every worker that can execute these tasks.
3. Python 3.12 and the project's RAG dependencies installed from `requirements-rag.txt`.
4. The benchmark workbook and both knowledge-base directories present in the checkout.
5. A worker environment variable named `GROQ_API_KEY` containing the multiline keys (one key per line). Do not put API keys in the DAG, repository, or logs.
6. Git push access for the Airflow worker to branch `feature/rag-architecture-v2` (SSH deploy key or a narrowly scoped token configured in the worker's Git credential helper). Do not hard-code credentials in the DAG.

## Start it

1. Deploy the repository checkout and install its RAG requirements in the Airflow worker environment.
2. Configure `GROQ_API_KEY` and Git push credentials securely on the worker.
3. Make sure the Airflow DAGs folder includes this repository's `dags/` directory.
4. In the Airflow UI, unpause `rag_v2_benchmark` and trigger it once.
5. Monitor task retries and the CSV files in `evaluation/results/rag_v2/` on the feature branch.

Do not run a second DAG run concurrently. The DAG limits active runs to one, and tasks are chained sequentially.
