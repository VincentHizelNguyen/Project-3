"""Airflow orchestration for the resumable RAG V2 benchmark.

Deploy this repository checkout as the Airflow DAGs folder (or symlink its
dags/ directory into AIRFLOW_HOME/dags). The worker must have this checkout
and its evaluation dependencies available on a persistent/shared filesystem.
Set GROQ_API_KEY in the Airflow worker environment (one key per line).
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator

REPO_DIR = Path(__file__).resolve().parents[1]
MAX_QUESTIONS = 200
BATCH_SIZE = 10
RETRY_HOURS = 1


def _run_batch(start: int, limit: int) -> None:
    """Run one batch, then push its CSV checkpoint before task success."""
    if not (REPO_DIR / "evaluation" / "run_rag_v2_benchmark.py").is_file():
        raise AirflowException(
            f"Benchmark script not found under {REPO_DIR}; deploy the full repository."
        )
    if not os.environ.get("GROQ_API_KEY", "").strip():
        raise AirflowException(
            "GROQ_API_KEY is missing from the Airflow worker environment."
        )

    def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
        logging.info("Running: %s", " ".join(command))
        result = subprocess.run(command, cwd=REPO_DIR, check=False)
        if check and result.returncode != 0:
            raise AirflowException(
                f"Command failed ({result.returncode}): {' '.join(command)}"
            )
        return result

    # Each retry starts from the latest shared checkpoint committed by a prior
    # successful batch or worker attempt.
    run(["git", "pull", "--rebase", "origin", "feature/rag-architecture-v2"])

    result = run([
        sys.executable, "-m", "evaluation.run_rag_v2_benchmark",
        "--start", str(start), "--limit", str(limit),
    ], check=False)

    # Save and push partial CSV progress even when the script exits on quota.
    # This makes the checkpoint durable before Airflow schedules the retry.
    results_dir = "evaluation/results/rag_v2"
    run(["git", "add", results_dir])
    staged = subprocess.run(
        ["git", "diff", "--cached", "--quiet"], cwd=REPO_DIR, check=False
    )
    if staged.returncode == 1:
        run(["git", "config", "user.name", "Airflow RAG V2 benchmark"])
        run(["git", "config", "user.email", "airflow-rag-v2@users.noreply.github.com"])
        run(["git", "commit", "-m", f"Save RAG V2 benchmark checkpoint {start}-{start + limit - 1}"])
        run(["git", "push", "origin", "HEAD:feature/rag-architecture-v2"])
    elif staged.returncode != 0:
        raise AirflowException("Could not inspect staged benchmark checkpoint.")
    else:
        logging.info("No CSV changes to commit for batch %s-%s", start, start + limit - 1)

    # Exit 75 means every configured key is currently quota-limited. The
    # partial checkpoint is already pushed; retry this same batch in one hour.
    if result.returncode == 75:
        raise AirflowException(
            "All configured Groq keys are quota-limited. "
            "Checkpoint pushed; Airflow will retry this batch in one hour."
        )
    if result.returncode != 0:
        raise AirflowException(
            f"Benchmark exited with code {result.returncode}; batch will be retried."
        )


with DAG(
    dag_id="rag_v2_benchmark",
    description="Run 200 RAG V2 questions in four-config batches with hourly quota retries.",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "rag-v2",
        "depends_on_past": True,
        "retries": 1000,
        "retry_delay": timedelta(hours=RETRY_HOURS),
        "retry_exponential_backoff": False,
    },
    tags=["rag", "benchmark", "groq"],
) as dag:
    previous = None
    for batch_number, start in enumerate(range(1, MAX_QUESTIONS + 1, BATCH_SIZE), 1):
        limit = min(BATCH_SIZE, MAX_QUESTIONS - start + 1)
        task = PythonOperator(
            task_id=f"batch_{batch_number:02d}_q{start:03d}_{start + limit - 1:03d}",
            python_callable=_run_batch,
            op_kwargs={"start": start, "limit": limit},
            execution_timeout=timedelta(hours=6),
        )
        if previous:
            previous >> task
        previous = task
