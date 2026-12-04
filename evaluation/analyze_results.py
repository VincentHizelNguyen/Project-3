
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = BASE_DIR / "charts"
REPORTS_DIR = BASE_DIR / "reports"

DENSE_FILE = RESULTS_DIR / "dense_results.csv"
HYBRID_FILE = RESULTS_DIR / "hybrid_results.csv"

CHARTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_results(path, method):
    if not path.exists():
        raise FileNotFoundError(f"Cannot find file: {path}")

    df = pd.read_csv(path)

    required = [
        "id", "question", "token_f1",
        "retrieval_time_seconds",
        "generation_time_seconds",
        "total_time_seconds",
        "exact_match"
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df["token_f1"] = pd.to_numeric(df["token_f1"], errors="coerce")

    for col in [
        "retrieval_time_seconds",
        "generation_time_seconds",
        "total_time_seconds",
        "prompt_tokens",
        "completion_tokens"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["method"] = method
    return df


dense = load_results(DENSE_FILE, "Dense")
hybrid = load_results(HYBRID_FILE, "Hybrid")

# Chỉ giữ các câu hỏi có kết quả hợp lệ ở cả hai phương pháp.
common_ids = set(dense["id"].dropna()) & set(hybrid["id"].dropna())

dense = dense[dense["id"].isin(common_ids)].copy()
hybrid = hybrid[hybrid["id"].isin(common_ids)].copy()

dense = dense.sort_values("id").reset_index(drop=True)
hybrid = hybrid.sort_values("id").reset_index(drop=True)

if dense.empty:
    raise ValueError("No common question IDs found between Dense and Hybrid.")

print(f"Number of comparable questions: {len(common_ids)}")


# ============================================================
# 3. METRICS
# ============================================================

def exact_match_rate(df):
    values = df["exact_match"].astype(str).str.strip().str.lower()
    valid = values.isin(["true", "1", "yes"])
    return valid.mean()


def tokenize(text):
    if pd.isna(text):
        return []
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)


def calculate_precision_recall(reference, prediction):
    ref_tokens = tokenize(reference)
    pred_tokens = tokenize(prediction)

    if not ref_tokens or not pred_tokens:
        return 0.0, 0.0

    ref_counts = {}
    pred_counts = {}

    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1

    for token in pred_tokens:
        pred_counts[token] = pred_counts.get(token, 0) + 1

    overlap = sum(
        min(count, pred_counts.get(token, 0))
        for token, count in ref_counts.items()
    )

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)

    return precision, recall


def calculate_summary(df):
    valid = df.dropna(subset=["token_f1"])

    precision_values = []
    recall_values = []

    if {"reference_answer", "generated_answer"}.issubset(df.columns):
        for _, row in valid.iterrows():
            p, r = calculate_precision_recall(
                row["reference_answer"],
                row["generated_answer"]
            )
            precision_values.append(p)
            recall_values.append(r)

    def average(column):
        if column not in valid.columns:
            return np.nan
        return valid[column].mean()

    return {
        "Method": df["method"].iloc[0],
        "Questions": len(df),
        "Exact Match Rate": exact_match_rate(valid),
        "Token F1": valid["token_f1"].mean(),
        "Precision": np.mean(precision_values) if precision_values else np.nan,
        "Recall": np.mean(recall_values) if recall_values else np.nan,
        "Retrieval Time (s)": average("retrieval_time_seconds"),
        "Generation Time (s)": average("generation_time_seconds"),
        "Total Time (s)": average("total_time_seconds"),
        "Prompt Tokens": average("prompt_tokens"),
        "Completion Tokens": average("completion_tokens"),
    }


summary = pd.DataFrame([
    calculate_summary(dense),
    calculate_summary(hybrid)
])

print("\n========== EVALUATION SUMMARY ==========")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


# ============================================================
# 4. SAVE COMPARISON TABLE
# ============================================================

summary.to_csv(
    RESULTS_DIR / "comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 5. CHART FUNCTIONS
# ============================================================

def save_bar_chart(metric, title, ylabel, filename):
    values = summary[metric].astype(float)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(summary["Method"], values, width=0.5)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        if pd.notna(value):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.4f}",
                ha="center",
                va="bottom"
            )

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / filename, dpi=200)
    plt.close()


# ============================================================
# 6. ACCURACY CHARTS
# ============================================================

save_bar_chart(
    "Token F1",
    "Dense vs Hybrid - Token F1",
    "Token F1 Score",
    "f1_comparison.png"
)

save_bar_chart(
    "Exact Match Rate",
    "Dense vs Hybrid - Exact Match Rate",
    "Exact Match Rate",
    "accuracy_comparison.png"
)

# Precision and Recall
fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(2)
width = 0.35

precision = summary["Precision"].astype(float).values
recall = summary["Recall"].astype(float).values

ax.bar(x - width / 2, precision, width, label="Precision")
ax.bar(x + width / 2, recall, width, label="Recall")

ax.set_xticks(x)
ax.set_xticklabels(summary["Method"])
ax.set_ylabel("Score")
ax.set_title("Precision vs Recall")
ax.legend()
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(CHARTS_DIR / "precision_recall.png", dpi=200)
plt.close()


# ============================================================
# 7. RETRIEVAL TIME
# ============================================================

save_bar_chart(
    "Retrieval Time (s)",
    "Dense vs Hybrid - Retrieval Time",
    "Seconds",
    "retrieval_comparison.png"
)


# ============================================================
# 8. GENERATION TIME
# ============================================================

save_bar_chart(
    "Generation Time (s)",
    "Dense vs Hybrid - Generation Time",
    "Seconds",
    "generation_comparison.png"
)


# ============================================================
# 9. PER-QUESTION F1
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(dense["id"], dense["token_f1"], marker="o", label="Dense")
ax.plot(hybrid["id"], hybrid["token_f1"], marker="s", label="Hybrid")

ax.set_title("Token F1 by Question")
ax.set_xlabel("Question ID")
ax.set_ylabel("Token F1")
ax.set_xticks(sorted(common_ids))
ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(CHARTS_DIR / "f1_per_question.png", dpi=200)
plt.close()


# ============================================================
# 10. PERFORMANCE DASHBOARD
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

dashboard_metrics = [
    ("Token F1", "Token F1"),
    ("Exact Match Rate", "Exact Match Rate"),
    ("Retrieval Time (s)", "Retrieval Time (seconds)"),
    ("Generation Time (s)", "Generation Time (seconds)")
]

for ax, (metric, title) in zip(axes.flatten(), dashboard_metrics):
    values = summary[metric].astype(float)
    bars = ax.bar(summary["Method"], values, width=0.5)

    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        if pd.notna(value):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom"
            )

fig.suptitle(
    "Korea Study RAG - Evaluation Dashboard",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(
    CHARTS_DIR / "performance_dashboard.png",
    dpi=200
)
plt.close()


# ============================================================
# 11. GENERATE REPORT
# ============================================================

report_path = REPORTS_DIR / "evaluation_report.md"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("# Korea Study RAG - Evaluation Report\n\n")
    f.write(f"- Number of comparable questions: {len(common_ids)}\n")
    f.write("- Retrieval methods: Dense and Hybrid\n")
    f.write("- Evaluation source: Existing CSV results\n")
    f.write("- No additional LLM API calls were made.\n\n")

    f.write("## Summary\n\n")
    f.write(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    f.write("\n\n## Charts\n\n")

    for filename in [
        "f1_comparison.png",
        "accuracy_comparison.png",
        "precision_recall.png",
        "retrieval_comparison.png",
        "generation_comparison.png",
        "f1_per_question.png",
        "performance_dashboard.png"
    ]:
        f.write(f"- `{filename}`\n")

    f.write(
        "\n## Interpretation Notes\n\n"
        "- Token F1 measures lexical overlap, not semantic correctness.\n"
        "- Precision and Recall are independently recalculated using "
        "the same simple word-token overlap approach.\n"
        "- Exact Match requires the generated answer to match the reference "
        "according to the evaluation script.\n"
        "- Only the available sample is evaluated; five questions are "
        "insufficient for a definitive performance conclusion.\n"
        "- Dense cosine similarity and Hybrid RRF scores are on different "
        "scales and should not be compared directly.\n"
    )


print("\n========== COMPLETED ==========")
print(f"Comparison CSV: {RESULTS_DIR / 'comparison.csv'}")
print(f"Charts folder: {CHARTS_DIR}")
print(f"Report: {report_path}")
print("\nNo Groq API calls were made.")
