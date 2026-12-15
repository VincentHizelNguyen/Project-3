"""Streamlit dashboard for the RAG V2 benchmark results.

Reads CSV outputs from evaluation/results/rag_v2. It never runs retrieval or
calls the LLM; run the benchmark script separately to refresh the data.
"""
from pathlib import Path
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "evaluation" / "results" / "rag_v2"
CONFIGS = [
    ("dense", "original", "Dense · KB gốc"),
    ("hybrid", "original", "Hybrid · KB gốc"),
    ("dense", "updated", "Dense · KB cập nhật"),
    ("hybrid", "updated", "Hybrid · KB cập nhật"),
]
METRICS = {
    "exact_match_rate": "Exact Match",
    "token_f1": "Token F1",
    "rouge_l": "ROUGE-L F1",
    "bert_score_f1": "BERTScore F1",
    "context_precision": "Context Precision (LLM judge)",
    "context_recall": "Context Recall (LLM judge)",
    "faithfulness": "Faithfulness (LLM judge)",
    "answer_relevancy": "Answer Relevancy (LLM judge)",
    "retrieval_seconds_avg": "Thời gian truy xuất (giây)",
    "generation_seconds_avg": "Thời gian sinh câu trả lời (giây)",
    "total_seconds_avg": "Tổng thời gian (giây)",
}


def read_csv(path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_results():
    summary = read_csv(RESULTS_DIR / "summary.csv")
    detail_frames = []
    for method, kb, label in CONFIGS:
        path = RESULTS_DIR / f"{method}_{kb}.csv"
        frame = read_csv(path)
        if not frame.empty:
            frame["config"] = label
            detail_frames.append(frame)
    details = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()

    # Rebuild summary from detail files if the final summary has not been written yet.
    if summary.empty and not details.empty:
        summary = (
            details.groupby(["kb", "method"], as_index=False)
            .agg(
                questions=("question", "count"),
                exact_match_rate=("exact_match", "mean"),
                token_f1=("token_f1", "mean"),
                rouge_l=("rouge_l", "mean"),
                bert_score_f1=("bert_score_f1", "mean"),
                context_precision=("context_precision", "mean"),
                context_recall=("context_recall", "mean"),
                faithfulness=("faithfulness", "mean"),
                answer_relevancy=("answer_relevancy", "mean"),
                retrieval_seconds_avg=("retrieval_seconds", "mean"),
                generation_seconds_avg=("generation_seconds", "mean"),
                total_seconds_avg=("total_seconds", "mean"),
            )
        )
    if not summary.empty:
        summary["config"] = summary.apply(
            lambda r: f"{'Dense' if r['method'] == 'dense' else 'Hybrid'} · "
                      f"{'KB gốc' if r['kb'] == 'original' else 'KB cập nhật'}",
            axis=1,
        )
    return summary, details


st.set_page_config(page_title="Korea Study · RAG V2 Dashboard", page_icon="📊", layout="wide")
st.title("DASHBOARD ĐÁNH GIÁ CHATBOT KOREA STUDY")
st.caption(
    "Trực quan kết quả benchmark RAG V2: so sánh Dense và Hybrid trên KB gốc "
    "và KB cập nhật. Dashboard chỉ đọc kết quả CSV đã lưu, không gọi Groq."
)

summary, details = load_results()

with st.sidebar:
    st.header("Dữ liệu benchmark")
    st.code(str(RESULTS_DIR), language="text")
    if st.button("Làm mới dữ liệu", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("Chạy benchmark riêng để tạo/cập nhật các file CSV.")

if summary.empty:
    st.warning("Chưa tìm thấy kết quả benchmark.")
    st.markdown(
        "Hãy chạy benchmark trước bằng lệnh:\n\n"
        "`python -m evaluation.run_rag_v2_benchmark --limit 3`"
    )
    st.info("Kết quả sẽ được lưu tại evaluation/results/rag_v2/.")
    st.stop()

summary = summary.copy()
for col in METRICS:
    if col in summary.columns:
        summary[col] = pd.to_numeric(summary[col], errors="coerce")

total_questions = int(summary["questions"].max()) if "questions" in summary else 0
completed_configs = len(summary)
c1, c2, c3 = st.columns(3)
c1.metric("Số cấu hình có kết quả", f"{completed_configs}/4")
c2.metric("Số câu hỏi mỗi cấu hình", total_questions)
c3.metric("Tổng lượt đánh giá", int(summary["questions"].sum()) if "questions" in summary else 0)

st.subheader("1. Tổng quan bốn cấu hình")
display_cols = ["config", "questions"] + [c for c in METRICS if c in summary.columns]
pretty = summary[display_cols].rename(
    columns={"config": "Cấu hình", "questions": "Số câu hỏi", **METRICS}
)
for metric in ("Exact Match", "Token F1"):
    if metric in pretty:
        pretty[metric] = pretty[metric].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
for metric in ("Thời gian truy xuất (giây)", "Thời gian sinh câu trả lời (giây)", "Tổng thời gian (giây)"):
    if metric in pretty:
        pretty[metric] = pretty[metric].map(lambda x: f"{x:.2f}" if pd.notna(x) else "—")
st.dataframe(pretty, use_container_width=True, hide_index=True)

st.subheader("2. So sánh chất lượng câu trả lời")
quality_groups = [
    ("2.1. So sánh với đáp án tham chiếu",
     ("exact_match_rate", "token_f1", "rouge_l", "bert_score_f1")),
    ("2.2. Chất lượng RAG (LLM judge)",
     ("context_precision", "context_recall", "faithfulness", "answer_relevancy")),
]
for heading, candidates in quality_groups:
    available = [m for m in candidates if m in summary.columns]
    if available:
        st.markdown(f"**{heading}**")
        quality = summary.set_index("config")[available].rename(columns=METRICS)
        st.bar_chart(quality, y=list(quality.columns), use_container_width=True)
st.caption(
    "Nhóm đầu so sánh câu trả lời với đáp án tham chiếu. Nhóm LLM judge là điểm đánh giá tự động, "
    "không phải đánh giá thủ công hay RAGAS chính thức. Giá trị thiếu được để trống."
)

st.subheader("3. So sánh tốc độ")
latency_metrics = [m for m in ("retrieval_seconds_avg", "generation_seconds_avg", "total_seconds_avg") if m in summary.columns]
if latency_metrics:
    latency = summary.set_index("config")[latency_metrics].rename(
        columns={
            "retrieval_seconds_avg": "Truy xuất",
            "generation_seconds_avg": "Sinh câu trả lời",
            "total_seconds_avg": "Tổng",
        }
    )
    st.bar_chart(latency, y=list(latency.columns), use_container_width=True)

st.subheader("4. Tác động của việc cập nhật Knowledge Base")
for method, method_label in (("dense", "Dense"), ("hybrid", "Hybrid")):
    pair = summary[summary["method"] == method].set_index("kb")
    if {"original", "updated"}.issubset(pair.index):
        st.markdown(f"**{method_label}: KB cập nhật so với KB gốc**")
        cols = st.columns(3)
        for col, metric, label, percent in (
            (cols[0], "token_f1", "Chênh lệch Token F1", True),
            (cols[1], "exact_match_rate", "Chênh lệch Exact Match", True),
            (cols[2], "total_seconds_avg", "Chênh lệch tổng thời gian", False),
        ):
            if metric in pair.columns:
                delta = pair.loc["updated", metric] - pair.loc["original", metric]
                col.metric(label, f"{delta:+.3f}" if not percent else f"{delta:+.1%}")

if not details.empty:
    st.subheader("5. Tra cứu kết quả từng câu hỏi")
    configs = ["Tất cả"] + sorted(details["config"].dropna().unique().tolist())
    selected_config = st.selectbox("Lọc theo cấu hình", configs)
    view = details.copy()
    if selected_config != "Tất cả":
        view = view[view["config"] == selected_config]
    search = st.text_input("Tìm nội dung câu hỏi")
    if search:
        view = view[view["question"].astype(str).str.contains(search, case=False, na=False)]
    if "id" in view:
        ids = view["id"].dropna().astype(str).unique().tolist()
        selected_id = st.selectbox("Chọn mã câu hỏi để xem chi tiết", ["Tất cả"] + ids)
        if selected_id != "Tất cả":
            view = view[view["id"].astype(str) == selected_id]
    cols = [c for c in (
        "id", "config", "question", "exact_match", "token_f1", "rouge_l",
        "bert_score_f1", "context_precision", "context_recall", "faithfulness",
        "answer_relevancy", "retrieval_seconds", "generation_seconds",
        "evaluation_error",
    ) if c in view.columns]
    st.dataframe(view[cols], use_container_width=True, hide_index=True)
    if len(view) == 1:
        row = view.iloc[0]
        st.markdown("**Câu hỏi**")
        st.write(row.get("question", ""))
        left, right = st.columns(2)
        with left:
            st.markdown("**Câu trả lời chuẩn**")
            st.write(row.get("reference_answer", ""))
        with right:
            st.markdown("**Chatbot trả lời**")
            st.write(row.get("generated_answer", ""))
        st.markdown("**Nguồn truy xuất**")
        try:
            sources = json.loads(row.get("retrieved_sources", "[]"))
        except (TypeError, ValueError):
            sources = []
        st.write(sources or "Không có thông tin nguồn trong file kết quả.")

st.caption("Lưu ý: dashboard phản ánh đúng các CSV hiện có. Cấu hình nào chưa chạy xong sẽ không xuất hiện đủ dữ liệu; không tự điền hoặc nội suy kết quả còn thiếu.")
