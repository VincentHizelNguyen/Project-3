"""Streamlit dashboard for RAG V2 benchmark results.

Reads only evaluation/results/rag_v2/*.csv. It does not run retrieval or call an LLM.
"""
from pathlib import Path
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "evaluation" / "results" / "rag_v2"
CONFIGS = [
    ("dense", "original", "Dense · Original"),
    ("hybrid", "original", "Hybrid · Original"),
    ("dense", "updated", "Dense · Updated"),
    ("hybrid", "updated", "Hybrid · Updated"),
]
LABELS = {
    ("dense", "original"): "Dense · Original",
    ("hybrid", "original"): "Hybrid · Original",
    ("dense", "updated"): "Dense · Updated",
    ("hybrid", "updated"): "Hybrid · Updated",
}
QUALITY_METRICS = {
    "token_f1": ("Token F1", "Điểm trùng khớp token giữa câu trả lời chatbot và đáp án tham chiếu."),
    "rouge_l": ("ROUGE-L F1", "Mức độ tương đồng chuỗi dựa trên dãy con chung dài nhất."),
    "bert_score_f1": ("BERTScore F1", "Mức độ tương đồng ngữ nghĩa giữa câu trả lời và đáp án tham chiếu."),
    "context_precision": ("Context Precision", "Mức độ các đoạn context được truy xuất có liên quan đến câu hỏi."),
    "context_recall": ("Context Recall", "Mức độ context truy xuất bao phủ thông tin cần thiết để trả lời."),
    "faithfulness": ("Faithfulness", "Mức độ câu trả lời bám vào nội dung context được truy xuất."),
    "answer_relevancy": ("Answer Relevancy", "Mức độ câu trả lời tập trung đúng vào câu hỏi."),
}
TIME_METRICS = {
    "retrieval_seconds_avg": "Retrieval latency (giây)",
    "generation_seconds_avg": "Generation latency (giây)",
    "total_seconds_avg": "Total latency (giây)",
}


def read_csv(path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def load_results():
    frames = []
    for method, kb, label in CONFIGS:
        frame = read_csv(RESULTS_DIR / f"{method}_{kb}.csv")
        if not frame.empty:
            frame["method"] = method
            frame["kb"] = kb
            frame["config"] = label
            frames.append(frame)
    details = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    summary = read_csv(RESULTS_DIR / "summary.csv")
    if summary.empty and not details.empty:
        numeric = list(QUALITY_METRICS) + [
            "retrieval_seconds", "generation_seconds", "total_seconds"
        ]
        for col in numeric:
            if col in details:
                details[col] = pd.to_numeric(details[col], errors="coerce")
        aggregations = {"questions": ("id", "nunique")}
        for metric in QUALITY_METRICS:
            if metric in details:
                aggregations[metric] = (metric, "mean")
        for metric in ("retrieval_seconds", "generation_seconds", "total_seconds"):
            if metric in details:
                aggregations[f"{metric}_avg"] = (metric, "mean")
        summary = details.groupby(["kb", "method"], as_index=False).agg(**aggregations)

    if not summary.empty:
        summary["config"] = summary.apply(
            lambda r: LABELS.get((r.get("method"), r.get("kb")), "Unknown"), axis=1
        )
        for col in list(QUALITY_METRICS) + list(TIME_METRICS):
            if col in summary:
                summary[col] = pd.to_numeric(summary[col], errors="coerce")
    return summary, details


def metric_insight(summary, metric, label, is_time=False):
    if metric not in summary or summary[metric].notna().sum() == 0:
        return "Chưa có đủ dữ liệu để đưa ra nhận xét."
    values = summary[["config", metric]].dropna().sort_values(metric, ascending=is_time)
    if values.empty:
        return "Chưa có đủ dữ liệu để đưa ra nhận xét."
    best = values.iloc[0]
    worst = values.iloc[-1]
    if len(values) == 1:
        return f"Mới có dữ liệu ở {best['config']}; cần đủ bốn cấu hình để so sánh."
    if is_time:
        diff = float(worst[metric] - best[metric])
        return (
            f"{best['config']} có thời gian thấp nhất ({best[metric]:.2f}s); "
            f"{worst['config']} cao nhất ({worst[metric]:.2f}s), chênh {diff:.2f}s. "
            "Latency tổng có thể chịu ảnh hưởng bởi quota/retry API; không nên quy toàn bộ "
            "chênh lệch cho cấu trúc Knowledge Base."
        )
    return (
        f"{best['config']} đạt điểm cao nhất ({best[metric]:.3f}); "
        f"{worst['config']} thấp nhất ({worst[metric]:.3f}). "
        f"Đây là so sánh theo bộ Q&A tham chiếu hiện tại, không phải kết luận tuyệt đối "
        f"về độ đúng của Knowledge Base Updated."
    )


def render_bar_chart(data, metric, title, help_text, is_time=False):
    chart_data = data[["config", metric]].dropna().set_index("config")
    if chart_data.empty:
        st.info(f"Chưa có dữ liệu cho {title}.")
        return
    st.markdown(f"**{title}**")
    st.caption(help_text)
    st.bar_chart(chart_data, y=metric, x_label="Cấu hình", y_label="Giây" if is_time else "Điểm", height=260)
    st.caption("**Insight:** " + metric_insight(data, metric, title, is_time=is_time))


st.set_page_config(
    page_title="Korea Study · RAG V2 Dashboard",
    page_icon="📊",
    layout="wide",
)
st.title("RAG V2 · Dashboard đánh giá Knowledge Base")
st.caption(
    "So sánh Dense/Hybrid trên Knowledge Base Original và Updated. "
    "Dashboard đọc CSV benchmark đã lưu, không gọi Groq và không chạy lại đánh giá."
)

summary, details = load_results()
with st.sidebar:
    st.header("Nguồn dữ liệu")
    st.code(str(RESULTS_DIR), language="text")
    st.caption("CSV: dense_original, hybrid_original, dense_updated, hybrid_updated, summary.")
    if st.button("Làm mới dữ liệu", use_container_width=True):
        st.rerun()

if summary.empty:
    st.warning("Chưa tìm thấy dữ liệu RAG V2 trong evaluation/results/rag_v2/.")
    st.info("Chạy benchmark RAG V2 trước để tạo các file CSV.")
    st.stop()

summary = summary.copy()
summary["questions"] = pd.to_numeric(summary.get("questions"), errors="coerce")
completed = int(summary["questions"].min()) if "questions" in summary else 0
k1, k2, k3 = st.columns(3)
k1.metric("Cấu hình có dữ liệu", f"{len(summary)}/4")
k2.metric("Số câu hoàn tất/cấu hình", str(completed))
k3.metric("Tổng lượt đánh giá", str(int(summary["questions"].sum())) if "questions" in summary else "—")

st.subheader("1. Bảng tổng quan")
columns = ["config", "questions"] + [m for m in QUALITY_METRICS if m in summary]
columns += [m for m in TIME_METRICS if m in summary]
table = summary[columns].rename(columns={
    "config": "Cấu hình", "questions": "Số câu",
    **{k: v[0] for k, v in QUALITY_METRICS.items()},
    **TIME_METRICS,
})
st.dataframe(table, use_container_width=True, hide_index=True)

st.subheader("2. Chất lượng câu trả lời")
st.markdown(
    "Mỗi biểu đồ dùng **cột đứng**, đặt bốn cấu hình cạnh nhau để so sánh trực tiếp. "
    "Điểm càng cao thường càng tốt."
)
quality_available = [m for m in QUALITY_METRICS if m in summary]
for start in range(0, len(quality_available), 2):
    pair = quality_available[start:start + 2]
    chart_cols = st.columns(2)
    for col, metric in zip(chart_cols, pair):
        with col:
            label, help_text = QUALITY_METRICS[metric]
            render_bar_chart(summary, metric, label, help_text)

st.subheader("3. Thời gian xử lý")
st.caption("Các biểu đồ latency dùng giây; cột thấp hơn là nhanh hơn.")
time_available = [m for m in TIME_METRICS if m in summary]
time_cols = st.columns(len(time_available) or 1)
for col, metric in zip(time_cols, time_available):
    with col:
        render_bar_chart(summary, metric, TIME_METRICS[metric],
                         "Thời gian trung bình trên các câu đã được đánh giá.",
                         is_time=True)

st.subheader("4. Tác động của việc cập nhật Knowledge Base")
st.warning(
    "**Giới hạn quan trọng của benchmark:** Bộ 200 câu Q&A và đáp án tham chiếu được xây dựng "
    "từ Knowledge Base Original. Vì vậy, phép so sánh hiện tại có lợi thế tham chiếu cho Original. "
    "Khi Updated bổ sung/sửa thông tin, câu trả lời đúng theo dữ liệu mới có thể khác đáp án cũ "
    "và bị Token F1/ROUGE-L/BERTScore đánh giá thấp. Do đó, điểm số Updated giảm không đủ để "
    "kết luận Knowledge Base Updated kém chính xác hơn."
)
st.markdown(
    "**Cách diễn giải phù hợp:** kết quả hiện tại đo mức độ khớp với bộ Q&A gốc và chất lượng "
    "retrieval/context theo bộ câu hỏi đó. Muốn kết luận Updated cải thiện độ đúng của thông tin "
    "mới, cần bổ sung bộ Q&A/reference được rà soát hoặc tạo độc lập từ Updated, đặc biệt cho "
    "các nội dung thay đổi, mới thêm và bị loại bỏ."
)

for method, method_label in (("dense", "Dense"), ("hybrid", "Hybrid")):
    pair = summary[summary["method"] == method].set_index("kb")
    if {"original", "updated"}.issubset(pair.index):
        st.markdown(f"**{method_label}: Updated so với Original**")
        a, b, c = st.columns(3)
        for col, metric, title in (
            (a, "token_f1", "Chênh lệch Token F1"),
            (b, "faithfulness", "Chênh lệch Faithfulness"),
            (c, "total_seconds_avg", "Chênh lệch total latency"),
        ):
            if metric in pair and pd.notna(pair.loc["updated", metric]) and pd.notna(pair.loc["original", metric]):
                delta = float(pair.loc["updated", metric] - pair.loc["original", metric])
                col.metric(title, f"{delta:+.3f}" if metric != "total_seconds_avg" else f"{delta:+.2f}s")

st.subheader("5. Tra cứu từng câu hỏi và câu trả lời chatbot")
if details.empty:
    st.info("Chưa có dữ liệu chi tiết để tra cứu.")
else:
    searchable = details.copy()
    searchable["id_text"] = searchable["id"].astype(str)
    question_ids = searchable["id_text"].dropna().unique().tolist()
    selected_id = st.selectbox("Chọn mã câu hỏi", question_ids)
    question_rows = searchable[searchable["id_text"] == selected_id].copy()
    if not question_rows.empty:
        question = question_rows["question"].dropna().astype(str)
        st.markdown("**Câu hỏi**")
        st.info(question.iloc[0] if not question.empty else "Không có câu hỏi.")
        reference = question_rows["reference_answer"].dropna().astype(str)
        st.markdown("**Đáp án tham chiếu (được xây dựng từ Original)**")
        st.write(reference.iloc[0] if not reference.empty else "Không có đáp án tham chiếu.")

        st.markdown("**So sánh câu trả lời chatbot theo cả bốn cấu hình**")
        for _, row in question_rows.sort_values(["kb", "method"]).iterrows():
            with st.expander(f"{row.get('config', 'Cấu hình')} · Token F1: {row.get('token_f1', float('nan')):.3f}", expanded=True):
                st.markdown("**Chatbot trả lời**")
                answer = row.get("generated_answer")
                st.write(str(answer) if pd.notna(answer) and str(answer).strip() else "Không có câu trả lời.")
                m1, m2, m3, m4 = st.columns(4)
                for col, metric, label in (
                    (m1, "token_f1", "Token F1"),
                    (m2, "faithfulness", "Faithfulness"),
                    (m3, "answer_relevancy", "Answer Relevancy"),
                    (m4, "total_seconds", "Total (s)"),
                ):
                    value = row.get(metric)
                    col.metric(label, f"{float(value):.3f}" if pd.notna(value) else "—")
                with st.expander("Context và nguồn được truy xuất"):
                    try:
                        contexts = json.loads(row.get("retrieved_contexts", "[]") or "[]")
                    except (TypeError, ValueError):
                        contexts = []
                    try:
                        sources = json.loads(row.get("retrieved_sources", "[]") or "[]")
                    except (TypeError, ValueError):
                        sources = []
                    st.markdown("**Nguồn**")
                    st.write(sources or "Không có dữ liệu nguồn.")
                    st.markdown("**Retrieved contexts**")
                    if contexts:
                        for index, context in enumerate(contexts, 1):
                            st.markdown(f"Context {index}")
                            st.write(context)
                    else:
                        st.write("Không có context lưu trong CSV.")

st.caption(
    "Lưu ý: các metric tự động chỉ là tín hiệu đánh giá; cần đọc câu trả lời, context và "
    "đối chiếu thông tin cập nhật trước khi kết luận về độ chính xác thực tế."
)
