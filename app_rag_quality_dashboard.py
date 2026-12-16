"""Quality-only dashboard for the RAG V2 benchmark.

Reads the four per-question CSV files. It deliberately excludes all latency fields.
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
LABELS = {(m, kb): label for m, kb, label in CONFIGS}
QUALITY = {
    "token_f1": ("Token F1", "Mức trùng khớp token với đáp án tham chiếu."),
    "rouge_l": ("ROUGE-L F1", "Mức trùng khớp chuỗi dựa trên dãy con chung dài nhất."),
    "bert_score_f1": ("BERTScore F1", "Mức tương đồng ngữ nghĩa với đáp án tham chiếu."),
    "context_precision": ("Context Precision", "Tỷ lệ context truy xuất có liên quan."),
    "context_recall": ("Context Recall", "Mức context truy xuất bao phủ thông tin cần để trả lời."),
    "faithfulness": ("Faithfulness", "Mức câu trả lời được hỗ trợ bởi context đã truy xuất."),
    "answer_relevancy": ("Answer Relevancy", "Mức câu trả lời tập trung đúng vào câu hỏi."),
}
ANSWER_METRICS = ["token_f1", "rouge_l", "bert_score_f1", "faithfulness", "answer_relevancy"]
RETRIEVAL_METRICS = ["context_precision", "context_recall"]


def read_csv(path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


@st.cache_data
def load_details():
    frames = []
    for method, kb, label in CONFIGS:
        frame = read_csv(RESULTS_DIR / f"{method}_{kb}.csv")
        if frame.empty:
            continue
        frame["method"], frame["kb"], frame["config"] = method, kb, label
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    for metric in QUALITY:
        if metric in data:
            data[metric] = pd.to_numeric(data[metric], errors="coerce")
    data["id_text"] = data["id"].astype(str)
    return data


def source_diagnostics(value):
    try:
        sources = json.loads(value) if isinstance(value, str) and value.strip() else []
    except (TypeError, ValueError):
        sources = []
    if not isinstance(sources, list):
        sources = []
    normalized = [str(x).strip() for x in sources if str(x).strip()]
    unique = len(set(normalized))
    total = len(normalized)
    return pd.Series({
        "source_slots": total,
        "unique_sources": unique,
        "repeated_source_slots": max(total - unique, 0),
        "unique_source_ratio": unique / total if total else float("nan"),
    })


def stats_table(data):
    rows = []
    for _, group in data.groupby("config", sort=False):
        label = group["config"].iloc[0]
        for metric, (metric_label, _) in QUALITY.items():
            values = group[metric].dropna() if metric in group else pd.Series(dtype=float)
            if values.empty:
                continue
            rows.append({
                "Cấu hình": label,
                "Metric": metric_label,
                "N": len(values),
                "Mean": values.mean(),
                "Median": values.median(),
                "Std": values.std(),
                "Q1": values.quantile(.25),
                "Q3": values.quantile(.75),
                "Min": values.min(),
                "Max": values.max(),
            })
    return pd.DataFrame(rows)


def paired_comparison(data, metric, left_filter, right_filter, left_name, right_name):
    left = data.loc[left_filter, ["id_text", metric]].rename(columns={metric: "left"})
    right = data.loc[right_filter, ["id_text", metric]].rename(columns={metric: "right"})
    paired = left.merge(right, on="id_text", how="inner").dropna()
    if paired.empty:
        return paired, {}
    delta = paired["right"] - paired["left"]
    return paired.assign(delta=delta), {
        f"{right_name} thắng": int((delta > 1e-12).sum()),
        f"{left_name} thắng": int((delta < -1e-12).sum()),
        "Hòa": int((delta.abs() <= 1e-12).sum()),
        "Delta mean (phải − trái)": delta.mean(),
        "Delta median": delta.median(),
    }


st.set_page_config(page_title="RAG V2 · Quality & Retrieval", page_icon="🔎", layout="wide")
st.title("RAG V2 · Phân tích chất lượng câu trả lời & Retrieval")
st.caption(
    "Dashboard độc lập, chỉ phân tích 7 metric chất lượng và dữ liệu retrieval theo từng câu. "
    "Không hiển thị hoặc sử dụng latency/thời gian xử lý."
)

data = load_details()
with st.sidebar:
    st.header("Dữ liệu benchmark")
    st.code(str(RESULTS_DIR), language="text")
    st.caption("Nguồn: 4 CSV chi tiết, mỗi cấu hình dự kiến có 50 câu hỏi.")
    if st.button("Làm mới dữ liệu", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

if data.empty:
    st.error("Không tìm thấy CSV chi tiết trong evaluation/results/rag_v2/.")
    st.stop()

st.subheader("1. Kiểm tra độ đầy đủ")
coverage = data.groupby("config").agg(
    rows=("id_text", "size"), unique_questions=("id_text", "nunique")
).reindex([label for _, _, label in CONFIGS])
c1, c2, c3 = st.columns(3)
c1.metric("Số cấu hình có dữ liệu", f"{data['config'].nunique()}/4")
c2.metric("Tổng lượt đánh giá", f"{len(data)}")
c3.metric("Số câu duy nhất lớn nhất", str(int(coverage["unique_questions"].max())))
st.dataframe(coverage.fillna(0).astype(int), use_container_width=True)
if (coverage["unique_questions"] < 50).any() or (coverage["rows"] != coverage["unique_questions"]).any():
    st.warning("Có cấu hình thiếu câu hoặc có ID lặp. Các phép so sánh ghép cặp chỉ dùng ID khớp giữa hai cấu hình.")

st.subheader("2. Tổng quan chất lượng")
available_metrics = [m for m in QUALITY if m in data and data[m].notna().any()]
selected_metric = st.selectbox(
    "Metric để so sánh bốn cấu hình",
    available_metrics,
    format_func=lambda m: QUALITY[m][0],
    key="overview_metric",
)
overview = data.groupby("config")[selected_metric].agg(["mean", "median", "std"]).reindex(
    [label for _, _, label in CONFIGS]
)
st.bar_chart(overview[["mean", "median"]], y_label="Điểm", height=300)
st.caption("Mean và median được đặt cạnh nhau để tránh một vài câu ngoại lệ chi phối cách đọc kết quả.")
st.dataframe(stats_table(data).round(4), use_container_width=True, hide_index=True)

st.subheader("3. So sánh từng câu: thắng / thua / hòa")
comparison_mode = st.radio(
    "Cặp cấu hình",
    ["Updated vs Original · Dense", "Updated vs Original · Hybrid", "Hybrid vs Dense · Original", "Hybrid vs Dense · Updated"],
    horizontal=True,
)
pair_specs = {
    "Updated vs Original · Dense": (("dense", "original"), ("dense", "updated")),
    "Updated vs Original · Hybrid": (("hybrid", "original"), ("hybrid", "updated")),
    "Hybrid vs Dense · Original": (("dense", "original"), ("hybrid", "original")),
    "Hybrid vs Dense · Updated": (("dense", "updated"), ("hybrid", "updated")),
}
left_key, right_key = pair_specs[comparison_mode]
left_filter = (data["method"] == left_key[0]) & (data["kb"] == left_key[1])
right_filter = (data["method"] == right_key[0]) & (data["kb"] == right_key[1])
left_label, right_label = LABELS[left_key], LABELS[right_key]
pair_metric = st.selectbox(
    "Metric so sánh theo từng câu",
    available_metrics,
    format_func=lambda m: QUALITY[m][0],
    key="paired_metric",
)
paired, paired_stats = paired_comparison(
    data, pair_metric, left_filter, right_filter, left_label, right_label
)
if paired_stats:
    win_cols = st.columns(3)
    for col, key in zip(win_cols, [f"{right_label} thắng", f"{left_label} thắng", "Hòa"]):
        col.metric(key, paired_stats[key])
    st.caption(
        f"Delta mean (phải − trái): {paired_stats['Delta mean (phải − trái)']:+.4f} · "
        f"Delta median: {paired_stats['Delta median']:+.4f} · "
        f"Số câu ghép cặp: {len(paired)}"
    )
    hist = pd.cut(paired["delta"], bins=10, duplicates="drop").value_counts(sort=False)
    hist.index = hist.index.astype(str)
    st.bar_chart(hist, y_label="Số câu", height=230)
    st.caption("Phân bố delta: giá trị dương nghĩa là cấu hình bên phải có điểm cao hơn.")
else:
    st.info("Không có ID khớp để so sánh cặp này.")

st.subheader("4. Khả năng Retrieval")
retrieval_summary = []
for (kb, method), group in data.groupby(["kb", "method"]):
    label = LABELS[(method, kb)]
    row = {"Cấu hình": label}
    for metric in RETRIEVAL_METRICS:
        values = group[metric].dropna()
        row[f"{QUALITY[metric][0]} · mean"] = values.mean() if not values.empty else float("nan")
        row[f"{QUALITY[metric][0]} · median"] = values.median() if not values.empty else float("nan")
        row[f"{QUALITY[metric][0]} < 0.5"] = int((values < .5).sum())
    retrieval_summary.append(row)
retrieval_table = pd.DataFrame(retrieval_summary).set_index("Cấu hình").reindex(
    [label for _, _, label in CONFIGS]
)
st.dataframe(retrieval_table.round(3), use_container_width=True)
retrieval_chart_metric = st.selectbox(
    "Metric retrieval để xem phân bố",
    RETRIEVAL_METRICS,
    format_func=lambda m: QUALITY[m][0],
)
retrieval_hist = {}
for _, _, label in CONFIGS:
    values = data.loc[data["config"] == label, retrieval_chart_metric].dropna()
    retrieval_hist[label] = pd.cut(values, bins=[-0.001, .2, .4, .6, .8, 1.001],
                                   labels=["0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]).value_counts(sort=False)
st.bar_chart(pd.DataFrame(retrieval_hist), y_label="Số câu", height=260)

st.markdown("**Chẩn đoán độ đa dạng nguồn được truy xuất**")
source_stats = data["retrieved_sources"].apply(source_diagnostics)
source_stats["config"] = data["config"]
source_stats = source_stats.groupby("config").agg(
    slots_mean=("source_slots", "mean"),
    unique_mean=("unique_sources", "mean"),
    duplicate_rows=("repeated_source_slots", lambda s: int((s > 0).sum())),
    unique_ratio_mean=("unique_source_ratio", "mean"),
).reindex([label for _, _, label in CONFIGS])
st.dataframe(source_stats.rename(columns={
    "slots_mean": "Số source slot TB", "unique_mean": "Số source duy nhất TB",
    "duplicate_rows": "Số câu có source lặp", "unique_ratio_mean": "Tỷ lệ source duy nhất TB",
}).round(3), use_container_width=True)
st.caption(
    "Source lặp là tín hiệu cần kiểm tra, không tự động đồng nghĩa retrieval kém: nhiều chunk "
    "liên quan có thể cùng thuộc một tài liệu. CSV hiện tại lưu đường dẫn nguồn, chưa lưu ID "
    "chunk hoặc nhãn relevance độc lập để kết luận chính xác mức trùng lặp."
)

st.subheader("5. Metric đồng thuận hay bất đồng?")
st.caption(
    "Tương quan Pearson giữa các metric trên 50 câu trong từng cấu hình. Đây là tương quan mô tả, "
    "không chứng minh quan hệ nhân quả; các metric có thể dùng tiêu chí chấm khác nhau."
)
corr_config = st.selectbox("Cấu hình xem tương quan", [label for _, _, label in CONFIGS])
corr_data = data.loc[data["config"] == corr_config, available_metrics].corr(method="pearson")
st.dataframe(corr_data.round(2), use_container_width=True)
st.caption(
    "Token F1 và ROUGE-L thường khá gần nhau vì cùng nhạy với mức trùng khớp văn bản. "
    "BERTScore bổ sung góc nhìn ngữ nghĩa; Context Recall/Precision phản ánh retrieval; "
    "Faithfulness và Answer Relevancy phản ánh những khía cạnh khác của câu trả lời."
)

st.subheader("6. Tìm câu hỏi cần xem xét")
filter_metric = st.selectbox(
    "Lọc các câu có điểm thấp theo metric",
    available_metrics,
    format_func=lambda m: QUALITY[m][0],
    key="low_metric",
)
threshold = st.slider("Ngưỡng điểm thấp", 0.0, 1.0, 0.5, 0.05)
config_filter = st.multiselect(
    "Cấu hình",
    [label for _, _, label in CONFIGS],
    default=[label for _, _, label in CONFIGS],
)
low = data[data["config"].isin(config_filter) & (data[filter_metric] < threshold)].copy()
display_cols = ["id_text", "config", "question", filter_metric, "context_precision", "context_recall", "faithfulness", "answer_relevancy"]
display_cols = [c for c in display_cols if c in low]
st.caption(f"Có {len(low)} lượt cấu hình dưới ngưỡng {threshold:.2f}.")
st.dataframe(low[display_cols].sort_values(filter_metric), use_container_width=True, hide_index=True)

st.subheader("7. Tra cứu chi tiết một câu hỏi")
ids = sorted(data["id_text"].dropna().unique(), key=lambda x: int(x) if x.isdigit() else x)
chosen_id = st.selectbox("Question ID", ids)
question_rows = data[data["id_text"] == chosen_id]
if not question_rows.empty:
    st.markdown("**Câu hỏi**")
    st.info(str(question_rows["question"].iloc[0]))
    st.markdown("**Đáp án tham chiếu (được xây dựng từ Original)**")
    refs = question_rows["reference_answer"].dropna()
    st.write(str(refs.iloc[0]) if not refs.empty else "Không có đáp án tham chiếu.")
    for _, row in question_rows.sort_values(["kb", "method"]).iterrows():
        with st.expander(f"{row['config']} · {QUALITY[selected_metric][0]}: {row[selected_metric]:.3f}", expanded=True):
            st.markdown("**Câu trả lời sinh ra**")
            st.write(row.get("generated_answer", "Không có dữ liệu"))
            score_cols = st.columns(4)
            for col, metric in zip(score_cols, ["token_f1", "bert_score_f1", "context_precision", "context_recall"]):
                value = row.get(metric)
                col.metric(QUALITY[metric][0], f"{float(value):.3f}" if pd.notna(value) else "—")
            st.markdown("**Faithfulness / Answer Relevancy**")
            st.write({
                "Faithfulness": row.get("faithfulness"),
                "Answer Relevancy": row.get("answer_relevancy"),
            })
            try:
                contexts = json.loads(row.get("retrieved_contexts", "[]") or "[]")
            except (TypeError, ValueError):
                contexts = []
            try:
                sources = json.loads(row.get("retrieved_sources", "[]") or "[]")
            except (TypeError, ValueError):
                sources = []
            st.markdown("**Nguồn truy xuất**")
            st.write(sources or "Không có dữ liệu nguồn.")
            st.markdown("**Retrieved contexts**")
            for i, context in enumerate(contexts, 1):
                st.markdown(f"Context {i}")
                st.write(context)

st.warning(
    "**Giới hạn đánh giá:** Bộ Q&A/reference được xây dựng từ Knowledge Base Original. "
    "Do đó, các metric so khớp đáp án có thể ưu ái Original và đánh giá thấp câu trả lời đúng "
    "theo thông tin mới trong Updated. Muốn kết luận Updated tốt hơn về nội dung mới/thay đổi, "
    "cần bộ reference độc lập hoặc được chuyên gia rà soát cho cả hai phiên bản."
)
st.caption(
    "Dashboard chỉ đọc dữ liệu benchmark đã lưu; không gọi LLM, không chạy lại retrieval "
    "và không đưa latency/thời gian vào bất kỳ phép phân tích nào."
)
