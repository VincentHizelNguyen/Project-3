"""Streamlit dashboard for RAG V2 benchmark results.

Reads only evaluation/results/rag_v2/*.csv. It does not run retrieval or call an LLM.
"""
from pathlib import Path
import re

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
REFERENCE_METRICS = {
    "token_f1": ("Token F1", "Tỷ lệ overlap token có xét precision/recall giữa câu trả lời sinh và đáp án tham chiếu."),
    "rouge_l": ("ROUGE-L F1", "Độ tương đồng dựa trên chuỗi con chung dài nhất; nhạy với cách diễn đạt và thứ tự từ."),
    "bert_score_f1": ("BERTScore F1", "Độ tương đồng ngữ nghĩa ở cấp token embedding; bổ sung góc nhìn ngữ nghĩa so với so khớp bề mặt."),
}
RAG_METRICS = {
    "context_precision": ("Context Precision", "Mức độ các context được truy xuất có liên quan/hữu ích; điểm cao cho thấy ít context không liên quan hơn."),
    "context_recall": ("Context Recall", "Mức độ context truy xuất bao phủ thông tin cần thiết theo reference; phụ thuộc chất lượng và tính cập nhật của reference."),
    "faithfulness": ("Faithfulness", "Mức độ các phát biểu trong câu trả lời được hỗ trợ bởi context truy xuất; không đồng nghĩa với đúng sự thật ngoài nguồn."),
    "answer_relevancy": ("Answer Relevancy", "Mức độ câu trả lời tập trung vào câu hỏi, hạn chế lạc đề; không tự xác nhận tính đúng đắn của nội dung."),
}
QUALITY_METRICS = {**REFERENCE_METRICS, **RAG_METRICS}
TIME_METRICS = {
    "retrieval_seconds_avg": "Retrieval latency (giây)",
}
TIME_METRIC_DEFINITIONS = {
    "retrieval_seconds_avg": (
        "Đo thời gian hệ thống tìm kiếm và trả về các đoạn tài liệu liên quan cho một câu hỏi. "
        "Giá trị càng thấp nghĩa là quá trình retrieval càng nhanh. Metric này chỉ tính thời gian "
        "truy xuất, không bao gồm thời gian LLM sinh câu trả lời cuối cùng."
    ),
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
        return "Chưa có dữ liệu hợp lệ cho metric này."
    values = summary[["config", metric]].dropna().sort_values(metric, ascending=is_time)
    if values.empty:
        return "Chưa có dữ liệu hợp lệ cho metric này."
    best, worst = values.iloc[0], values.iloc[-1]
    if len(values) == 1:
        return f"Chỉ có dữ liệu ở {best['config']}; chưa đủ cấu hình để đối chiếu."
    spread = float(worst[metric] - best[metric])
    if is_time:
        return (
            f"{best['config']} có trung bình thấp nhất ({best[metric]:.2f}s), "
            f"{worst['config']} cao nhất ({worst[metric]:.2f}s), khoảng chênh {spread:.2f}s. "
            "Đây là thống kê mô tả; thời gian có thể chịu ảnh hưởng bởi quota, retry và tải API, "
            "nên không thể quy chênh lệch này riêng cho cấu trúc dữ liệu."
        )
    return (
        f"{best['config']} cao nhất ({best[metric]:.3f}); {worst['config']} thấp nhất "
        f"({worst[metric]:.3f}), khoảng chênh {spread:.3f}. Đây là thứ hạng theo trung bình "
        "của benchmark hiện tại, chưa chứng minh khác biệt có ý nghĩa thống kê hoặc ưu thế "
        "tổng quát ngoài bộ câu hỏi/reference đang dùng."
    )


def hybrid_dense_insight(details, metric, label):
    """Compare Hybrid and Dense on paired questions, pooling both KB test sets."""
    required = {"id", "method", "kb", metric}
    if details.empty or not required.issubset(details.columns):
        return "Chưa đủ dữ liệu ghép cặp để so sánh Hybrid và Dense."
    paired = details[details["method"].isin(["dense", "hybrid"])][
        ["id", "kb", "method", metric]
    ].copy()
    paired[metric] = pd.to_numeric(paired[metric], errors="coerce")
    paired = paired.pivot_table(
        index=["kb", "id"], columns="method", values=metric, aggfunc="mean"
    ).dropna(subset=["dense", "hybrid"])
    if paired.empty:
        return "Chưa đủ dữ liệu ghép cặp để so sánh Hybrid và Dense."
    delta = paired["hybrid"] - paired["dense"]
    wins = int((delta > 1e-9).sum())
    losses = int((delta < -1e-9).sum())
    ties = int((delta.abs() <= 1e-9).sum())
    mean_delta = float(delta.mean())
    direction = "cao hơn" if mean_delta >= 0 else "thấp hơn"
    return (
        f"Hybrid {direction} Dense trung bình {abs(mean_delta):.3f} điểm. "
        f"Xét {len(delta)} cặp câu hỏi, Hybrid tốt hơn ở {wins} cặp, "
        f"Dense tốt hơn ở {losses} cặp và {ties} cặp bằng điểm. "
        f"Đây là so sánh trực tiếp trên cùng câu hỏi, giúp nhìn rõ lợi thế thực tế "
        f"của hai chiến lược retrieval theo metric {label}."
    )


def render_grouped_chart(data, metric_definitions, title, y_label="Điểm", details=None):
    available = [metric for metric in metric_definitions if metric in data]
    if not available:
        st.info(f"Chưa có dữ liệu cho {title}.")
        return
    chart = data[["config"] + available].copy().set_index("config")
    for metric in available:
        chart[metric] = pd.to_numeric(chart[metric], errors="coerce")
    chart = chart.rename(columns={metric: metric_definitions[metric][0] for metric in available})
    st.markdown(f"**{title}**")
    st.caption("Mỗi màu là một metric; trong mỗi cấu hình, các cột được đặt cạnh nhau để so sánh trực tiếp.")
    st.bar_chart(chart, height=360, y_label=y_label, horizontal=False, stack=False)
    with st.expander("*Insight", expanded=True):
        for metric in available:
            label, help_text = metric_definitions[metric]
            st.markdown(f"**{label}**")
            st.caption(help_text)
            if details is not None:
                st.write(hybrid_dense_insight(details, metric, label))
            else:
                st.write(metric_insight(data, metric, label))


st.set_page_config(
    page_title="Korea Study · Dashboard đánh giá Knowledge Base",
    page_icon="📊",
    layout="wide",
)

# Theme is controlled by the sidebar toggle and kept across Streamlit reruns.
if "rag_dashboard_dark_mode" not in st.session_state:
    st.session_state.rag_dashboard_dark_mode = False

dark_mode = st.session_state.rag_dashboard_dark_mode
if dark_mode:
    theme = {
        "ink": "#e6edf5", "muted": "#a6b3c2", "line": "#344256",
        "paper": "#0b1220", "panel": "#151f2e", "accent": "#8fc7f2",
        "sidebar": "#101a29",
    }
else:
    theme = {
        "ink": "#172b4d", "muted": "#64748b", "line": "#d8e0ea",
        "paper": "#f5f7fa", "panel": "#ffffff", "accent": "#245b83",
        "sidebar": "#eef2f7",
    }

st.markdown(
    f"""
    <style>
    :root {{
        --ink: {theme["ink"]};
        --muted: {theme["muted"]};
        --line: {theme["line"]};
        --paper: {theme["paper"]};
        --panel: {theme["panel"]};
        --accent: {theme["accent"]};
    }}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
        background: var(--paper) !important;
        color: var(--ink) !important;
    }}
    .block-container {{
        max-width: 1440px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }}
    h1, h2, h3, p, label, li, .stMarkdown,
    [data-testid="stCaptionContainer"] {{
        color: var(--ink);
    }}
    h1, h2, h3 {{ letter-spacing: -0.025em; }}
    h1 {{
        font-weight: 750 !important;
        padding-bottom: .55rem;
        border-bottom: 2px solid var(--line);
    }}
    h2 {{
        margin-top: 2rem !important;
        padding-bottom: .45rem;
        border-bottom: 1px solid var(--line);
        font-weight: 700 !important;
    }}
    h3 {{ font-weight: 650 !important; }}
    [data-testid="stMetric"] {{ padding: .35rem .15rem; }}
    [data-testid="stMetricLabel"] {{
        color: var(--muted) !important;
        font-size: .86rem !important;
        font-weight: 600 !important;
    }}
    [data-testid="stMetricValue"] {{
        color: var(--accent) !important;
        font-weight: 750 !important;
        letter-spacing: -.035em;
    }}
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stDataFrame"], [data-testid="stTable"],
    [data-testid="stExpander"] {{
        background: var(--panel) !important;
        border: 1px solid var(--line) !important;
        border-radius: 12px;
        overflow: hidden;
    }}
    [data-testid="stVerticalBlockBorderWrapper"] {{
        box-shadow: 0 2px 10px rgba(0, 0, 0, {".22" if dark_mode else ".035"});
    }}
    [data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
        background: ${theme['sidebar']} !important;
        border-right: 1px solid var(--line);
    }}
    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] > div > div {{
        background: var(--panel) !important;
        color: var(--ink) !important;
    }}
    [data-testid="stCaptionContainer"] {{ color: var(--muted) !important; }}
    div[data-testid="stAlert"] {{ border-radius: 10px; }}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Dashboard đánh giá Knowledge Base")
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
    toggle_label = "☀️ Chuyển sang giao diện sáng" if dark_mode else "🌙 Chuyển sang giao diện tối"
    if st.button(toggle_label, use_container_width=True, key="toggle_dashboard_theme"):
        st.session_state.rag_dashboard_dark_mode = not dark_mode
        st.rerun()

if summary.empty:
    st.warning("Chưa tìm thấy dữ liệu RAG V2 trong evaluation/results/rag_v2/.")
    st.info("Chạy benchmark RAG V2 trước để tạo các file CSV.")
    st.stop()

summary = summary.copy()
summary["questions"] = pd.to_numeric(summary.get("questions"), errors="coerce")
completed = int(summary["questions"].min()) if "questions" in summary else 0
k1, k2, k3 = st.columns(3)
with k1.container(border=True):
    st.metric("Cấu hình có dữ liệu", f"{len(summary)}/4")
with k2.container(border=True):
    st.metric("Số câu hoàn tất/cấu hình", str(completed))
with k3.container(border=True):
    st.metric("Tổng lượt đánh giá", str(int(summary["questions"].sum())) if "questions" in summary else "—")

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
    "Chia thành hai nhóm theo bản chất phép đo: **2.1** đối chiếu trực tiếp với đáp án tham chiếu; "
    "**2.2** đánh giá retrieval và câu trả lời theo các tiêu chí RAG/LLM Judge. "
    "Các điểm là trung bình trên tập câu hỏi, không phải xác suất câu trả lời đúng."
)
st.markdown("### 2.1. So sánh với đáp án tham chiếu")
st.caption(
    "Nhóm này đo mức độ giống nhau giữa câu trả lời sinh và reference. "
    "Kết quả chịu ảnh hưởng bởi cách diễn đạt và mức độ cập nhật của đáp án tham chiếu."
)
method_comparison = (
    summary.groupby("method", as_index=False)[list(QUALITY_METRICS)]
    .mean(numeric_only=True)
)
method_comparison["config"] = method_comparison["method"].map(
    {"dense": "Dense", "hybrid": "Hybrid"}
)
render_grouped_chart(
    method_comparison, REFERENCE_METRICS,
    "So sánh Dense và Hybrid theo metric tham chiếu", details=details
)

st.markdown("### 2.2. Chất lượng RAG (LLM Judge)")
st.caption(
    "Nhóm này xem xét độ liên quan của context, mức độ bao phủ thông tin, "
    "tính bám nguồn của câu trả lời và mức độ trả lời đúng trọng tâm."
)
render_grouped_chart(
    method_comparison, RAG_METRICS,
    "So sánh Dense và Hybrid theo metric chất lượng RAG", details=details
)

st.subheader("3. Thời gian xử lý")
st.caption("Các biểu đồ latency dùng giây; cột thấp hơn là nhanh hơn.")
metric = "retrieval_seconds_avg"
if metric in summary:
    chart_data = summary[["config", metric]].dropna().set_index("config")
    if not chart_data.empty:
        st.markdown(f"**{TIME_METRICS[metric]}**")
        st.caption(TIME_METRIC_DEFINITIONS.get(metric, ""))
        st.bar_chart(chart_data, y=metric, height=250, y_label="Giây", horizontal=False)
        st.caption("**Insight:** " + metric_insight(summary, metric, TIME_METRICS[metric], is_time=True))

st.subheader("4. Tác động của việc cập nhật Knowledge Base")
st.markdown(
    "**Insight tổng quan:** Bộ 200 câu hỏi và đáp án tham chiếu được xây dựng từ Knowledge Base Updated, "
    "vì vậy Updated là mốc nội dung chính mà benchmark dùng để đối chiếu. Kết quả cho thấy việc cập nhật "
    "Knowledge Base nhìn chung giúp câu trả lời bám sát bộ đáp án tham chiếu hơn ở cả Dense và Hybrid: "
    "Token F1 và ROUGE-L đều tăng ở hai phương pháp. Các metric chất lượng RAG cũng duy trì ở mức cao; "
    "Context Recall, Faithfulness và Answer Relevancy của Updated đều nhỉnh hơn trong so sánh tổng thể "
    "đã ghi nhận. Riêng Hybrid có Context Precision thấp hơn nhẹ, cho thấy mức độ liên quan của các "
    "đoạn truy xuất chưa cải thiện đồng đều."
)
st.markdown(
    "**Ý nghĩa khi so sánh:** Updated cho biết hệ thống tái hiện tốt đến đâu bộ tri thức đã dùng "
    "để xây dựng câu hỏi; Original cho thấy hệ thống phản hồi ra sao khi kho tri thức vẫn ở phiên bản "
    "trước cập nhật. Nếu điểm so khớp reference của Original thấp hơn nhưng Faithfulness vẫn duy trì cao, "
    "điều đó cho thấy câu trả lời vẫn bám sát context được truy xuất, trong khi nội dung trả lời có thể "
    "đã dịch chuyển so với đáp án được xây dựng từ Updated KB. Vì thế, cần đọc đồng thời nhóm metric "
    "so khớp reference và nhóm metric chất lượng RAG để thấy đầy đủ tác động của cập nhật dữ liệu."
)

for method, method_label in (("dense", "Dense"), ("hybrid", "Hybrid")):
    pair = summary[summary["method"] == method].set_index("kb")
    if {"original", "updated"}.issubset(pair.index):
        st.markdown(f"**{method_label}: Updated so với Original**")
        a, b = st.columns(2)
        for col, metric, title in (
            (a, "token_f1", "Δ Token F1"),
            (b, "faithfulness", "Δ Faithfulness"),
        ):
            if metric in pair and pd.notna(pair.loc["updated", metric]) and pd.notna(pair.loc["original", metric]):
                delta = float(pair.loc["updated", metric] - pair.loc["original", metric])
                with col.container(border=True):
                    st.metric(title, f"{delta * 100:+.2f}%")
        st.caption(
            "Các giá trị hiển thị là mức chênh lệch theo điểm phần trăm, tính bằng "
            "(Updated − Original) × 100. Số dương thể hiện metric tăng ở Updated."
        )

st.subheader("5. Tra cứu câu hỏi và câu trả lời")
st.caption(
    "Chọn một mã câu hỏi để xem đúng câu đó. Bảng hiển thị bốn cấu hình, câu hỏi và câu trả lời "
    "trong cùng một cột, kèm đầy đủ bảy metric chất lượng; không hiển thị nguồn hay context."
)
if details.empty:
    st.info("Chưa có dữ liệu chi tiết để tra cứu.")
else:
    searchable = details.copy()
    searchable["id_text"] = searchable["id"].astype(str)
    question_ids = searchable["id_text"].dropna().unique().tolist()
    question_ids = sorted(question_ids, key=lambda value: (0, int(value)) if value.isdigit() else (1, value))
    selected_id = st.selectbox("Chọn mã câu hỏi", question_ids)
    question_rows = searchable[searchable["id_text"] == selected_id].copy()
    if not question_rows.empty:
        question_values = question_rows["question"].dropna().astype(str)
        selected_question = question_values.iloc[0] if not question_values.empty else "Không có câu hỏi."
        display_rows = []
        for _, row in question_rows.sort_values(["kb", "method"]).iterrows():
            answer = row.get("generated_answer")
            answer = str(answer) if pd.notna(answer) and str(answer).strip() else "Không có câu trả lời."
            # Remove inline source citations and any trailing source bibliography from the answer.
            answer = re.sub(r"【[^】]*】", "", answer)
            answer = re.sub(
                r"(?im)^\s*(?:Nguồn tham khảo|Nguồn)\s*:\s*\n(?:\s*[-•].*(?:\n|$))*",
                "",
                answer,
            ).strip()
            answer = re.sub(r"\n{3,}", "\n\n", answer)
            record = {
                "Cấu hình": row.get("config", "Không xác định"),
                "Question ↓ Answer": f"{selected_question}\n↓ {answer}",
            }
            for metric, (label, _) in QUALITY_METRICS.items():
                value = pd.to_numeric(pd.Series([row.get(metric)]), errors="coerce").iloc[0]
                record[label] = round(float(value), 4) if pd.notna(value) else None
            display_rows.append(record)
        display_table = pd.DataFrame(display_rows)
        st.dataframe(
            display_table,
            use_container_width=True,
            hide_index=True,
            height=min(900, 180 + 230 * len(display_table)),
            row_height=220,
            column_config={
                "Question ↓ Answer": st.column_config.TextColumn(
                    "Question ↓ Answer", width="large"
                ),
            },
        )

st.caption(
    "Lưu ý: các metric tự động là tín hiệu đánh giá chứ không phải bằng chứng tuyệt đối. "
    "Cần xem xét nội dung câu trả lời, context và tính cập nhật của nguồn dữ liệu trước khi kết luận."
)
