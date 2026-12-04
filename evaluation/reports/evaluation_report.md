# Korea Study RAG - Evaluation Report

- Number of comparable questions: 5
- Retrieval methods: Dense and Hybrid
- Evaluation source: Existing CSV results
- No additional LLM API calls were made.

## Summary

Method  Questions  Exact Match Rate  Token F1  Precision  Recall  Retrieval Time (s)  Generation Time (s)  Total Time (s)  Prompt Tokens  Completion Tokens
 Dense          5            0.0000    0.7419     0.6616  0.8947              0.0298              14.0787         14.1089      3298.2000           110.0000
Hybrid          5            0.0000    0.7248     0.6400  0.8947              0.0212              24.8759         24.8975      3436.4000           100.0000

## Charts

- `f1_comparison.png`
- `accuracy_comparison.png`
- `precision_recall.png`
- `retrieval_comparison.png`
- `generation_comparison.png`
- `f1_per_question.png`
- `performance_dashboard.png`

## Interpretation Notes

- Token F1 measures lexical overlap, not semantic correctness.
- Precision and Recall are independently recalculated using the same simple word-token overlap approach.
- Exact Match requires the generated answer to match the reference according to the evaluation script.
- Only the available sample is evaluated; five questions are insufficient for a definitive performance conclusion.
- Dense cosine similarity and Hybrid RRF scores are on different scales and should not be compared directly.
