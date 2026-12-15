"""Additional answer and RAG-quality metrics for the four-way V2 benchmark.

ROUGE-L and BERTScore compare generated answers with the reference answer.
The four context/answer quality scores are LLM-as-a-judge estimates (0..1),
not human labels and not official RAGAS scores.
"""
import json
import re

from rag.config import settings


def _tokens(text):
    return re.findall(r"[^\W_]+", str(text or "").casefold(), flags=re.UNICODE)


def rouge_l_f1(prediction, reference):
    pred, ref = _tokens(prediction), _tokens(reference)
    if not pred or not ref:
        return 1.0 if pred == ref else 0.0
    previous = [0] * (len(ref) + 1)
    for token in pred:
        current = [0]
        for j, expected in enumerate(ref, 1):
            current.append(
                previous[j - 1] + 1 if token == expected
                else max(previous[j], current[j - 1])
            )
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(pred), lcs / len(ref)
    return 2 * precision * recall / (precision + recall) if lcs else 0.0


def create_bert_scorer():
    from bert_score import BERTScorer
    return BERTScorer(
        model_type="xlm-roberta-base",
        lang="vi",
        rescale_with_baseline=False,
        device=None,
    )


def bert_score_f1(scorer, prediction, reference):
    if not str(prediction).strip() or not str(reference).strip():
        return 1.0 if not str(prediction).strip() and not str(reference).strip() else 0.0
    _, _, f1 = scorer.score([str(prediction)], [str(reference)])
    return float(f1[0].item())


def judge_rag_quality(client, question, reference, answer, contexts):
    """Return four rubric-based LLM scores in [0, 1]."""
    payload = {
        "question": question,
        "reference_answer": reference,
        "generated_answer": answer,
        "retrieved_contexts": contexts,
    }
    prompt = (
        "You are a strict evaluator for a Vietnamese retrieval-augmented QA system. "
        "Evaluate only the supplied data. Return one JSON object with exactly these "
        "numeric keys, each from 0 to 1: context_precision, context_recall, "
        "faithfulness, answer_relevancy. Do not include markdown.\n"
        "Definitions: context_precision = proportion/degree of retrieved contexts "
        "that are useful for answering the question; context_recall = degree to "
        "which retrieved contexts contain the information needed by the reference "
        "answer; faithfulness = degree to which factual claims in the generated "
        "answer are supported by retrieved contexts (unsupported claims lower the "
        "score); answer_relevancy = degree to which the generated answer directly "
        "answers the question. If contexts are empty, score context_precision, "
        "context_recall and faithfulness as 0. Do not reward answer similarity alone.\n"
        "Evaluation data:\n" + json.dumps(payload, ensure_ascii=False)
    )
    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=250,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or "{}"
    result = json.loads(raw)
    names = (
        "context_precision", "context_recall", "faithfulness", "answer_relevancy"
    )
    scores = {}
    for name in names:
        value = float(result[name])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")
        scores[name] = value
    return scores
