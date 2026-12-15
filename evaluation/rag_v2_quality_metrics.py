"""Additional answer and RAG-quality metrics for the four-way V2 benchmark.

ROUGE-L and BERTScore compare generated answers with the reference answer.
The four context/answer quality scores are LLM-as-a-judge estimates (0..1),
not human labels and not official RAGAS scores.
"""
import json
import re
<<<<<<< HEAD

from rag.config import settings

=======
from rag.config import settings
>>>>>>> 3f13af3 (Fix local RAG judge configuration)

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
<<<<<<< HEAD
=======
    prompt = (
        "You are a strict evaluator for a Vietnamese RAG system. "
        "Evaluate only the supplied data.\n"
        "Return exactly one valid JSON object, without markdown or explanation. "
        "It must contain four numeric keys from 0 to 1: "
        "context_precision, context_recall, faithfulness, answer_relevancy.\n"
        "Definitions: context_precision measures useful retrieved contexts; "
        "context_recall measures coverage of information needed by the reference; "
        "faithfulness measures whether answer claims are supported by contexts; "
        "answer_relevancy measures whether the answer addresses the question.\n"
        "If contexts are empty, context_precision, context_recall and "
        "faithfulness must be 0.\n"
        "Evaluation data:\n" + json.dumps(payload, ensure_ascii=False)
    )

    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        reasoning_effort="low",
        include_reasoning=False,
        max_completion_tokens=2048,
    )

    raw = (response.choices[0].message.content or "").strip()

    # Tolerate Markdown fences or surrounding text.
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)

    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError(f"LLM judge returned no JSON: {raw!r}")

    result = json.loads(match.group(0))

>>>>>>> 3f13af3 (Fix local RAG judge configuration)
    names = (
        "context_precision", "context_recall",
        "faithfulness", "answer_relevancy"
    )
<<<<<<< HEAD
    prompt = (
        "Act as a strict evaluator of a Vietnamese retrieval-augmented QA system. "
        "Use only the evaluation data below. Assess these four dimensions on a "
        "continuous scale from 0.0 to 1.0:\n"
        "- context_precision: how much of the retrieved context is useful.\n"
        "- context_recall: how much information needed by the reference answer "
        "appears in the retrieved context.\n"
        "- faithfulness: how well every factual claim in the generated answer is "
        "supported by retrieved context.\n"
        "- answer_relevancy: how directly the generated answer addresses the question.\n"
        "If retrieved_contexts is empty, set context_precision, context_recall, "
        "and faithfulness to 0.0. Do not score based on answer/reference similarity.\n\n"
        "Return ONLY a valid JSON object, with exactly these four keys and numeric "
        "values (no strings, markdown, or explanation): "
        '{"context_precision":0.0,"context_recall":0.0,'
        '"faithfulness":0.0,"answer_relevancy":0.0}\n\n'
        "Evaluation data:\n" + json.dumps(payload, ensure_ascii=False)
    )
    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        # GPT-OSS spends part of its generation budget on internal reasoning.
        # Keep reasoning effort low and reserve enough completion tokens for JSON.
        reasoning_effort="low",
        include_reasoning=False,
        max_completion_tokens=2048,
    )
    message = response.choices[0].message
    raw = (message.content or "").strip()
    if not raw:
        raise ValueError("LLM judge returned an empty response")

    # Some models wrap JSON in markdown or add a short preamble. Extract the
    # first JSON object, then validate it strictly before accepting any scores.
    candidate = raw
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate,
                           flags=re.IGNORECASE).strip()
    try:
        result = json.loads(candidate)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        result = None
        for index, char in enumerate(candidate):
            if char == "{":
                try:
                    result, _ = decoder.raw_decode(candidate[index:])
                    break
                except json.JSONDecodeError:
                    continue
        if result is None:
            raise ValueError(f"LLM judge did not return valid JSON: {raw[:300]!r}")

    if not isinstance(result, dict):
        raise ValueError("LLM judge response must be a JSON object")
    missing = [name for name in names if name not in result]
    if missing:
        raise ValueError(f"LLM judge JSON is missing required keys: {missing}")

    scores = {}
    for name in names:
        raw_value = result[name]
        if isinstance(raw_value, bool):
            raise ValueError(f"{name} must be a numeric score, got {raw_value!r}")
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a numeric score, got {raw_value!r}")
=======

    scores = {}
    for name in names:
        if name not in result:
            raise ValueError(f"LLM judge missing score: {name}")

        value = result[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric, got {value!r}")

        value = float(value)
>>>>>>> 3f13af3 (Fix local RAG judge configuration)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")

        scores[name] = value

    return scores
