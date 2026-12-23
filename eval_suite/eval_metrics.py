"""Pure helpers for the evaluation harness.

No network, no model loading, no API keys: everything here can be imported and
tested offline. `run_eval.py` calls these, and `test.py eval` checks them.

Metric definitions:

- Delivered pages are the pages of the chunks the generator actually received,
  in ranked order, deduplicated. Retrieval metrics are computed against those
  pages using the gold set's `expected_pages` as the relevant set.
- Recall@10: fraction of expected pages present in the first 10 delivered pages.
- MRR@10: reciprocal rank of the first relevant delivered page within the top 10.
- nDCG@10: binary-gain nDCG over the first 10 delivered pages.
- Answer accuracy: fraction of answerable questions the judge marks CORRECT.
- Abstention precision/recall: `predicted_abstention` is true when the pipeline
  refused (no chunks) or the judge says the answer declines to answer. Gold
  abstention questions are the ones with `type == "abstention"`.
- Faithfulness: fraction of given answers the judge marks as fully supported by
  the retrieved context.
- Verifier wrong-ok rate: among answers the judge marked incorrect, the fraction
  the numeric verifier still marked fully verified.
"""

import math
import re
from typing import Any, Dict, List, Optional, Sequence

JUDGE_PROMPT_VERSION = "v2"
JUDGE_CONTEXT_CHAR_LIMIT = 6000
JUDGE_CONTEXT_PER_CHUNK_CHARS = 1200

METRIC_K = 10


def approx_tokens(text: str) -> int:
    """Rough token estimate (about 4 characters per token)."""
    return max(1, len(text) // 4)


def dedupe_pages(pages: Sequence[Any]) -> List[Any]:
    """Ordered unique pages, dropping None. Pages may be ints or strings."""
    seen = set()
    out: List[Any] = []
    for p in pages:
        if p is None:
            continue
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def retrieval_scores(
    ranked_pages: Sequence[Any],
    expected_pages: Sequence[Any],
    k: int = METRIC_K,
) -> Dict[str, float]:
    """Recall@k, reciprocal rank and nDCG@k with binary relevance."""
    relevant = set(expected_pages)
    if not relevant:
        raise ValueError("expected_pages must be non-empty for retrieval metrics")

    top = list(ranked_pages)[:k]

    hits = sum(1 for p in top if p in relevant)
    recall = hits / len(relevant)

    rr = 0.0
    for i, p in enumerate(top, start=1):
        if p in relevant:
            rr = 1.0 / i
            break

    dcg = 0.0
    for i, p in enumerate(top, start=1):
        if p in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg else 0.0

    return {
        "recall_at_10": recall,
        "reciprocal_rank": rr,
        "ndcg_at_10": ndcg,
    }


def format_contexts(
    chunks: Sequence[Dict[str, Any]],
    char_limit: int = JUDGE_CONTEXT_CHAR_LIMIT,
    per_chunk_chars: int = JUDGE_CONTEXT_PER_CHUNK_CHARS,
) -> str:
    """Render delivered chunks for the judge, bounded in size.

    The judge only needs enough of the context to tell whether the expected
    fact was available to the model, so the context is truncated per chunk and
    in total to keep judge cost predictable.
    """
    parts: List[str] = []
    used = 0
    for c in chunks:
        meta = c.get("metadata", {}) or {}
        page = meta.get("page", "?")
        doc = meta.get("source_document", "Unknown Doc")
        kind = str(meta.get("type", "text")).capitalize()
        text = str(c.get("text", "") or "")
        if len(text) > per_chunk_chars:
            text = text[:per_chunk_chars].rstrip() + " ...[truncated]"
        block = f"[Source: {kind} | Document: {doc} | Page {page}]\n{text}"
        remaining = char_limit - used
        if remaining <= 0:
            break
        if len(block) > remaining:
            suffix = "\n...[truncated]"
            if remaining <= len(suffix):
                block = block[:remaining]
            else:
                block = block[: remaining - len(suffix)].rstrip() + suffix
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts)


def build_judge_prompt(
    question: str,
    expected: str,
    generated: str,
    contexts: str,
    chat_history: Optional[Sequence[Dict[str, str]]] = None,
) -> str:
    history_block = ""
    if chat_history:
        lines = "\n".join(f"{m['role']}: {m['content']}" for m in chat_history)
        history_block = f"Chat History:\n{lines}\n\n"

    return f"""You are a strict evaluator for a RAG system. Judge only from the text below.

{history_block}Question: {question}
Expected Answer: {expected}

Retrieved Context (the context the system gave the model; it may be truncated):
<context>
{contexts or '(empty)'}
</context>

Generated Answer: {generated}

Return exactly these five lines, one per line:
ANSWER_GIVEN: YES or NO
  NO if the Generated Answer declines, says the information is not available, or does not answer the question.
MATCHES_EXPECTED: YES or NO
  YES if the Generated Answer conveys the same factual meaning as the Expected Answer: same numbers, entities and direction. Ignore wording. Write NO if ANSWER_GIVEN is NO.
CONTEXT_SUPPORTS: YES or NO
  YES if the Retrieved Context contains the information needed to produce the Expected Answer.
FAITHFUL: YES or NO
  YES if every factual claim in the Generated Answer is supported by the Retrieved Context. Write YES if ANSWER_GIVEN is NO.
REASON: one short sentence explaining the verdict.
"""


_BOOL_FIELDS = {
    "ANSWER_GIVEN": "answer_given",
    "MATCHES_EXPECTED": "matches_expected",
    "CONTEXT_SUPPORTS": "context_supports",
    "FAITHFUL": "faithful",
}


def parse_judge_output(text: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse the five judge lines. Returns None if a required field is missing."""
    if not text:
        return None
    parsed: Dict[str, Any] = {}
    for label, key in _BOOL_FIELDS.items():
        m = re.search(rf"^\s*{label}\s*[:=]\s*(YES|NO)\b", text, re.IGNORECASE | re.MULTILINE)
        if not m:
            return None
        parsed[key] = m.group(1).upper() == "YES"
    m = re.search(r"^\s*REASON\s*[:=]\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    parsed["reason"] = m.group(1).strip() if m else ""
    return parsed


def derive_outcomes(record: Dict[str, Any]) -> Dict[str, Any]:
    """Fill the derived booleans on a per-question record (mutates and returns it).

    Inputs read from the record:
      gold_abstention (bool), refused (bool), judge (dict|None), judge_error
    """
    judge = record.get("judge")
    refused = bool(record.get("refused", False))
    gold_abstention = bool(record.get("gold_abstention", False))

    if refused:
        predicted_abstention: Optional[bool] = True
    elif judge is None:
        predicted_abstention = None
    else:
        predicted_abstention = not judge["answer_given"]

    if refused:
        answer_correct: Optional[bool] = gold_abstention
    elif judge is None:
        answer_correct = None
    elif gold_abstention:
        answer_correct = predicted_abstention is True
    else:
        answer_correct = bool(judge["matches_expected"])

    faithful: Optional[bool] = None
    if not refused and judge is not None and judge["answer_given"]:
        faithful = bool(judge["faithful"])

    record["predicted_abstention"] = predicted_abstention
    record["answer_correct"] = answer_correct
    record["faithful"] = faithful
    return record


def abstention_scores(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    tp = fp = fn = 0
    for r in records:
        predicted = r.get("predicted_abstention")
        if predicted is None:
            continue
        gold = bool(r.get("gold_abstention", False))
        if gold and predicted:
            tp += 1
        elif predicted and not gold:
            fp += 1
        elif gold and not predicted:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
    }


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Linear-interpolated percentile; None for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[int(rank)])
    frac = rank - lo
    return float(ordered[lo] * (1 - frac) + ordered[hi] * frac)


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


def summarize(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate metrics for a set of per-question records."""
    answerable = [r for r in records if not r.get("gold_abstention")]
    abstention = [r for r in records if r.get("gold_abstention")]

    retrieval = [r.get("retrieval") for r in answerable if r.get("retrieval")]
    verification = [
        r.get("verification") for r in answerable if r.get("verification")
    ]

    abst = abstention_scores(records)

    incorrect_with_verifier = [
        r
        for r in answerable
        if r.get("answer_correct") is False and r.get("verification") is not None
    ]
    verifier_missed = [
        r for r in incorrect_with_verifier if r["verification"].get("is_fully_verified")
    ]

    latencies = [float(r.get("latency_ms", 0.0)) for r in records]
    total_ms = sum(latencies)

    return {
        "total_questions": len(records),
        "answerable_questions": len(answerable),
        "abstention_questions": len(abstention),
        "judge_errors": sum(1 for r in records if r.get("judge_error")),
        "recall_at_10": _mean([x.get("recall_at_10") for x in retrieval]),
        "mrr_at_10": _mean([x.get("reciprocal_rank") for x in retrieval]),
        "ndcg_at_10": _mean([x.get("ndcg_at_10") for x in retrieval]),
        "answer_accuracy": _mean([r.get("answer_correct") for r in answerable]),
        "abstention_precision": abst["precision"],
        "abstention_recall": abst["recall"],
        "abstention_counts": {
            "true_positives": abst["true_positives"],
            "false_positives": abst["false_positives"],
            "false_negatives": abst["false_negatives"],
        },
        "faithfulness": _mean([r.get("faithful") for r in records]),
        "verifier_pass_rate": _mean(
            [v.get("is_fully_verified") for v in verification]
        ),
        "verifier_wrong_ok": {
            "incorrect_checked": len(incorrect_with_verifier),
            "missed_incorrect": len(verifier_missed),
            "rate": (
                len(verifier_missed) / len(incorrect_with_verifier)
                if incorrect_with_verifier
                else None
            ),
        },
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "total_seconds": total_ms / 1000.0,
        "approx_context_tokens": sum(int(r.get("approx_context_tokens", 0)) for r in records),
        "approx_answer_tokens": sum(int(r.get("approx_answer_tokens", 0)) for r in records),
    }


def group_by(
    records: Sequence[Dict[str, Any]], key: str
) -> Dict[str, Dict[str, Any]]:
    """Per-group summary keyed by record[key] (e.g. type, document, level)."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        name = str(r.get(key, "unknown"))
        groups.setdefault(name, []).append(r)
    out: Dict[str, Dict[str, Any]] = {}
    for name, items in groups.items():
        s = summarize(items)
        out[name] = {
            "total": s["total_questions"],
            "answerable": s["answerable_questions"],
            "abstention": s["abstention_questions"],
            "recall_at_10": s["recall_at_10"],
            "mrr_at_10": s["mrr_at_10"],
            "ndcg_at_10": s["ndcg_at_10"],
            "answer_accuracy": s["answer_accuracy"],
            "abstention_precision": s["abstention_precision"],
            "abstention_recall": s["abstention_recall"],
        }
    return out
