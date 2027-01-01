"""DocLens evaluation harness.

Runs the gold set in eval_suite/questions.json through RAGPipeline and writes
eval_suite/eval_report.json (gitignored; override with --report) with:

- run metadata (commit, models, prompts, PIPELINE_VERSION, config, build mode)
- aggregate metrics (see eval_suite/eval_metrics.py for the definitions)
- per-group breakdowns by question type, document and level
- per-question stage results: rewrite, retrieval, generation, verification

Costs money: every question makes a rewriter call, a generation call and one
judge call. Use --ids or --limit for a small dry run first.

Set SKIP_BUILD = True at the top to reuse the existing chroma_db/ (it must
already contain every evaluation PDF; the script checks and says so if not).
Set DISABLE_SEMANTIC_CACHE = True (default) so each question exercises
retrieval and generation instead of being served from the semantic cache.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from diskcache import Cache

sys.path.append(str(Path(__file__).parent.parent))

from config import PIPELINE_VERSION, TOP_K_FINAL, TOP_K_RETRIEVE
from eval_suite import eval_metrics as em
from generate import MODEL as GENERATION_MODEL
from query_rewriter import MODEL as REWRITER_MODEL
from pipeline import RAGPipeline

load_dotenv()

SKIP_BUILD = False
USE_LLM_CONTEXT = False
DISABLE_SEMANTIC_CACHE = True

JUDGE_API_KEY = os.getenv("APX24_API_KEY")
JUDGE_MODEL = "gpt-6-luna"
JUDGE_BASE_URL = "https://api.apx24.ir/v1"
JUDGE_MAX_TOKENS = 200
JUDGE_ATTEMPTS = 2
JUDGE_CACHE = Cache("eval_judge_cache")

JUDGE_CLIENT = OpenAI(
    api_key=JUDGE_API_KEY or "missing_key",
    base_url=JUDGE_BASE_URL,
    max_retries=2,
    timeout=60.0,
)


def _p(text: Any) -> str:
    """Make text safe to print on any Windows console code page."""
    return str(text).encode("ascii", "replace").decode("ascii")


def load_questions(json_path: Path) -> List[Dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_content_hash(pdf_paths: List[Path]) -> str:
    """MD5 over the PDF bytes in order, truncated to 12 hex chars.

    Must match RAGPipeline.build() so the index id lines up when SKIP_BUILD is
    used.
    """
    hasher = hashlib.md5()
    for pdf_path in pdf_paths:
        with open(pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
    return hasher.hexdigest()[:12]


def _judge_cache_key(
    question: str,
    expected: str,
    generated: str,
    contexts: str,
    chat_history: Optional[List[Dict[str, str]]],
) -> str:
    payload = json.dumps(
        {
            "model": JUDGE_MODEL,
            "prompt_version": em.JUDGE_PROMPT_VERSION,
            "question": question,
            "expected": expected,
            "generated": generated,
            "contexts": contexts,
            "history": chat_history or [],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def judge_answer(
    question: str,
    expected: str,
    generated: str,
    contexts: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return (parsed verdict, error). Never turns an API/parse failure into INCORRECT."""
    key = _judge_cache_key(question, expected, generated, contexts, chat_history)
    if key in JUDGE_CACHE:
        return JUDGE_CACHE[key], None  # type: ignore[return-value]

    prompt = em.build_judge_prompt(
        question, expected, generated, contexts, chat_history
    )
    last_error: Optional[str] = None
    for _ in range(JUDGE_ATTEMPTS):
        try:
            response = JUDGE_CLIENT.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=JUDGE_MAX_TOKENS,
                temperature=0,
            )
            content = response.choices[0].message.content  # type: ignore[union-attr]
        except Exception as e:
            last_error = f"judge API error: {e}"
            continue
        parsed = em.parse_judge_output(content)
        if parsed is not None:
            JUDGE_CACHE[key] = parsed
            return parsed, None
        last_error = f"unparseable judge reply: {(content or '')[:200]!r}"
    return None, last_error


def _git_info() -> Tuple[Optional[str], Optional[str]]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return commit, branch
    except Exception:
        return None, None


def prepare_index(
    rag: RAGPipeline, pdf_paths: List[Path], doc_names: List[str]
) -> None:
    if SKIP_BUILD:
        missing = []
        for doc in doc_names:
            found = rag.vector_store.collection.get(
                where={"source_document": doc}, include=[]
            )
            if not (found.get("ids") or []):
                missing.append(doc)
        if missing:
            raise SystemExit(
                "SKIP_BUILD is True but the index has no chunks for: "
                + ", ".join(missing)
                + ". Run once with SKIP_BUILD = False to rebuild chroma_db/."
            )
        rag.document_id = compute_content_hash(pdf_paths)
        rag.ingested_documents = [p.name for p in pdf_paths]
        rag.is_built = True
        print(
            f"Using existing index: {rag.vector_store.collection.count()} chunks, "
            f"{len(pdf_paths)} documents."
        )
        return

    mode = "LLM context (paid)" if USE_LLM_CONTEXT else "fast mode (free)"
    print(f"Building index for {len(pdf_paths)} documents ({mode})...")
    count = rag.build([str(p) for p in pdf_paths], use_llm_context=USE_LLM_CONTEXT)
    print(f"Built {count} chunks.")


def run_question(rag: RAGPipeline, q: Dict[str, Any]) -> Dict[str, Any]:
    history = q.get("chat_history") or []
    gold_abstention = q.get("type") == "abstention" or q.get("answerable") is False
    expected_pages = q.get("expected_pages") or []

    chunks: List[Dict[str, Any]] = []
    answer = ""
    verification: Dict[str, Any] = {}
    query_info: Dict[str, Any] = {}
    error: Optional[str] = None

    start = time.perf_counter()
    try:
        for event in rag.answer_stream(
            q["question"],
            chat_history=history,
            selected_documents=[q["document"]],
            use_cache=not DISABLE_SEMANTIC_CACHE,
        ):
            etype = event.get("type")
            if etype == "query_info":
                query_info = event
            elif etype == "chunks":
                chunks = event["chunks"]
            elif etype == "text":
                answer += event["content"]
            elif etype == "verification":
                verification = event["data"]
            elif etype == "error":
                error = event.get("message", "pipeline error")
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    latency_ms = (time.perf_counter() - start) * 1000.0

    refused = error is None and len(chunks) == 0

    pages = em.dedupe_pages(
        [c.get("metadata", {}).get("page") for c in chunks]
    )
    retrieval = None
    if not gold_abstention and expected_pages:
        retrieval = em.retrieval_scores(pages, expected_pages)

    context_text = em.format_contexts(chunks)
    approx_context = em.approx_tokens(context_text) if context_text else 0
    approx_answer = em.approx_tokens(answer) if answer else 0

    judge = None
    judge_error = error
    if not refused and error is None:
        judge, judge_error = judge_answer(
            q["question"],
            q.get("expected_answer", ""),
            answer,
            context_text,
            history,
        )

    verification_stage = None
    if verification:
        claims = verification.get("claims", [])
        verification_stage = {
            "is_fully_verified": bool(verification.get("is_fully_verified", False)),
            "claims": len(claims),
            "flagged": sum(
                1
                for c in claims
                if not str(c.get("status", "")).startswith("✅")
            ),
        }

    record: Dict[str, Any] = {
        "id": q["id"],
        "document": q.get("document"),
        "type": q.get("type", "simple"),
        "level": q.get("level"),
        "question": q["question"],
        "expected_answer": q.get("expected_answer", ""),
        "expected_pages": expected_pages,
        "gold_abstention": gold_abstention,
        "chat_history": history,
        "refused": refused,
        "retrieval": retrieval,
        "verification": verification_stage,
        "judge": judge,
        "judge_error": judge_error,
        "latency_ms": latency_ms,
        "approx_context_tokens": approx_context,
        "approx_answer_tokens": approx_answer,
        "stages": {
            "rewrite": {
                "standalone": query_info.get("standalone"),
                "expanded": query_info.get("expanded", []),
                "decomposed": query_info.get("decomposed", []),
            },
            "retrieval": {
                "pages": pages,
                "rerank_scores": [
                    round(float(c.get("rerank_score", 0.0)), 3) for c in chunks
                ],
                "refused": refused,
                **(retrieval or {}),
            },
            "generation": {
                "answer": answer,
                "error": error,
                "latency_ms": round(latency_ms, 1),
                "approx_context_tokens": approx_context,
                "approx_answer_tokens": approx_answer,
            },
            "verification": verification_stage,
        },
    }
    return em.derive_outcomes(record)


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: Optional[float], digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def print_question(record: Dict[str, Any]) -> None:
    print(f"\nQuestion [{record['id']}]: {_p(record['question'])}")
    retrieval = record.get("retrieval")
    pages = record["stages"]["retrieval"]["pages"]
    if retrieval:
        print(
            f"  Retrieval: pages={pages[:10]} "
            f"recall@10={_num(retrieval['recall_at_10'], 2)} "
            f"rr={_num(retrieval['reciprocal_rank'], 2)} "
            f"ndcg@10={_num(retrieval['ndcg_at_10'], 2)}"
        )
    elif record.get("refused"):
        print("  Retrieval: refused (no chunks passed the rerank threshold)")
    else:
        print(f"  Retrieval: pages={pages[:10]}")

    if record.get("judge_error"):
        print(f"  Answer: JUDGE ERROR ({_p(record['judge_error'])[:120]})")
    elif record.get("refused"):
        print("  Answer: pipeline abstained (no chunks)")
    else:
        judge = record.get("judge") or {}
        verdict = "CORRECT" if record.get("answer_correct") else "INCORRECT"
        if not judge.get("answer_given", True):
            verdict = "ABSTAINED"
        print(
            f"  Answer: {verdict} | faithful={judge.get('faithful')} "
            f"| context_supports={judge.get('context_supports')}"
        )
        if judge.get("reason"):
            print(f"  Reason: {_p(judge['reason'])[:160]}")

    ver = record.get("verification")
    if ver is not None:
        state = "pass" if ver["is_fully_verified"] else "flagged"
        print(f"  Verifier: {state} ({ver['claims']} claims, {ver['flagged']} flagged)")
    print(
        f"  Latency: {record['latency_ms']:.0f} ms | "
        f"approx context tokens: {record['approx_context_tokens']}"
    )


def print_summary(metrics: Dict[str, Any]) -> None:
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Total questions:      {metrics['total_questions']}")
    print(
        f"  answerable:         {metrics['answerable_questions']} | "
        f"abstention: {metrics['abstention_questions']} | "
        f"judge errors: {metrics['judge_errors']}"
    )
    print(f"Recall@10:            {_pct(metrics['recall_at_10'])}")
    print(f"MRR@10:               {_num(metrics['mrr_at_10'])}")
    print(f"nDCG@10:              {_num(metrics['ndcg_at_10'])}")
    print(f"Answer accuracy:      {_pct(metrics['answer_accuracy'])}")
    counts = metrics["abstention_counts"]
    print(
        f"Abstention precision: {_pct(metrics['abstention_precision'])} "
        f"(TP={counts['true_positives']}, FP={counts['false_positives']})"
    )
    print(
        f"Abstention recall:    {_pct(metrics['abstention_recall'])} "
        f"(FN={counts['false_negatives']})"
    )
    print(f"Faithfulness:         {_pct(metrics['faithfulness'])}")
    print(f"Verifier pass rate:   {_pct(metrics['verifier_pass_rate'])}")
    wrong_ok = metrics["verifier_wrong_ok"]
    print(
        "Verifier wrong-ok:    "
        f"{wrong_ok['missed_incorrect']}/{wrong_ok['incorrect_checked']} "
        f"incorrect answers marked verified ({_pct(wrong_ok['rate'])})"
    )
    print(
        f"Latency p50 / p95:    {_num(metrics['latency_p50_ms'], 0)} ms / "
        f"{_num(metrics['latency_p95_ms'], 0)} ms "
        f"(total {metrics['total_seconds']:.1f} s)"
    )
    print(
        f"Approx tokens:        context ~{metrics['approx_context_tokens']}, "
        f"answers ~{metrics['approx_answer_tokens']} (chars/4 estimates)"
    )


def print_groups(title: str, groups: Dict[str, Dict[str, Any]]) -> None:
    print(f"\nBy {title}:")
    for name, g in groups.items():
        print(
            f"  - {_p(name)}: n={g['total']} recall@10={_pct(g['recall_at_10'])} "
            f"mrr={_num(g['mrr_at_10'], 2)} ndcg={_num(g['ndcg_at_10'], 2)} "
            f"accuracy={_pct(g['answer_accuracy'])}"
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DocLens evaluation suite.")
    parser.add_argument(
        "--ids",
        help="Comma-separated question ids to run (e.g. ns_01,ns_02).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Run only the first N questions after filtering.",
    )
    parser.add_argument(
        "--report",
        default=str(Path(__file__).parent / "eval_report.json"),
        help="Where to write the JSON report (default: ignored eval_suite/eval_report.json).",
    )
    return parser.parse_args(argv)


def run_evaluation(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    questions_file = Path(__file__).parent / "questions.json"
    data_dir = Path(__file__).parent / "data"
    all_questions = load_questions(questions_file)

    questions = all_questions
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        by_id = {q["id"]: q for q in all_questions}
        missing_ids = [i for i in wanted if i not in by_id]
        if missing_ids:
            raise SystemExit(
                "Unknown question ids: " + ", ".join(missing_ids)
            )
        questions = [by_id[i] for i in wanted]
    if args.limit is not None:
        questions = questions[: args.limit]
    if not questions:
        raise SystemExit("No questions selected.")

    doc_names = list(dict.fromkeys(q["document"] for q in all_questions))
    pdf_paths = [data_dir / doc for doc in doc_names]
    missing_pdfs = [p.name for p in pdf_paths if not p.exists()]
    if missing_pdfs:
        raise SystemExit(
            "Missing evaluation PDFs in eval_suite/data/: " + ", ".join(missing_pdfs)
        )

    rag = RAGPipeline()
    prepare_index(rag, pdf_paths, doc_names)

    records: List[Dict[str, Any]] = []
    for q in questions:
        print(
            f"\n--- [{q['id']}] ({q.get('type', 'simple')}, {q.get('document')}) ---"
        )
        record = run_question(rag, q)
        print_question(record)
        records.append(record)

    metrics = em.summarize(records)
    commit, branch = _git_info()
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_branch": branch,
        "gold_set": "eval_suite/questions.json",
        "question_count": len(questions),
        "selected_ids": [q["id"] for q in questions],
        "skip_build": SKIP_BUILD,
        "build_mode": "llm_context" if USE_LLM_CONTEXT else "fast",
        "semantic_cache_disabled": DISABLE_SEMANTIC_CACHE,
        "models": {
            "generation": GENERATION_MODEL,
            "rewriter": REWRITER_MODEL,
            "judge": JUDGE_MODEL,
        },
        "judge_prompt_version": em.JUDGE_PROMPT_VERSION,
        "judge_context_char_limit": em.JUDGE_CONTEXT_CHAR_LIMIT,
        "pipeline_version": PIPELINE_VERSION,
        "config": {
            "TOP_K_RETRIEVE": TOP_K_RETRIEVE,
            "TOP_K_FINAL": TOP_K_FINAL,
        },
        "index_document_id": rag.document_id,
        "token_note": (
            "Token counts are chars/4 estimates. Actual spend for the run: "
            "read the APX24 account usage for this date."
        ),
    }

    report = {
        "metadata": metadata,
        "metrics": metrics,
        "by_category": em.group_by(records, "type"),
        "by_document": em.group_by(records, "document"),
        "questions": records,
    }
    if any(q.get("level") for q in questions):
        report["by_level"] = em.group_by(records, "level")

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print_summary(metrics)
    print_groups("category", report["by_category"])
    print_groups("document", report["by_document"])
    if "by_level" in report:
        print_groups("level", report["by_level"])
    print(f"\nReport saved to: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(run_evaluation())
