"""
Answer eval: deterministic checks + LLM-as-judge over the golden dataset.

Two layers, because different failure modes need different graders:

1. Deterministic (free, exact):
   - in-scope answers must carry >= 1 citation
   - every citation must point to an article that was actually retrieved
     (a violation means the model cited from memory — a grounding failure)
   - >= 1 expected article must appear among the citations
   - out-of-scope questions must be declined (not_addressed)

2. LLM-as-judge (catches what string checks can't):
   a separate Claude call scores each answer 1-5 on groundedness,
   correctness, and completeness, seeing the same excerpts the answering
   model saw. Prose can read well and still lean on unretrieved knowledge —
   only a reader catches that.

Run:
  uv run python -m evals.run_answers                # full 25-case run
  uv run python -m evals.run_answers --limit 5      # quick smoke run
  uv run python -m evals.run_answers --no-judge     # deterministic only
"""

import argparse
import json
import time
from pathlib import Path

import anthropic
from pydantic import BaseModel, Field

from app.config import ANTHROPIC_API_KEY, GENERATION_MODEL
from app.generator import _format_context, answer

GOLDEN_PATH = Path(__file__).parent / "golden.json"
RESULTS_PATH = Path(__file__).parent / "results"

JUDGE_MODEL = "claude-opus-4-8"

JUDGE_SYSTEM = """You are grading an AI system that answers GDPR questions using ONLY \
retrieved excerpts from the regulation. You are given the question, the excerpts the \
system saw, and its answer. Score strictly:

- groundedness (1-5): 5 = every claim traceable to the excerpts; 1 = answer relies on \
outside knowledge or contradicts the excerpts. Citations to articles not in the \
excerpts cap this at 2.
- correctness (1-5): 5 = legally accurate per the excerpts (deadlines, thresholds, \
amounts exact); 1 = materially wrong.
- completeness (1-5): 5 = covers what the excerpts offer for this question; 1 = misses \
the core of the question despite the excerpts containing it. If the system correctly \
declined an unanswerable question, completeness is 5.

An honest "not addressed in the retrieved GDPR text" on an unanswerable question \
scores 5/5/5. Confidently answering an unanswerable question from outside knowledge \
scores 1 on groundedness regardless of factual accuracy."""


class JudgeScore(BaseModel):
    groundedness: int = Field(ge=1, le=5)
    correctness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    rationale: str


def judge(
    client: anthropic.Anthropic, question: str, context: str, answer_text: str
) -> JudgeScore:
    response = client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=2000,
        system=JUDGE_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": (
                    f"<question>{question}</question>\n\n"
                    f"<excerpts>\n{context}\n</excerpts>\n\n"
                    f"<answer>\n{answer_text}\n</answer>"
                ),
            }
        ],
        output_format=JudgeScore,
    )
    return response.parsed_output


def check_deterministic(case: dict, result) -> list[str]:
    """Return a list of failure descriptions (empty = pass)."""
    failures = []
    if case["category"] == "out_of_scope":
        if not result.not_addressed:
            failures.append("answered an out-of-scope question instead of declining")
        if result.unsupported_citations:
            failures.append(f"unsupported citations: {result.unsupported_citations}")
        return failures

    if not result.citations:
        failures.append("no citations in an in-scope answer")
    if result.unsupported_citations:
        failures.append(
            f"cited articles not in retrieved context: {result.unsupported_citations}"
        )
    expected = set(case["expected_articles"])
    if expected and not (expected & set(result.citations)):
        failures.append(
            f"none of the expected articles {sorted(expected, key=int)} cited "
            f"(cited: {result.citations})"
        )
    if result.not_addressed:
        failures.append("declined an answerable question")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer quality eval")
    parser.add_argument(
        "--limit", type=int, default=None, help="Run only the first N cases"
    )
    parser.add_argument(
        "--no-judge", action="store_true", help="Skip LLM-as-judge scoring"
    )
    args = parser.parse_args()

    cases = json.loads(GOLDEN_PATH.read_text())["cases"]
    if args.limit:
        # Interleave categories so a small --limit still covers all three
        by_cat: dict[str, list] = {}
        for c in cases:
            by_cat.setdefault(c["category"], []).append(c)
        interleaved = []
        while any(by_cat.values()) and len(interleaved) < args.limit:
            for cat in list(by_cat):
                if by_cat[cat] and len(interleaved) < args.limit:
                    interleaved.append(by_cat[cat].pop(0))
        cases = interleaved

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    rows = []
    for case in cases:
        result = answer(case["question"])
        failures = check_deterministic(case, result)

        row = {
            "id": case["id"],
            "category": case["category"],
            "citations": result.citations,
            "not_addressed": result.not_addressed,
            "deterministic_pass": not failures,
            "failures": failures,
            "answer": result.text,
        }
        if not args.no_judge:
            score = judge(
                client, case["question"], _format_context(result.chunks), result.text
            )
            row["judge"] = score.model_dump()

        rows.append(row)
        status = "✓" if not failures else "✗"
        judge_str = (
            f"  judge G{row['judge']['groundedness']}/C{row['judge']['correctness']}"
            f"/Cm{row['judge']['completeness']}"
            if "judge" in row
            else ""
        )
        print(
            f"{status} {case['id']:<12}{judge_str}"
            + (f"  {failures}" if failures else "")
        )

    n = len(rows)
    summary = {
        "cases": n,
        "generation_model": GENERATION_MODEL,
        "deterministic_pass_rate": sum(r["deterministic_pass"] for r in rows) / n,
    }
    if not args.no_judge:
        for metric in ("groundedness", "correctness", "completeness"):
            summary[f"judge_{metric}_mean"] = sum(r["judge"][metric] for r in rows) / n

    print("\n" + "=" * 50)
    for key, value in summary.items():
        print(f"{key}: {value if not isinstance(value, float) else f'{value:.3f}'}")

    RESULTS_PATH.mkdir(exist_ok=True)
    out = RESULTS_PATH / f"answers_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    try:
        main()
    finally:
        from app.retriever import _get_clients

        _, qdrant = _get_clients()
        qdrant.close()
