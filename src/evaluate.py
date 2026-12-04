"""Score the local retriever against a labeled question file.

Validation does not load embedding or reranker weights. A live run prints hit
rates for that file only.

    python -m src.evaluate data/eval_questions.example.json --validate-only
    python -m src.evaluate data/eval_questions.example.json
"""

from __future__ import annotations

import argparse
import os
import sys

if __package__ in (None, ""):
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)

from src.evaluation import format_summary, load_questions, score_case, summarize


def _mark(flag: bool | None) -> str:
    if flag is None:
        return "n/a"
    return "hit" if flag else "miss"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score retrieval against a labeled question file."
    )
    parser.add_argument("questions", help="JSON list of labeled questions.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Check the question file and exit without loading models.",
    )
    args = parser.parse_args(argv)

    try:
        questions = load_questions(args.questions)
    except (OSError, ValueError) as exc:
        print(f"Invalid question file: {exc}")
        return 1

    if args.validate_only:
        print(f"Valid labeled questions: {len(questions)}")
        return 0

    try:
        from src.retrieval import get_retriever

        retriever = get_retriever()
    except Exception as exc:
        print(f"Could not start the retriever: {exc}")
        return 1

    rows = []
    for item in questions:
        try:
            docs = retriever.get_relevant_documents(item["question"])
        except Exception as exc:
            print(f"Retrieval failed for {item['question']!r}: {exc}")
            return 1
        scored = score_case(docs, item["expected_keywords"], item["expected_sources"])
        scored["question"] = item["question"]
        rows.append(scored)
        print(
            f"- {item['question']} | keywords {_mark(scored['keyword_hit'])} "
            f"| sources {_mark(scored['source_hit'])} | chunks {scored['retrieved']}"
        )

    print(format_summary(summarize(rows)))
    print("These rates describe this file and the current index only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
