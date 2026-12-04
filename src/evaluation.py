"""Score a retrieval run against labels the caller supplies.

Hit rates are computed only from those labels. This module does not embed a
benchmark result.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence


def _clean_strings(values: Optional[Sequence[Any]], field: str) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise ValueError(f"{field} must be a list of strings.")
    cleaned: List[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError(f"{field} must contain only strings.")
        text = " ".join(value.split())
        if text:
            cleaned.append(text)
    return cleaned


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _chunk_text(chunk: Any) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("page_content") or "")
    return str(getattr(chunk, "page_content", "") or "")


def _chunk_source(chunk: Any) -> str:
    if isinstance(chunk, dict):
        metadata = chunk.get("metadata") or {}
    else:
        metadata = getattr(chunk, "metadata", None) or {}
    source = metadata.get("source") if isinstance(metadata, dict) else None
    return str(source or "")


def load_questions(path: str) -> List[Dict[str, Any]]:
    """Load a JSON list of labeled questions.

    Each item needs `question` and at least one of `expected_keywords` or
    `expected_sources`.
    """
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list) or not payload:
        raise ValueError("Question file must be a non-empty JSON list.")

    questions: List[Dict[str, Any]] = []
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Question {index} must be an object.")
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Question {index} needs a non-empty 'question' string.")
        keywords = _clean_strings(item.get("expected_keywords"), f"Question {index} expected_keywords")
        sources = _clean_strings(item.get("expected_sources"), f"Question {index} expected_sources")
        if not keywords and not sources:
            raise ValueError(
                f"Question {index} needs expected_keywords or expected_sources."
            )
        questions.append(
            {
                "question": " ".join(question.split()),
                "expected_keywords": keywords,
                "expected_sources": sources,
            }
        )
    return questions


def score_case(
    chunks: Sequence[Any],
    expected_keywords: Optional[Sequence[str]] = None,
    expected_sources: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Score one retrieved set.

    keyword_hit is true when every expected keyword appears somewhere in the
    retrieved text (case-insensitive). Keywords may be spread across chunks.
    source_hit is true when any retrieved chunk's source filename is expected.
    A metric is null when that label was not provided.
    """
    keywords = _clean_strings(expected_keywords, "expected_keywords")
    sources = _clean_strings(expected_sources, "expected_sources")
    blob = _normalize("\n".join(_chunk_text(chunk) for chunk in chunks))
    found_sources = {_chunk_source(chunk) for chunk in chunks}

    keyword_hit: Optional[bool]
    if keywords:
        keyword_hit = all(_normalize(keyword) in blob for keyword in keywords)
    else:
        keyword_hit = None

    source_hit: Optional[bool]
    if sources:
        source_hit = any(source in found_sources for source in sources)
    else:
        source_hit = None

    return {
        "keyword_hit": keyword_hit,
        "source_hit": source_hit,
        "retrieved": len(list(chunks)),
    }


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    def _rate(key: str) -> Dict[str, Any]:
        counted = [row[key] for row in rows if row.get(key) is not None]
        hits = sum(1 for flag in counted if flag)
        return {
            "hits": hits,
            "total": len(counted),
            "rate": (hits / len(counted)) if counted else None,
        }

    return {
        "questions": len(list(rows)),
        "keyword": _rate("keyword_hit"),
        "source": _rate("source_hit"),
    }


def format_summary(summary: Dict[str, Any]) -> str:
    def _line(label: str, block: Dict[str, Any]) -> str:
        if not block["total"]:
            return f"{label}: not labeled"
        return f"{label}: {block['hits']}/{block['total']} ({block['rate']:.3f})"

    return "\n".join(
        [
            f"Questions: {summary['questions']}",
            _line("Keyword hits", summary["keyword"]),
            _line("Source hits", summary["source"]),
        ]
    )
