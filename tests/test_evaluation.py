import json
import os

import pytest

from src import evaluate
from src.evaluation import format_summary, load_questions, score_case, summarize


def _write_questions(tmp_path, payload):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_keyword_hit_can_span_chunks_and_ignores_case():
    chunks = [
        {"page_content": "The lab owns a Mass   Spectrometer.", "metadata": {"source": "lab.pdf"}},
        {"page_content": "It was calibrated in 2024.", "metadata": {"source": "lab.pdf"}},
    ]
    scored = score_case(chunks, ["mass spectrometer", "2024"], ["other.pdf"])
    assert scored["keyword_hit"] is True
    assert scored["source_hit"] is False


def test_missing_keyword_is_a_miss_and_unlabeled_metric_is_null():
    chunks = [{"page_content": "only alpha", "metadata": {"source": "a.pdf"}}]
    scored = score_case(chunks, ["alpha", "beta"], None)
    assert scored["keyword_hit"] is False
    assert scored["source_hit"] is None


def test_summarize_skips_unlabeled_metrics():
    summary = summarize(
        [
            {"keyword_hit": True, "source_hit": None},
            {"keyword_hit": False, "source_hit": None},
        ]
    )
    assert summary["keyword"] == {"hits": 1, "total": 2, "rate": 0.5}
    assert summary["source"]["rate"] is None
    text = format_summary(summary)
    assert "Keyword hits: 1/2 (0.500)" in text
    assert "Source hits: not labeled" in text


def test_load_questions_rejects_missing_labels(tmp_path):
    path = _write_questions(tmp_path, [{"question": "Hi"}])
    with pytest.raises(ValueError, match="expected_keywords or expected_sources"):
        load_questions(str(path))


def test_validate_only_does_not_load_the_retriever(tmp_path, capsys, monkeypatch):
    path = _write_questions(
        tmp_path,
        [
            {
                "question": "Where is the lab?",
                "expected_keywords": ["spectrometer"],
                "expected_sources": ["lab.pdf"],
            }
        ],
    )

    def _boom():
        raise AssertionError("retriever should not load")

    monkeypatch.setattr("src.retrieval.get_retriever", _boom, raising=False)
    assert evaluate.main([str(path), "--validate-only"]) == 0
    assert "Valid labeled questions: 1" in capsys.readouterr().out


def test_invalid_question_file_returns_exit_code(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text("{", encoding="utf-8")
    assert evaluate.main([str(path), "--validate-only"]) == 1
    assert "Invalid question file" in capsys.readouterr().out


def test_checked_in_example_file_is_valid():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "data", "eval_questions.example.json")
    questions = load_questions(path)
    assert questions
    assert questions[0]["question"]
    assert questions[0]["expected_keywords"] or questions[0]["expected_sources"]
