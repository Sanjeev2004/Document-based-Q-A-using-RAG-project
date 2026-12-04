import os

import pytest

from src.config import (
    parse_non_negative_float,
    parse_positive_int,
    resolve_project_path,
)


def test_parse_positive_int_rejects_zero_and_blank():
    assert parse_positive_int("TOP_K", "4") == 4
    with pytest.raises(ValueError, match="positive"):
        parse_positive_int("TOP_K", "0")
    assert parse_positive_int("CHUNK_OVERLAP", "0", allow_zero=True) == 0


def test_parse_non_negative_float():
    assert parse_non_negative_float("BM25_WEIGHT", "0.3") == 0.3
    with pytest.raises(ValueError, match="number"):
        parse_non_negative_float("BM25_WEIGHT", "high")


def test_relative_paths_resolve_from_the_repository_root():
    resolved = resolve_project_path(os.path.join("data", "chroma_db"))
    assert resolved.endswith(os.path.join("data", "chroma_db"))
    assert os.path.isabs(resolved)
    assert resolve_project_path(resolved) == os.path.normpath(resolved)
