import os

import src.vectorstore as vectorstore
from src.vectorstore import _is_recoverable_chroma_error, repair_chroma_directory


def test_recoverable_chroma_errors_match_known_failures():
    assert _is_recoverable_chroma_error(RuntimeError("pyo3_runtime.PanicException"))
    assert _is_recoverable_chroma_error(RuntimeError("range start index 10 out of range"))
    assert _is_recoverable_chroma_error(
        RuntimeError("Could not connect to tenant default_tenant")
    )
    assert not _is_recoverable_chroma_error(RuntimeError("permission denied"))


def test_repair_moves_the_directory_aside(tmp_path, monkeypatch):
    source = tmp_path / "chroma_db"
    source.mkdir()
    (source / "marker.txt").write_text("keep", encoding="utf-8")
    monkeypatch.setattr(vectorstore, "CHROMA_PERSIST_DIRECTORY", str(source))

    backup = repair_chroma_directory()

    assert os.path.isdir(source)
    assert os.listdir(source) == []
    assert os.path.isfile(os.path.join(backup, "marker.txt"))
