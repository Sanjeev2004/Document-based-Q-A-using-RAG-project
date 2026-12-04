from health_check import CheckResult, check_env, run_checks


def test_missing_key_fails_only_when_generation_is_required(monkeypatch):
    monkeypatch.setattr("health_check.HUGGINGFACE_API_KEY", "")
    assert check_env(require_key=True).status == "fail"
    assert check_env(require_key=False).status == "skip"


def test_skip_llm_is_labeled_skip_not_pass(monkeypatch):
    monkeypatch.setattr("health_check.HUGGINGFACE_API_KEY", "")
    monkeypatch.setattr(
        "health_check.check_chroma",
        lambda: CheckResult("ChromaDB", "pass", "ok"),
    )
    results = {result.name: result for result in run_checks(skip_llm=True, repair_chroma=False)}
    assert results["Environment"].status == "skip"
    assert results["ChromaDB"].status == "pass"
    assert results["Hugging Face Model Access"].status == "skip"
    assert "does not prove" in results["Hugging Face Model Access"].detail
