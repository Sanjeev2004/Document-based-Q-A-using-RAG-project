import pytest
from langchain_core.documents import Document

from src.generator import RAGGenerator


class _FakeLLM:
    def invoke(self, prompt: str) -> str:
        return "mocked-answer"


class _FakeRetriever:
    def __init__(self, docs):
        self._docs = docs

    def get_relevant_documents(self, query: str):
        return self._docs


def _build_generator(docs):
    generator = RAGGenerator.__new__(RAGGenerator)
    generator.llm = _FakeLLM()
    generator.retriever = _FakeRetriever(docs)
    return generator


def test_answer_question_rejects_empty_input():
    generator = _build_generator([])
    result = generator.answer_question("   ")
    assert result["source_documents"] == []
    assert "non-empty question" in result["answer"]


class _BoomLLM:
    def chat_completion(self, **kwargs):
        raise AssertionError("LLM should not be called without context")

    def invoke(self, prompt: str) -> str:
        raise AssertionError("LLM should not be called without context")


class _FilterRetriever:
    def __init__(self, docs):
        self._docs = docs
        self.filters = []

    def get_relevant_documents(self, query: str, source_filter=None):
        self.filters.append(source_filter)
        if source_filter == ["explode.pdf"]:
            raise TypeError("retriever bug")
        return self._docs


def test_empty_retrieval_does_not_call_the_llm():
    generator = _build_generator([])
    generator.llm = _BoomLLM()
    result = generator.answer_question("What is the duration?")
    assert result["source_documents"] == []
    assert "couldn't find" in result["answer"]


def test_source_filter_is_forwarded():
    retriever = _FilterRetriever([])
    generator = _build_generator([])
    generator.retriever = retriever
    generator.answer_question("Where is it?", source_filter=["a.pdf"])
    assert retriever.filters == [["a.pdf"]]


def test_typeerror_inside_retriever_is_not_swallowed():
    generator = _build_generator([])
    generator.retriever = _FilterRetriever([])
    with pytest.raises(TypeError, match="retriever bug"):
        generator.answer_question("Where is it?", source_filter=["explode.pdf"])


def test_chat_completion_errors_name_the_model(monkeypatch):
    class _FailingLLM:
        def chat_completion(self, **kwargs):
            raise RuntimeError("router rejected the model")

    monkeypatch.setattr("src.generator.HUGGINGFACE_MODEL", "example/not-a-real-model")
    generator = _build_generator(
        [
            Document(
                page_content="The contract duration is 12 months.",
                metadata={"source": "contract.pdf", "page": 2},
            )
        ]
    )
    generator.llm = _FailingLLM()
    with pytest.raises(RuntimeError, match="example/not-a-real-model"):
        generator.answer_question("What is the duration?")


def test_answer_question_returns_structured_response():
    docs = [
        Document(
            page_content="The contract duration is 12 months.",
            metadata={"source": "contract.pdf", "page": 2},
        )
    ]
    generator = _build_generator(docs)
    result = generator.answer_question("What is the duration?")

    assert result["answer"] == "mocked-answer"
    assert len(result["source_documents"]) == 1
    assert result["source_documents"][0]["metadata"]["source"] == "contract.pdf"
