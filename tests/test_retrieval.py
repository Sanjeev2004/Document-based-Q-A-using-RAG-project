from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.retrieval import (
    AdvancedRetriever,
    SafeCrossEncoderReranker,
    SimpleEnsembleRetriever,
    reciprocal_rank_fusion,
)


class _ModelWithScore:
    def score(self, pairs):
        return [0.2, 0.9, 0.5]


class _ModelWithPredict:
    def predict(self, pairs):
        return [0.1, 0.8]


class _ShortScores:
    def score(self, pairs):
        return [0.2]


class _FailingRetriever:
    def invoke(self, query: str):
        raise RuntimeError("primary retrieval failed")


class _FallbackRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query: str):
        return self.docs


class _CaptureReranker:
    def __init__(self):
        self.seen = None

    def compress_documents(self, documents, query):
        self.seen = list(documents)
        return documents[:1]


class _FailingReranker:
    def compress_documents(self, documents, query):
        raise RuntimeError("rerank failed")


class _StaticRetriever(BaseRetriever):
    docs: list

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ):
        return self.docs


def test_safe_cross_encoder_reranker_uses_score_and_orders_by_relevance():
    docs = [
        Document(page_content="doc-a", metadata={}),
        Document(page_content="doc-b", metadata={}),
        Document(page_content="doc-c", metadata={}),
    ]
    reranker = SafeCrossEncoderReranker(model=_ModelWithScore(), top_n=2)
    top_docs = reranker.compress_documents(docs, "query")

    assert len(top_docs) == 2
    assert top_docs[0].page_content == "doc-b"
    assert top_docs[0].metadata["score"] == 0.9


def test_reranker_uses_predict_when_score_is_missing():
    docs = [
        Document(page_content="low", metadata={}),
        Document(page_content="high", metadata={}),
    ]
    top_docs = SafeCrossEncoderReranker(model=_ModelWithPredict(), top_n=1).compress_documents(
        docs, "query"
    )
    assert [doc.page_content for doc in top_docs] == ["high"]


def test_reranker_keeps_input_order_when_score_count_mismatches():
    docs = [
        Document(page_content="a", metadata={}),
        Document(page_content="b", metadata={}),
    ]
    top_docs = SafeCrossEncoderReranker(model=_ShortScores(), top_n=2).compress_documents(
        docs, "query"
    )
    assert [doc.page_content for doc in top_docs] == ["a", "b"]
    assert "score" not in top_docs[0].metadata


def test_rerank_failure_returns_base_candidates():
    docs = [Document(page_content="fallback", metadata={"source": "x.pdf"})]
    retriever = AdvancedRetriever.__new__(AdvancedRetriever)
    retriever.base_retriever = _FallbackRetriever(docs)
    retriever.reranker = _FailingReranker()

    found = retriever.get_relevant_documents("anything")
    assert [doc.page_content for doc in found] == ["fallback"]


def test_base_retrieval_failure_returns_empty():
    retriever = AdvancedRetriever.__new__(AdvancedRetriever)
    retriever.base_retriever = _FailingRetriever()
    retriever.reranker = _FailingReranker()
    assert retriever.get_relevant_documents("anything") == []


def test_advanced_retriever_source_filter_applies():
    docs = [
        Document(page_content="a", metadata={"source": "new.pdf"}),
        Document(page_content="b", metadata={"source": "old.pdf"}),
    ]
    retriever = AdvancedRetriever.__new__(AdvancedRetriever)
    filtered = retriever._filter_by_sources(docs, ["new.pdf"])
    assert len(filtered) == 1
    assert filtered[0].metadata["source"] == "new.pdf"


def test_source_filter_runs_before_rerank():
    docs = [
        Document(page_content="old-high", metadata={"source": "old.pdf"}),
        Document(page_content="new-low", metadata={"source": "new.pdf"}),
    ]
    retriever = AdvancedRetriever.__new__(AdvancedRetriever)
    retriever.base_retriever = _FallbackRetriever(docs)
    reranker = _CaptureReranker()
    retriever.reranker = reranker

    found = retriever.get_relevant_documents("q", source_filter=["new.pdf"])
    assert [doc.page_content for doc in reranker.seen] == ["new-low"]
    assert [doc.page_content for doc in found] == ["new-low"]


def test_reciprocal_rank_fusion_uses_weights():
    shared = Document(page_content="shared", metadata={})
    bm25_only = Document(page_content="bm25-only", metadata={})
    vector_only = Document(page_content="vector-only", metadata={})
    fused = reciprocal_rank_fusion(
        [[shared, bm25_only], [shared, vector_only]],
        weights=[0.3, 0.7],
    )
    assert [doc.page_content for doc in fused] == ["shared", "vector-only", "bm25-only"]
    assert fused[0].metadata["rrf_score"] > fused[1].metadata["rrf_score"]
    assert "retriever_0" in fused[0].metadata["retriever_source"]
    assert "retriever_1" in fused[0].metadata["retriever_source"]


def test_reciprocal_rank_fusion_empty():
    assert reciprocal_rank_fusion([]) == []


def test_ensemble_retriever_calls_weighted_fusion():
    low = Document(page_content="from-low-weight", metadata={})
    high = Document(page_content="from-high-weight", metadata={})
    ensemble = SimpleEnsembleRetriever(
        retrievers=[_StaticRetriever(docs=[low]), _StaticRetriever(docs=[high])],
        weights=[0.1, 0.9],
    )
    fused = ensemble.invoke("query")
    assert [doc.page_content for doc in fused] == ["from-high-weight", "from-low-weight"]
