from typing import List, Optional, Sequence

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import (
    BM25_WEIGHT,
    EMBEDDING_MODEL,
    RERANK_TOP_K,
    RERANKER_MODEL,
    RRF_K,
    TOP_K,
    VECTOR_WEIGHT,
)
from src.vectorstore import get_chroma_vectorstore


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Document]],
    weights: Optional[Sequence[float]] = None,
    k: int = RRF_K,
) -> List[Document]:
    """Fuse ranked lists with weighted Reciprocal Rank Fusion.

    `k` is the standard RRF constant (60), not a value tuned for this corpus.
    A weight list of the wrong length is ignored and every list counts equally.
    The first occurrence of a chunk in a list is the one that scores.
    """
    lists = [list(docs) for docs in ranked_lists]
    if not lists:
        return []
    if weights is None or len(weights) != len(lists):
        used_weights = [1.0] * len(lists)
    else:
        used_weights = [float(weight) for weight in weights]

    scores: dict[str, float] = {}
    best: dict[str, Document] = {}
    for list_index, docs in enumerate(lists):
        weight = used_weights[list_index]
        seen_in_list: set[str] = set()
        for rank, doc in enumerate(docs, start=1):
            key = doc.page_content
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            label = f"retriever_{list_index}"
            if key not in best:
                metadata = dict(doc.metadata or {})
                metadata["retriever_source"] = label
                best[key] = Document(page_content=doc.page_content, metadata=metadata)
            else:
                current = best[key].metadata.get("retriever_source", "")
                parts = [part for part in str(current).split(",") if part]
                if label not in parts:
                    parts.append(label)
                    best[key].metadata["retriever_source"] = ",".join(parts)

    fused: List[Document] = []
    for key, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        best[key].metadata["rrf_score"] = float(score)
        fused.append(best[key])
    return fused


class SimpleEnsembleRetriever(BaseRetriever):
    """Weighted hybrid of the retrievers passed in, fused with RRF."""

    retrievers: List[BaseRetriever]
    weights: Optional[List[float]] = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        ranked_lists = []
        for retriever in self.retrievers:
            docs = retriever.invoke(query) or []
            ranked_lists.append(list(docs))
        return reciprocal_rank_fusion(ranked_lists, weights=self.weights)


class SafeCrossEncoderReranker:
    """Rerank with `.score()` or `.predict()`, and keep input order if scoring fails."""

    def __init__(self, model, top_n: int = 3):
        self.model = model
        self.top_n = top_n

    def compress_documents(self, documents: List[Document], query: str) -> List[Document]:
        if not documents:
            return []

        pairs = [[query, doc.page_content] for doc in documents]
        try:
            if hasattr(self.model, "score"):
                scores = list(self.model.score(pairs))
            elif hasattr(self.model, "predict"):
                scores = list(self.model.predict(pairs))
            else:
                print(f"[Reranker Warning] Model {type(self.model)} has neither score() nor predict().")
                return documents[: self.top_n]
        except Exception as exc:
            print(f"[Reranker Error] Scoring failed: {exc}")
            return documents[: self.top_n]

        if len(scores) != len(documents):
            print(
                "[Reranker Warning] Score count does not match documents "
                f"({len(scores)} vs {len(documents)})."
            )
            return documents[: self.top_n]

        try:
            ordered = sorted(
                zip(documents, scores, strict=True),
                key=lambda item: float(item[1]),
                reverse=True,
            )
        except (TypeError, ValueError) as exc:
            print(f"[Reranker Error] Scores were not numeric: {exc}")
            return documents[: self.top_n]

        top_docs = []
        for doc, score in ordered[: self.top_n]:
            if not doc.metadata:
                doc.metadata = {}
            doc.metadata["score"] = float(score)
            top_docs.append(doc)
        return top_docs


class AdvancedRetriever:
    """Hybrid search (BM25 + vector) with cross-encoder reranking."""

    def __init__(self):
        print("Initializing AdvancedRetriever...")
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vectorstore = get_chroma_vectorstore(self.embeddings, allow_repair=True)
        self.base_retriever = None
        self.reranker = None
        self._initialize_retrievers()

    def _initialize_retrievers(self):
        vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": TOP_K})

        bm25_retriever = None
        try:
            collection_data = self.vectorstore.get() or {}
            texts = collection_data.get("documents") or []
            metadatas = collection_data.get("metadatas")
            if not texts:
                print("ChromaDB is empty. BM25 retriever skipped.")
            else:
                if not metadatas or len(metadatas) != len(texts):
                    metadatas = [{} for _ in texts]
                docs = [
                    Document(page_content=text or "", metadata=metadata or {})
                    for text, metadata in zip(texts, metadatas, strict=True)
                    if (text or "").strip()
                ]
                if docs:
                    print(f"Initializing BM25 retriever with {len(docs)} documents.")
                    bm25_retriever = BM25Retriever.from_documents(docs)
                    bm25_retriever.k = TOP_K
                else:
                    print("ChromaDB has no text. BM25 retriever skipped.")
        except Exception as exc:
            print(f"Error initializing BM25: {exc}")

        if bm25_retriever:
            print("Using weighted Reciprocal Rank Fusion (BM25 + vector).")
            self.base_retriever = SimpleEnsembleRetriever(
                retrievers=[bm25_retriever, vector_retriever],
                weights=[BM25_WEIGHT, VECTOR_WEIGHT],
            )
        else:
            print("Using vector-only retriever.")
            self.base_retriever = vector_retriever

        print(f"Initializing cross-encoder reranker: {RERANKER_MODEL}")
        model = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
        self.reranker = SafeCrossEncoderReranker(model=model, top_n=RERANK_TOP_K)

    def _filter_by_sources(
        self, docs: List[Document], source_filter: Optional[List[str]]
    ) -> List[Document]:
        if not source_filter:
            return docs
        allowed = {source for source in source_filter if isinstance(source, str) and source.strip()}
        if not allowed:
            return docs
        return [doc for doc in docs if (doc.metadata or {}).get("source") in allowed]

    def _rerank(self, documents: List[Document], query: str) -> List[Document]:
        reranker = getattr(self, "reranker", None)
        if reranker is None:
            return documents[:RERANK_TOP_K]
        return reranker.compress_documents(documents, query)

    def get_relevant_documents(
        self, query: str, source_filter: Optional[List[str]] = None
    ) -> List[Document]:
        """Retrieve candidates, optionally keep named files, then rerank.

        The filename filter runs before reranking. Filtering only the reranked
        top-k can drop every chunk from the requested file.
        """
        print(f"Retrieving for query: {query}")
        try:
            candidates = self.base_retriever.invoke(query) or []
        except Exception as exc:
            print(f"!!! Error in base retrieval: {exc}")
            return []

        candidates = self._filter_by_sources(list(candidates), source_filter)
        try:
            return self._rerank(candidates, query)
        except Exception as exc:
            print(f"!!! Error in reranking: {exc}")
            return candidates[:RERANK_TOP_K]


_retriever_instance = None


def get_retriever():
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = AdvancedRetriever()
    return _retriever_instance


def reset_retriever():
    global _retriever_instance
    _retriever_instance = None
