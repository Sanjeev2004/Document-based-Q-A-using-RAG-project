import inspect
from typing import Any, Dict, List, Optional

from huggingface_hub import InferenceClient

from src.config import HUGGINGFACE_API_KEY, HUGGINGFACE_MODEL
from src.retrieval import get_retriever, reset_retriever


class RAGGenerator:
    """Answer a question from retrieved chunks, or abstain when nothing was retrieved."""

    def __init__(self):
        self.llm = self._initialize_llm()
        self.retriever = get_retriever()

    def _initialize_llm(self):
        if not HUGGINGFACE_API_KEY:
            raise ValueError(
                "HUGGINGFACE_API_KEY or HF_TOKEN is required. Set it in .env."
            )
        print(f"Initializing LLM: {HUGGINGFACE_MODEL}")
        return InferenceClient(api_key=HUGGINGFACE_API_KEY)

    def _generate_text(self, prompt: str) -> str:
        if hasattr(self.llm, "chat_completion"):
            try:
                response = self.llm.chat_completion(
                    model=HUGGINGFACE_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=512,
                    temperature=0.1,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Hugging Face chat completion failed for "
                    f"{HUGGINGFACE_MODEL}. Confirm that the token has Inference "
                    "Providers access and that HUGGINGFACE_MODEL is a chat model "
                    "enabled for the account."
                ) from exc
            text = response.choices[0].message.content if response and response.choices else ""
            return text or "I couldn't generate an answer at the moment."

        if hasattr(self.llm, "invoke"):
            response = self.llm.invoke(prompt)
            return response if isinstance(response, str) else str(response)

        return "I couldn't generate an answer at the moment."

    def _retrieve(self, question: str, source_filter: Optional[List[str]]):
        retrieve = self.retriever.get_relevant_documents
        try:
            parameters = inspect.signature(retrieve).parameters
        except (TypeError, ValueError):
            parameters = {}
        accepts_filter = "source_filter" in parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if accepts_filter:
            return retrieve(question, source_filter=source_filter)
        return retrieve(question)

    def answer_question(
        self, question: str, source_filter: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Generate an answer grounded in retrieved chunks."""
        if not isinstance(question, str) or not question.strip():
            return {
                "answer": "Please enter a non-empty question.",
                "source_documents": [],
            }

        question = question.strip()
        retrieved_docs = self._retrieve(question, source_filter)
        if not retrieved_docs:
            return {
                "answer": "I couldn't find relevant information in the indexed documents.",
                "source_documents": [],
            }

        context_parts = []
        source_docs = []
        for index, doc in enumerate(retrieved_docs):
            content = getattr(doc, "page_content", "") or ""
            metadata = getattr(doc, "metadata", {}) or {}
            source = metadata.get("source", "Unknown")
            page = metadata.get("page", "Unknown")
            context_parts.append(
                f"Document {index + 1} [Source: {source}, Page: {page}]:\n{content}"
            )
            source_docs.append({"page_content": content, "metadata": metadata})

        full_prompt = f"""You are an assistant that answers only from the retrieved context.

Rules:
1. If the answer is not in the context, say "I don't know based on the provided documents."
2. Do not use outside knowledge.
3. Cite the source and page when they are present, for example [Source: doc.pdf, Page: 5].

Context:
{chr(10).join(context_parts)}

Question: {question}

Answer:"""

        return {
            "answer": self._generate_text(full_prompt),
            "source_documents": source_docs,
        }


_generator_instance = None


def get_generator():
    global _generator_instance
    if _generator_instance is None:
        _generator_instance = RAGGenerator()
    return _generator_instance


def reset_generator():
    global _generator_instance
    _generator_instance = None
    reset_retriever()
