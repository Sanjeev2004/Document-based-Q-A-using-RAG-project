import os

from dotenv import load_dotenv

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

# Served on the Hugging Face Inference Providers router. The previous code
# default (Meta-Llama-3-70B) and the old .env example (Mistral-7B-Instruct-v0.2)
# are not on that router. Override HUGGINGFACE_MODEL if this id is unavailable.
_DEFAULT_CHAT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def parse_positive_int(name: str, raw: str, *, allow_zero: bool = False) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if allow_zero and value < 0:
        raise ValueError(f"{name} must be zero or positive, got {value}")
    if not allow_zero and value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def parse_non_negative_float(name: str, raw: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{name} must be zero or positive, got {value}")
    return value


def resolve_project_path(raw: str) -> str:
    """Resolve a configured path from the repository root, not the shell cwd."""
    if os.path.isabs(raw):
        return os.path.normpath(raw)
    return os.path.normpath(os.path.join(_PROJECT_ROOT, raw))


HUGGINGFACE_API_KEY = _env_str("HUGGINGFACE_API_KEY", "") or _env_str("HF_TOKEN", "")
HUGGINGFACE_MODEL = _env_str("HUGGINGFACE_MODEL", _DEFAULT_CHAT_MODEL)

EMBEDDING_MODEL = _env_str("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = _env_str("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

CHROMA_PERSIST_DIRECTORY = resolve_project_path(
    _env_str("CHROMA_PERSIST_DIRECTORY", os.path.join("data", "chroma_db"))
)

CHUNK_SIZE = parse_positive_int("CHUNK_SIZE", _env_str("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = parse_positive_int(
    "CHUNK_OVERLAP", _env_str("CHUNK_OVERLAP", "100"), allow_zero=True
)
if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        f"CHUNK_OVERLAP ({CHUNK_OVERLAP}) must be smaller than CHUNK_SIZE ({CHUNK_SIZE})."
    )

TOP_K = parse_positive_int("TOP_K", _env_str("TOP_K", "10"))
RERANK_TOP_K = parse_positive_int("RERANK_TOP_K", _env_str("RERANK_TOP_K", "3"))

BM25_WEIGHT = parse_non_negative_float("BM25_WEIGHT", _env_str("BM25_WEIGHT", "0.3"))
VECTOR_WEIGHT = parse_non_negative_float("VECTOR_WEIGHT", _env_str("VECTOR_WEIGHT", "0.7"))
if BM25_WEIGHT == 0 and VECTOR_WEIGHT == 0:
    raise ValueError("BM25_WEIGHT and VECTOR_WEIGHT cannot both be zero.")

# Fixed Reciprocal Rank Fusion constant (Cormack et al.). Not tuned on a labeled set.
RRF_K = 60

DATA_DIR = os.path.join(_PROJECT_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
