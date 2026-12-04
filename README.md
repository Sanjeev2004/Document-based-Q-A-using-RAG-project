# Document Based Q&A with RAG

[![CI](https://github.com/Sanjeev2004/Document-based-Q-A-using-RAG-project/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanjeev2004/Document-based-Q-A-using-RAG-project/actions/workflows/ci.yml)

Local question answering over PDFs. The app retrieves evidence with a hybrid index, reranks it, and asks a Hugging Face chat model to answer with source and page citations. Retrieval runs on this machine. Generation calls the Hugging Face Inference Providers router and spends that account's credits. This repository does not publish a quality score.

## Problem

Reading a long PDF to answer one question is slow, and a chat model with no documents will invent details. This project indexes the PDF locally and only sends the retrieved chunks to the model, along with a prompt that tells it to abstain when the chunks do not contain the answer. If retrieval returns nothing, the model is not called.

## Features

- Ingest one PDF or a batch from the Streamlit UI, or one PDF from the command line.
- Page text comes from `pdfplumber`. Scanned pages with no text layer are rejected. There is no OCR.
- Semantic chunking, with a recursive character splitter (`CHUNK_SIZE` / `CHUNK_OVERLAP`) when semantic chunking fails or returns nothing.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, stored in a local ChromaDB collection.
- Hybrid retrieval: BM25 plus vector search, fused with weighted Reciprocal Rank Fusion (`k = 60`).
- Cross-encoder reranking with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Optional filename filter, applied before reranking, for files ingested in the current UI session.
- Citations show filename, page, chunk text, and the rerank score when the reranker produced one.
- Health check for the API token, the Chroma directory, and a live model call. `--skip-llm` does not mark the model check as passed.
- Re-ingesting a filename replaces that file's chunks. A known Chroma corruption error can be moved aside with `--repair-chroma`.

## Architecture

```mermaid
flowchart TD
    A[PDF upload or CLI path] --> B[pdfplumber page text]
    B --> C[Semantic chunker]
    C -->|failure or empty| D[Recursive splitter]
    C --> E[MiniLM embeddings]
    D --> E
    E --> F[ChromaDB on disk]
    Q[Question] --> V[Vector search]
    Q --> BM[BM25 over stored chunks]
    F --> V
    F --> BM
    V --> RRF[Weighted reciprocal rank fusion]
    BM --> RRF
    RRF --> FLT{Filename filter set?}
    FLT -->|yes| KEEP[Keep those filenames]
    FLT -->|no| RR
    KEEP --> RR[Cross-encoder rerank]
    RR --> P[Prompt with source and page]
    P --> LLM[Hugging Face chat completion]
    LLM --> UI[Answer and evidence]
```

```text
PDF -> page text -> chunks -> embeddings -> ChromaDB
Question -> vector + BM25 -> RRF -> optional filename filter -> rerank -> cited answer
```

`CHUNK_SIZE` and `CHUNK_OVERLAP` are not inputs to the semantic chunker. They are the fallback window. `BM25_WEIGHT` and `VECTOR_WEIGHT` are the RRF weights (BM25 first, vector second). `k = 60` is the usual RRF constant. None of these values were tuned on a labeled set.

## Tech stack

| Piece | Choice |
| --- | --- |
| UI | Streamlit |
| PDF text | pdfplumber |
| Chunking | LangChain `SemanticChunker`, fallback `RecursiveCharacterTextSplitter` |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Lexical search | rank-bm25 |
| Vector store | ChromaDB via langchain-chroma, persisted under `data/chroma_db` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generation | `huggingface_hub.InferenceClient.chat_completion` |
| Tests | pytest |
| Lint | ruff |

Python 3.11 or newer. Direct dependencies are pinned in `requirements.txt`. Ruff is pinned in `requirements-dev.txt`.

## Setup

From the repository root:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Lint and tests also need:

```bash
pip install -r requirements-dev.txt
```

`install.bat` and `install.ps1` run the runtime install on Windows.

### Environment

Copy `.env.example` to `.env`. Relative paths in that file are resolved from the repository root, not from the shell's current directory.

| Variable | Role |
| --- | --- |
| `HUGGINGFACE_API_KEY` | Token with Inference Providers access. `HF_TOKEN` is used when this is empty. |
| `HUGGINGFACE_MODEL` | Chat model id. Default: `deepseek-ai/DeepSeek-V4.1-Flash`. |
| `EMBEDDING_MODEL` | Local embedding model. |
| `RERANKER_MODEL` | Local cross-encoder. |
| `CHROMA_PERSIST_DIRECTORY` | Chroma directory. Default: `data/chroma_db`. |
| `TOP_K` | Chunks requested from each retriever before fusion. |
| `RERANK_TOP_K` | Chunks kept after reranking. |
| `BM25_WEIGHT`, `VECTOR_WEIGHT` | RRF weights. |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Fallback splitter only. Overlap must be smaller than size. |

The default chat model is the one used in the [Hugging Face InferenceClient guide](https://huggingface.co/docs/huggingface_hub/guides/inference). It is on the public [router model list](https://router.huggingface.co/v1/models). The previous code default, `meta-llama/Meta-Llama-3-70B-Instruct`, is not on that list. The previous example, `mistralai/Mistral-7B-Instruct-v0.2`, is listed with no providers, so a chat call to it fails. If the default model is rejected, pick another id from the router and set `HUGGINGFACE_MODEL`. Creating the token and accepting any model license is done in the Hugging Face account settings. This app cannot do that for you.

The first retrieval run downloads the embedding and reranker weights from the Hub. That download does not use the chat API. A token is not required for it, but the Hub can rate-limit anonymous downloads.

## Run

```bash
python health_check.py --skip-llm
python -m src.ingestion data/SANJEEV_KUMAR_2K22CO408.pdf
streamlit run app.py
```

`data/SANJEEV_KUMAR_2K22CO408.pdf` is a résumé included so ingestion has a file to try. It is not a benchmark corpus.

`python src/ingestion.py <pdf>` also works from the repository root. Open `http://localhost:8501` if the browser does not.

In the UI:

1. Upload one or more PDFs. "Replace old index" clears the collection before ingesting.
2. Click "Ingest Files", then "Start Engine". Ingestion drops the cached retriever so the next start sees the new chunks.
3. Ask a question. "Use latest uploaded files only" limits retrieval to filenames ingested in this browser session. If that list is empty, the app asks you to upload or to turn the option off. It does not silently search the whole index.

Check the chat model only when `.env` has a real token:

```bash
python health_check.py
```

`--repair-chroma` moves a directory that fails the known corruption checks to a sibling folder named with a timestamp. It does not restore the old vectors. Re-ingest after using it.

## Evaluate retrieval

`src/evaluation.py` scores whatever labeled file you pass. It does not contain a saved accuracy number.

```bash
python -m src.evaluate data/eval_questions.example.json --validate-only
python -m src.evaluate data/eval_questions.example.json
```

`--validate-only` checks the JSON and does not load models. A live run loads the retriever, prints a keyword hit and a source hit for each question, and prints the rates for that file. Keyword hit means every expected keyword appears somewhere in the retrieved text. Source hit means any retrieved chunk's filename is one of the expected filenames. Questions without one of those labels are omitted from that rate.

`data/eval_questions.example.json` is a template. The keyword in it is a placeholder, so a live run against the sample PDF should miss until you replace it with a phrase copied from the document. A miss on that file is not a measured score for the system.

## Tests

```bash
ruff check .
pytest -q
```

The tests do not download embedding weights or call the chat API. They cover fusion weights, reranker ordering, the filename filter running before rerank, ingestion guards, the chunking fallback, evaluation arithmetic, config parsing, Chroma directory repair, and the health check's skip status.

GitHub Actions (`.github/workflows/ci.yml`) runs ruff and pytest on Python 3.11 for pushes to `main` and for pull requests.

## Limitations

- The abstain instruction is a prompt. The chat model can ignore it. Empty retrieval is the only case where the app skips the call itself.
- No faithfulness checker, no judged answer set, and no latency or quality number is checked in with this code.
- Hybrid weights and `RRF_K` are fixed defaults.
- The filename filter is the current Streamlit session's upload list, not a timestamp and not a metadata query.
- BM25 is built from the chunks in memory when the retriever starts. Restart the engine after ingestion. The UI does this. A long-running process that ingested through another process will not see those chunks until it is recreated.
- MiniLM and the MS MARCO cross-encoder are English-oriented general models.
- One local Chroma directory, no authentication, no multi-user isolation.
- Re-ingest deletes by filename, then inserts. Two different PDFs with the same filename overwrite each other.
- Chroma metadata stores the filename and page. It does not store the machine path of the upload.
- There is no `LICENSE` file yet. Add one before treating the repository as open source.

## Future work

- OCR for scanned PDFs.
- Metadata filters other than filename.
- Multi-turn memory.
- A real labeled question file and a repeatable eval job. The scorer is already there. The labels are not.
- A container build. There is no Docker setup in this repository.

## Project layout

```text
app.py                 Streamlit UI
health_check.py        Token, Chroma, and model checks
src/config.py          Paths and environment
src/ingestion.py       PDF load, chunk, upsert
src/retrieval.py       Hybrid fusion and reranking
src/generator.py       Prompt and chat completion
src/evaluation.py      Hit-rate arithmetic
src/evaluate.py        CLI for a labeled question file
src/vectorstore.py     Chroma open and repair
tests/                 Unit tests, no model downloads
data/                  Sample PDF and eval template
```
