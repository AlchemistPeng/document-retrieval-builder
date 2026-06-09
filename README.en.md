# Document Retrieval Builder

[中文](README.md) | [English](README.en.md)

Document Retrieval Builder is a local document parsing and engineering retrieval-index builder. It parses Markdown, PDF, CSV, DOCX, XLSX and related document formats into a `DocumentTree`, builds BM25 / optional embedding indexes, and lets you ask questions through the CLI or FastAPI. Web `/ask` also supports no-document `query + prompt` answering; long queries are treated as temporary documents and indexed.

The build stage is **0 LLM**: parsing, tree building, indexing and local search never call an LLM. LLM calls are only used by `ask` and Web `/ask` after retrieval.

## Quick Start

Install the project:

```bash
pip install -e .
```

Configure your LLM. The project uses an OpenAI-compatible Chat Completions API, so you can use your own provider, base URL, and model name:

```bash
export DOCUMENT_RETRIEVAL_LLM_API_KEY="your-llm-api-key"
export DOCUMENT_RETRIEVAL_LLM_BASE_URL="https://your-openai-compatible-base-url/v1"
export DOCUMENT_RETRIEVAL_LLM_MODEL="your-chat-model"
```

Or a local ignored settings file:

```bash
cp app/local_settings.example.py app/local_settings.py
# Edit app/local_settings.py and fill in api_key, base_url, and model.
```

Start FastAPI:

```bash
uvicorn app.web:app --host 0.0.0.0 --port 8000
```

Submit a document URL or server-local file path and ask a question:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "file_url": "examples/sample.md",
    "file_name": "sample.md",
    "question": "What is this document about?"
  }'
```

`file_url` can be:

- HTTP/HTTPS URL
- `file://` URL
- A local file path on the server running FastAPI

The service downloads/copies the document, builds the tree and indexes, retrieves evidence, calls the LLM, and returns the answer. Repeated requests with the same `file_name` reuse existing indexes when the source size and index strategy still match.

If you do not provide a document, send both `query` and `prompt`. `query` is the long material supplied by the user, while `prompt` is the task or question to answer from that material:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Put long material, logs, meeting notes, or API docs here...",
    "prompt": "Analyze the API failure cause from query"
  }'
```

In no-document mode, short `query` values are answered with one direct LLM call using `query + prompt`. Long `query` values are treated as temporary documents: the service builds a BM25 / optional embedding index, uses `prompt` to create a `query_plan`, retrieves evidence, and then answers.

## Supported Formats

- Primary: `.md`, `.csv`, `.pdf`
- Basic: `.docx`, `.xlsx`
- Basic / TODO: `.epub`, `.xls`

PDF parsing uses PyMuPDF and supports text blocks, page numbers, bbox/font metadata, outlines, header/footer filtering, paragraph merging, and text/vector table extraction as `table_region`.

## Core Pipeline

```text
document
-> RawBlock
-> natural paragraph merge
-> DocumentTree
-> paragraph_group / retrieval_unit
-> SectionCard / UnitCard
-> BM25 index + optional embedding index
-> local retrieval / LLM reading
```

Build artifacts always record:

```json
{
  "llm_call_count": 0
}
```

## Secrets And Configuration

Configuration resolution order:

```text
app/local_settings.py > exported environment variables > code defaults
```

The LLM client uses an OpenAI-compatible Chat Completions API. You can configure it in `app/local_settings.py` or with environment variables:

```bash
export DOCUMENT_RETRIEVAL_LLM_API_KEY="your-llm-api-key"
export DOCUMENT_RETRIEVAL_LLM_BASE_URL="https://your-openai-compatible-base-url/v1"
export DOCUMENT_RETRIEVAL_LLM_MODEL="your-chat-model"
```

Generic aliases are supported too:

```bash
export API_KEY="your-llm-api-key"
export BASE_URL="https://your-openai-compatible-base-url/v1"
export MODEL="your-chat-model"
```

The same names can be defined in `app/local_settings.py`, which has higher priority. For example, `DOCUMENT_RETRIEVAL_LLM_API_KEY`, `OPENAI_API_KEY`, and `API_KEY` are all accepted in local settings.

For example, if your provider is GLM-compatible, set `DOCUMENT_RETRIEVAL_LLM_BASE_URL` and `DOCUMENT_RETRIEVAL_LLM_MODEL` to the values from that provider. The project is not tied to one model vendor.

You can also copy the local template:

```bash
cp app/local_settings.example.py app/local_settings.py
```

`app/local_settings.py` is ignored by `.gitignore`. Never commit it. The template [app/local_settings.example.py](app/local_settings.example.py) is safe to commit.

Web defaults to BM25-only retrieval and does not build embeddings. Embedding behavior is decided by server-side configuration, not by user request parameters. Enable embeddings with:

```bash
export DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER="local|openai|auto|none"
```

Use local embeddings:

```bash
export DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER="local"
export DOCUMENT_RETRIEVAL_LOCAL_EMBEDDING_MODEL_PATH="models/bge-m3"
```

This mode loads local `models/bge-m3`, does not call an embedding API, and does not need an embedding API key. A missing model path raises a clear error.

Local mode requires optional dependencies:

```bash
pip install -e ".[local-embeddings]"
```

Use OpenAI-compatible API embeddings:

```bash
export DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER="openai"
export DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY="your-embedding-api-key"
export DOCUMENT_RETRIEVAL_EMBEDDING_MODEL="jina-embeddings-v3"
export DOCUMENT_RETRIEVAL_EMBEDDING_BASE_URL="https://your-embedding-base-url/v1"
```

This mode calls an OpenAI-compatible embeddings API and does not load the local `sentence-transformers` model. The embedding API key can come from `DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY`, `OPENAI_API_KEY`, `JINA_API_KEY`, or `API_KEY`.

`auto` enables API embeddings only when an embedding API key can be resolved from `app/local_settings.py` or environment variables; otherwise it uses BM25-only. `none` always uses BM25-only.

For example, Jina can use `jina-embeddings-v3` and `https://api.jina.ai/v1`.

BM25-only builds do not require an embedding key.

## CLI Usage

Build a `DocumentTree`:

```bash
python -m app.cli build-tree examples/sample.md --out output/sample/tree.json
```

Build an index without embeddings:

```bash
python -m app.cli build-index output/sample/tree.json --out-dir output/sample --no-embeddings
```

Build tree and index in one command:

```bash
python -m app.cli build examples/sample.md --out-dir output/sample --no-embeddings
```

Search:

```bash
python -m app.cli search output/sample "0 LLM boundary" --top-k 5
```

Ask:

```bash
python -m app.cli ask output/sample "Why does the build stage keep 0 LLM?" --show-plan --show-trace
```

`ask` uses fast mode by default and usually performs only two LLM calls:

```text
query_plan -> answer_generation
```

For a more precise but slower path:

```bash
python -m app.cli ask output/sample "How does this API work?" \
  --section-rerank \
  --evidence-judge
```

## FastAPI Usage

Start:

```bash
uvicorn app.web:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Frontend page:

```text
http://127.0.0.1:8000/
```

The page supports document upload, document URL input, and no-document `query + prompt` answering.

Ask:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "file_url": "examples/sample.md",
    "file_name": "sample.md",
    "question": "What is this document about?"
  }'
```

Ask from inline query material without a document:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Put long material, logs, meeting notes, or API docs here...",
    "prompt": "Analyze the API failure cause from query"
  }'
```

`/ask` modes:

- With `file_url`: document QA. Only `question` is needed. If `question` is too long, the service returns `question_too_long` and does not compress it.
- Without `file_url`: `query` and `prompt` are required. If `prompt` is too long, the service returns `prompt_too_long`.
- No-document short `query`: one direct LLM call with `query + prompt`.
- No-document long `query`: parse `query` as a temporary document, build `DocumentTree` and `RetrievalIndex`, then run `prompt -> query_plan -> retrieval -> answer_generation`.
- With `file_url` but without `file_name`: the server infers the file name from the URL or local path.

Long `query` temporary indexes are stored under:

```text
output/web_query/<query_hash>/
  source.txt
  source.size
  source.sha256
  tree.json
  retrieval_index_manifest.json
  indexes/
```

`query_hash` depends on the `query` content and embedding strategy, not on `prompt`, so the same material can reuse the temporary index for different prompts.

Server-side input limits can be adjusted with environment variables:

```bash
export DOCUMENT_RETRIEVAL_DOCUMENT_QUESTION_MAX_CHARS="2000"
export DOCUMENT_RETRIEVAL_INLINE_PROMPT_MAX_CHARS="2000"
export DOCUMENT_RETRIEVAL_INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS="8000"
export DOCUMENT_RETRIEVAL_WEB_QUERY_OUTPUT_DIR="output/web_query"
export DOCUMENT_RETRIEVAL_WEB_UPLOAD_DIR="output/web_uploads"
export DOCUMENT_RETRIEVAL_WEB_UPLOAD_MAX_BYTES="52428800"
export DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER="none"
```

Web uses a fixed fast configuration:

- `section_top_k = 8`
- `unit_top_k = 12`
- `global_fallback_k = 4`
- `include_neighbors = true`
- `include_citations = false`
- `use_section_rerank = false`
- `use_evidence_judge = false`
- `final_evidence_max_items = 8`
- `answer_context_chars = 1200`

The server terminal prints timing details for short-query direct answering, long-query temporary index build/load, index search, and each LLM request.

## Output And Cache

Web output directories are based on sanitized `file_name` values:

```text
output/web/sample.md/
  source.md
  source.size
  source.sha256
  tree.json
  retrieval_index_manifest.json
  indexes/
```

For repeated requests with the same `file_name`:

- Same source size, existing index files, same embedding strategy: reuse the index
- Different source size, missing indexes, or changed embedding strategy: rebuild

FastAPI starts a background cleanup task by default and deletes embedding output directories older than 14 days. Configure it with:

```bash
export DOCUMENT_RETRIEVAL_OUTPUT_ROOT="output"
export DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_ENABLED="1"
export DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_MAX_AGE_DAYS="14"
export DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_INTERVAL_SECONDS="86400"
export DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_INITIAL_DELAY_SECONDS="5"
```

## GitHub Security Checklist

I scanned the current git history and found secret-like historical matches. `.gitignore` prevents future accidental commits, but it cannot remove secrets already present in history.

Before publishing publicly:

1. Revoke and rotate any key that may have been committed.
2. Clean git history with `git filter-repo` or BFG.
3. Verify that `app/local_settings.py`, `.env`, `models/`, `output/`, and `downloads/` are not committed.

The current `.gitignore` ignores:

- `app/local_settings.py`
- `.env`
- `models/*`
- `output/*`
- `downloads/`
- `*.egg-info/`
- `__pycache__/`

## Tests

```bash
pytest
```

Base tests do not require a local embedding model. Tests that need `models/bge-m3` or local embedding dependencies are skipped when unavailable.

## Current Limits

- OCR for scanned table images is not implemented.
- PDF table-of-contents page parsing is TODO; PDF outlines/bookmarks are supported.
- PDF paragraph merging and header/footer filtering are heuristic.
- EPUB / XLS support is basic.
- FAISS is not required by default; vector search uses NumPy cosine similarity.
