# Document Retrieval Builder

[中文](README.md) | [English](README.en.md)

Document Retrieval Builder 是一个本地文档解析、文档树构建和工程化检索索引项目。它可以把 Markdown、PDF、CSV、DOCX、XLSX 等文档解析成 `DocumentTree`，构建 BM25 / embedding 检索索引，并通过 CLI 或 FastAPI 对文档提问。Web `/ask` 也支持无文档的 `query + prompt` 问答，长 query 会被当成临时文档构建索引。

构建阶段保持 **0 LLM**：解析文档、构建 `DocumentTree`、构建索引和本地搜索都不会调用大模型。只有 `ask` 和 Web `/ask` 会在检索后调用 LLM 生成答案。

## 快速开始

安装项目：

```bash
pip install -e .
```

配置 LLM。项目使用 OpenAI-compatible Chat Completions 接口，你可以换成自己的服务商、base URL 和模型名：

```bash
export DOCUMENT_RETRIEVAL_LLM_API_KEY="your-llm-api-key"
export DOCUMENT_RETRIEVAL_LLM_BASE_URL="https://your-openai-compatible-base-url/v1"
export DOCUMENT_RETRIEVAL_LLM_MODEL="your-chat-model"
```

或者使用本地忽略文件：

```bash
cp app/local_settings.example.py app/local_settings.py
# 然后编辑 app/local_settings.py，填入 api_key、base_url、model
```

启动 FastAPI：

```bash
uvicorn app.web:app --host 0.0.0.0 --port 8000
```

提交一个文档 URL 或服务器本地路径，并直接提问：

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "file_url": "examples/sample.md",
    "file_name": "sample.md",
    "question": "这个文档讲了什么？"
  }'
```

`file_url` 可以是：

- HTTP/HTTPS URL
- `file://` URL
- 运行 FastAPI 的服务器上的本地文件路径

服务会自动下载/复制文档、构建树和索引、检索证据、调用 LLM 并返回答案。再次请求同一个 `file_name` 时，如果文件大小一致且索引仍存在，会直接复用已有索引。

如果没有文档，需要传 `query` 和 `prompt`。`query` 是用户提供的大段材料，`prompt` 是要基于这段材料完成的问题或任务：

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "这里放很长的材料、日志、会议记录、接口文档...",
    "prompt": "请根据 query 分析接口异常原因"
  }'
```

无文档模式下，如果 `query` 不长，会直接 `query + prompt` 调用一次 LLM；如果 `query` 很长，会把 `query` 当成临时文档构建 BM25 / 可选 embedding 索引，再用 `prompt` 生成 `query_plan`、检索证据并回答。

## 支持格式

- 优先支持：`.md`、`.csv`、`.pdf`
- 基础支持：`.docx`、`.xlsx`
- 简化支持 / TODO：`.epub`、`.xls`

PDF 使用 PyMuPDF，支持文本块、页码、bbox、字体信息、outline、页眉页脚过滤、自然段合并，以及可检测文本/矢量表格的 `table_region` 提取。

## 核心流程

```text
文档
-> RawBlock
-> 自然段合并
-> DocumentTree
-> paragraph_group / retrieval_unit
-> SectionCard / UnitCard
-> BM25 索引 + 可选 embedding 索引
-> 本地检索 / LLM 阅读
```

构建产物始终记录：

```json
{
  "llm_call_count": 0
}
```

## 配置密钥

配置读取优先级是：

```text
app/local_settings.py > 环境变量 export > 代码默认值
```

LLM 使用 OpenAI-compatible Chat Completions 接口。可以写入 `app/local_settings.py`，也可以使用环境变量：

```bash
export DOCUMENT_RETRIEVAL_LLM_API_KEY="your-llm-api-key"
export DOCUMENT_RETRIEVAL_LLM_BASE_URL="https://your-openai-compatible-base-url/v1"
export DOCUMENT_RETRIEVAL_LLM_MODEL="your-chat-model"
```

如果你希望使用更通用的变量名，也支持：

```bash
export API_KEY="your-llm-api-key"
export BASE_URL="https://your-openai-compatible-base-url/v1"
export MODEL="your-chat-model"
```

同名配置写在 `app/local_settings.py` 里时优先级更高；例如 `DOCUMENT_RETRIEVAL_LLM_API_KEY`、`OPENAI_API_KEY`、`API_KEY` 都可以放在本地配置文件中。

例如，如果你的服务商是 GLM-compatible，可以把 `DOCUMENT_RETRIEVAL_LLM_BASE_URL` 和 `DOCUMENT_RETRIEVAL_LLM_MODEL` 设置成对应平台提供的值。项目不强绑定某个模型供应商。

也可以复制本地模板：

```bash
cp app/local_settings.example.py app/local_settings.py
```

`app/local_settings.py` 已写入 `.gitignore`，不要提交它。模板文件 [app/local_settings.example.py](app/local_settings.example.py) 可以提交到 GitHub。

Web 默认使用 BM25-only，不构建 embedding。是否使用 embedding 只由服务端配置决定，接口请求里不让用户选择。需要 embedding 时，设置：

```bash
export DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER="local|openai|auto|none"
```

使用本地 embedding：

```bash
export DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER="local"
export DOCUMENT_RETRIEVAL_LOCAL_EMBEDDING_MODEL_PATH="models/bge-m3"
```

此模式会调用本地 `models/bge-m3`，不会请求 embedding API，也不需要 embedding API key。模型目录不存在时会报清晰错误。

本地模式需要安装可选依赖：

```bash
pip install -e ".[local-embeddings]"
```

使用 OpenAI-compatible API embedding：

```bash
export DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER="openai"
export DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY="your-embedding-api-key"
export DOCUMENT_RETRIEVAL_EMBEDDING_MODEL="jina-embeddings-v3"
export DOCUMENT_RETRIEVAL_EMBEDDING_BASE_URL="https://your-embedding-base-url/v1"
```

此模式会调用 OpenAI-compatible embeddings 接口，不加载本地 `sentence-transformers` 模型。embedding API key 可来自 `DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY`、`OPENAI_API_KEY`、`JINA_API_KEY` 或 `API_KEY`。

`auto` 模式只在能从 `app/local_settings.py` 或环境变量解析到 embedding API key 时启用 API embedding，否则使用 BM25-only。`none` 永远使用 BM25-only。

例如，Jina 可以使用 `jina-embeddings-v3` 和 `https://api.jina.ai/v1`。

BM25-only 构建不需要 embedding key。

## CLI 用法

构建 DocumentTree：

```bash
python -m app.cli build-tree examples/sample.md --out output/sample/tree.json
```

构建索引，跳过 embedding：

```bash
python -m app.cli build-index output/sample/tree.json --out-dir output/sample --no-embeddings
```

一步构建树和索引：

```bash
python -m app.cli build examples/sample.md --out-dir output/sample --no-embeddings
```

检索测试：

```bash
python -m app.cli search output/sample "零 LLM 边界" --top-k 5
```

基于索引提问：

```bash
python -m app.cli ask output/sample "为什么当前阶段要保持 0 LLM？" --show-plan --show-trace
```

`ask` 默认使用快速模式，通常只调用两次 LLM：

```text
query_plan -> answer_generation
```

如果需要更细的高精度链路：

```bash
python -m app.cli ask output/sample "这个接口怎么用？" \
  --section-rerank \
  --evidence-judge
```

## FastAPI 用法

启动：

```bash
uvicorn app.web:app --host 0.0.0.0 --port 8000
```

健康检查：

```bash
curl http://127.0.0.1:8000/health
```

前端页面：

```text
http://127.0.0.1:8000/
```

页面支持上传文档、填写文档 URL，以及无文档 `query + prompt` 问答。

问答：

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "file_url": "examples/sample.md",
    "file_name": "sample.md",
    "question": "这个文档讲了什么？"
  }'
```

无文档 query 问答：

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "这里放很长的材料、日志、会议记录、接口文档...",
    "prompt": "请根据 query 分析接口异常原因"
  }'
```

`/ask` 的模式：

- 有 `file_url`：文档问答，只需要 `question`。如果 `question` 太长，直接返回 `question_too_long`，不压缩问题。
- 无 `file_url`：必须传 `query` 和 `prompt`。`prompt` 太长会直接返回 `prompt_too_long`。
- 无文档短 `query`：直接 `query + prompt` 调用一次 LLM。
- 无文档长 `query`：把 `query` 解析成临时文档，构建 `DocumentTree` 和 `RetrievalIndex`，再用 `prompt -> query_plan -> retrieval -> answer_generation` 回答。
- 有 `file_url` 但无 `file_name`：服务端会从 URL 或本地路径推断文件名。

长 `query` 的临时索引目录默认在：

```text
output/web_query/<query_hash>/
  source.txt
  source.size
  source.sha256
  tree.json
  retrieval_index_manifest.json
  indexes/
```

`query_hash` 只和 `query` 内容及 embedding 策略有关，不包含 `prompt`。所以同一段材料换不同 prompt，可以复用临时索引。

服务端输入长度策略可通过环境变量调整：

```bash
export DOCUMENT_RETRIEVAL_DOCUMENT_QUESTION_MAX_CHARS="2000"
export DOCUMENT_RETRIEVAL_INLINE_PROMPT_MAX_CHARS="2000"
export DOCUMENT_RETRIEVAL_INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS="8000"
export DOCUMENT_RETRIEVAL_WEB_QUERY_OUTPUT_DIR="output/web_query"
export DOCUMENT_RETRIEVAL_WEB_UPLOAD_DIR="output/web_uploads"
export DOCUMENT_RETRIEVAL_WEB_UPLOAD_MAX_BYTES="52428800"
export DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER="none"
```

Web 内部固定快速参数：

- `section_top_k = 8`
- `unit_top_k = 12`
- `global_fallback_k = 4`
- `include_neighbors = true`
- `include_citations = false`
- `use_section_rerank = false`
- `use_evidence_judge = false`
- `final_evidence_max_items = 8`
- `answer_context_chars = 1200`

服务端会在终端打印每个阶段耗时，包括短 query 直接回答、长 query 临时索引构建、查询索引和每次 LLM 请求响应时间。

## 输出目录和缓存

Web 输出目录来自清洗后的 `file_name`：

```text
output/web/sample.md/
  source.md
  source.size
  source.sha256
  tree.json
  retrieval_index_manifest.json
  indexes/
```

再次请求同一个 `file_name` 时：

- 文件大小一致，索引文件存在，embedding 策略未变化：直接复用已有索引
- 文件大小不一致、索引文件缺失、embedding 策略变化：重新构建

FastAPI 启动后会自动启动后台清理任务，默认删除超过 14 天的 embedding 输出目录。可通过环境变量调整：

```bash
export DOCUMENT_RETRIEVAL_OUTPUT_ROOT="output"
export DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_ENABLED="1"
export DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_MAX_AGE_DAYS="14"
export DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_INTERVAL_SECONDS="86400"
export DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_INITIAL_DELAY_SECONDS="5"
```

## GitHub 发布前的安全检查

我已扫描当前 git history，历史中存在过疑似 API key 命中。`.gitignore` 只能防止以后继续提交，不能清除已经存在于历史提交里的内容。

公开发布前请务必：

1. 立即废弃并轮换任何曾经写入仓库的 key。
2. 使用 `git filter-repo` 或 BFG 清理历史中的敏感内容。
3. 确认 `app/local_settings.py`、`.env`、`models/`、`output/`、`downloads/` 不会被提交。

当前 `.gitignore` 已忽略：

- `app/local_settings.py`
- `.env`
- `models/*`
- `output/*`
- `downloads/`
- `*.egg-info/`
- `__pycache__/`

## 测试

```bash
pytest
```

基础测试不依赖本地 embedding 模型。`models/bge-m3` 不存在或未安装本地 embedding 依赖时，相关测试会自动跳过。

## 当前限制

- 图片扫描表格需要 OCR，目前未实现。
- PDF 目录页解析仍是 TODO；PDF outline/bookmark 已支持。
- PDF 段落合并和页眉页脚过滤是启发式规则。
- EPUB / XLS 是基础实现，复杂边界仍需补充。
- 默认不引入 FAISS，向量检索使用 NumPy cosine similarity。
