from __future__ import annotations

INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Document Retrieval Builder</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --panel-soft: #f0f4f3;
      --ink: #18211f;
      --muted: #65706d;
      --line: #d9dfdd;
      --accent: #0f766e;
      --accent-dark: #0b5f59;
      --danger: #b42318;
      --warning: #a15c07;
      --shadow: 0 16px 48px rgba(26, 35, 33, 0.08);
      --radius: 8px;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      color: var(--ink);
      background:
        linear-gradient(180deg, rgba(255,255,255,0.75), rgba(246,247,249,0.95)),
        var(--bg);
    }

    .shell {
      width: min(1440px, calc(100% - 40px));
      margin: 0 auto;
      padding: 28px 0;
    }

    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 18px;
    }

    h1 {
      margin: 0;
      font-size: 24px;
      line-height: 1.2;
      font-weight: 700;
      letter-spacing: 0;
    }

    .status {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
      white-space: nowrap;
    }

    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--accent);
    }

    .workspace {
      display: grid;
      grid-template-columns: minmax(380px, 0.42fr) minmax(0, 0.58fr);
      gap: 18px;
      align-items: start;
    }

    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
    }

    .panel-header {
      padding: 16px 18px;
      border-bottom: 1px solid var(--line);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: #fbfcfc;
    }

    .panel-title {
      margin: 0;
      font-size: 16px;
      font-weight: 700;
      letter-spacing: 0;
    }

    .panel-body { padding: 18px; }

    .tabs {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 6px;
      padding: 4px;
      background: var(--panel-soft);
      border: 1px solid var(--line);
      border-radius: var(--radius);
    }

    .tab {
      border: 0;
      border-radius: 6px;
      padding: 9px 10px;
      background: transparent;
      color: var(--muted);
      cursor: pointer;
      font: inherit;
      font-size: 14px;
      line-height: 1.2;
    }

    .tab.active {
      background: var(--panel);
      color: var(--ink);
      box-shadow: 0 1px 4px rgba(20, 30, 28, 0.08);
      font-weight: 650;
    }

    form {
      display: grid;
      gap: 14px;
      margin-top: 16px;
    }

    .field { display: grid; gap: 7px; }

    label {
      color: #2a3431;
      font-size: 13px;
      font-weight: 650;
      line-height: 1.3;
    }

    input[type="text"],
    input[type="file"],
    textarea {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: #fff;
      color: var(--ink);
      font: inherit;
      font-size: 14px;
      line-height: 1.5;
      outline: none;
      transition: border-color 0.16s ease, box-shadow 0.16s ease;
    }

    input[type="text"],
    input[type="file"] { padding: 10px 11px; }

    textarea {
      min-height: 112px;
      max-height: 360px;
      resize: vertical;
      padding: 10px 11px;
    }

    textarea.query { min-height: 260px; }

    input:focus,
    textarea:focus {
      border-color: rgba(15, 118, 110, 0.78);
      box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.14);
    }

    .actions {
      display: flex;
      align-items: center;
      gap: 10px;
      padding-top: 2px;
    }

    button.primary {
      border: 0;
      border-radius: var(--radius);
      background: var(--accent);
      color: white;
      cursor: pointer;
      min-height: 42px;
      padding: 0 18px;
      font: inherit;
      font-weight: 700;
      letter-spacing: 0;
    }

    button.primary:hover { background: var(--accent-dark); }
    button.primary:disabled {
      cursor: not-allowed;
      background: #8aa5a0;
    }

    .muted {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
    }

    .hidden { display: none; }

    .answer {
      min-height: 220px;
      white-space: pre-wrap;
      line-height: 1.7;
      font-size: 15px;
    }

    .empty {
      color: var(--muted);
      display: flex;
      align-items: center;
      min-height: 48px;
      text-align: left;
      border: 1px solid #e3e9e7;
      border-radius: var(--radius);
      background: #f8fbfa;
      padding: 10px 12px;
      font-size: 13px;
      line-height: 1.45;
    }

    .meta {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
      margin-bottom: 14px;
    }

    .metric {
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 10px;
      min-height: 64px;
      background: #fbfcfc;
    }

    .metric span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.2;
    }

    .metric strong {
      display: block;
      margin-top: 8px;
      font-size: 15px;
      line-height: 1.25;
      overflow-wrap: anywhere;
    }

    .section-title {
      margin: 18px 0 9px;
      font-size: 14px;
      font-weight: 700;
    }

    .evidence-list {
      display: grid;
      gap: 8px;
    }

    .evidence-item {
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 10px 11px;
      background: #ffffff;
    }

    .evidence-top {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
    }

    .evidence-text {
      color: #2f3b38;
      font-size: 13px;
      line-height: 1.55;
      white-space: pre-wrap;
    }

    pre {
      margin: 0;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: #101817;
      color: #e7eeee;
      padding: 12px;
      overflow: auto;
      max-height: 320px;
      font-size: 12px;
      line-height: 1.5;
    }

    .error {
      color: var(--danger);
      font-weight: 650;
    }

    .warn { color: var(--warning); }

    @media (max-width: 980px) {
      .shell {
        width: min(100% - 24px, 720px);
        padding: 18px 0;
      }
      header {
        align-items: flex-start;
        flex-direction: column;
      }
      .workspace { grid-template-columns: 1fr; }
      .meta { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <h1>Document Retrieval Builder</h1>
      <div class="status"><span class="dot"></span><span id="healthText">Ready</span></div>
    </header>

    <section class="workspace">
      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">输入</h2>
        </div>
        <div class="panel-body">
          <div class="tabs" role="tablist">
            <button class="tab active" type="button" data-mode="upload">上传文档</button>
            <button class="tab" type="button" data-mode="url">文档 URL</button>
            <button class="tab" type="button" data-mode="inline">Query</button>
          </div>

          <form id="askForm">
            <div data-pane="upload">
              <div class="field">
                <label for="fileInput">文件</label>
                <input id="fileInput" name="file" type="file" accept=".md,.markdown,.pdf,.epub,.docx,.xlsx,.xls,.csv">
              </div>
              <div class="field">
                <label for="uploadQuestion">问题</label>
                <textarea id="uploadQuestion" placeholder="这个文档讲了什么？"></textarea>
              </div>
            </div>

            <div data-pane="url" class="hidden">
              <div class="field">
                <label for="fileUrl">文件 URL 或服务器路径</label>
                <input id="fileUrl" type="text" placeholder="examples/sample.md">
              </div>
              <div class="field">
                <label for="fileName">文件名</label>
                <input id="fileName" type="text" placeholder="sample.md">
              </div>
              <div class="field">
                <label for="urlQuestion">问题</label>
                <textarea id="urlQuestion" placeholder="这个文档讲了什么？"></textarea>
              </div>
            </div>

            <div data-pane="inline" class="hidden">
              <div class="field">
                <label for="queryInput">Query</label>
                <textarea id="queryInput" class="query" placeholder="粘贴材料、日志、会议记录或接口文档"></textarea>
              </div>
              <div class="field">
                <label for="promptInput">Prompt</label>
                <textarea id="promptInput" placeholder="请根据 query 分析接口异常原因"></textarea>
              </div>
            </div>

            <div class="actions">
              <button class="primary" id="submitButton" type="submit">提交</button>
              <span class="muted" id="formState">空闲</span>
            </div>
          </form>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">结果</h2>
          <span class="muted" id="resultState">未请求</span>
        </div>
        <div class="panel-body">
          <div id="emptyState" class="empty">提交后在这里显示答案、证据和调用信息。</div>
          <div id="resultView" class="hidden">
            <div class="meta">
              <div class="metric"><span>mode</span><strong id="modeMetric">-</strong></div>
              <div class="metric"><span>LLM calls</span><strong id="callsMetric">-</strong></div>
              <div class="metric"><span>cache</span><strong id="cacheMetric">-</strong></div>
              <div class="metric"><span>elapsed</span><strong id="elapsedMetric">-</strong></div>
            </div>
            <div id="answerText" class="answer"></div>
            <h3 class="section-title">证据</h3>
            <div id="evidenceList" class="evidence-list"></div>
            <h3 class="section-title">Trace</h3>
            <pre id="traceJson"></pre>
          </div>
        </div>
      </div>
    </section>
  </main>

  <script>
    const tabs = Array.from(document.querySelectorAll(".tab"));
    const panes = Array.from(document.querySelectorAll("[data-pane]"));
    const form = document.getElementById("askForm");
    const button = document.getElementById("submitButton");
    const formState = document.getElementById("formState");
    const resultState = document.getElementById("resultState");
    const emptyState = document.getElementById("emptyState");
    const resultView = document.getElementById("resultView");
    let currentMode = "upload";

    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        currentMode = tab.dataset.mode;
        tabs.forEach((item) => item.classList.toggle("active", item === tab));
        panes.forEach((pane) => pane.classList.toggle("hidden", pane.dataset.pane !== currentMode));
      });
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      clearResult("正在生成新的结果...");
      resultState.textContent = "请求中";
      setBusy(true);
      try {
        const payload = await buildPayload();
        const endpoint = currentMode === "upload" ? "/ask-upload" : "/ask";
        const response = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "请求失败");
        }
        renderResult(data);
        resultState.textContent = "完成";
      } catch (error) {
        renderError(error);
        resultState.textContent = "失败";
      } finally {
        setBusy(false);
      }
    });

    async function buildPayload() {
      if (currentMode === "upload") {
        const file = document.getElementById("fileInput").files[0];
        const question = document.getElementById("uploadQuestion").value.trim();
        if (!file) throw new Error("请选择文件");
        if (!question) throw new Error("请填写问题");
        const dataUrl = await readFileAsDataURL(file);
        return {
          file_name: file.name,
          file_content_base64: dataUrl,
          question
        };
      }
      if (currentMode === "url") {
        const fileUrl = document.getElementById("fileUrl").value.trim();
        const fileName = document.getElementById("fileName").value.trim();
        const question = document.getElementById("urlQuestion").value.trim();
        if (!fileUrl) throw new Error("请填写文件 URL 或服务器路径");
        if (!question) throw new Error("请填写问题");
        return { file_url: fileUrl, file_name: fileName || null, question };
      }
      const query = document.getElementById("queryInput").value.trim();
      const prompt = document.getElementById("promptInput").value.trim();
      if (!query) throw new Error("请填写 query");
      if (!prompt) throw new Error("请填写 prompt");
      return { query, prompt };
    }

    function readFileAsDataURL(file) {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.onerror = () => reject(new Error("文件读取失败"));
        reader.readAsDataURL(file);
      });
    }

    function setBusy(isBusy) {
      button.disabled = isBusy;
      button.textContent = isBusy ? "处理中" : "提交";
      formState.textContent = isBusy ? "请求中" : "空闲";
    }

    function clearResult(message) {
      emptyState.textContent = message;
      emptyState.classList.remove("hidden");
      resultView.classList.add("hidden");
      document.getElementById("modeMetric").textContent = "-";
      document.getElementById("callsMetric").textContent = "-";
      document.getElementById("cacheMetric").textContent = "-";
      document.getElementById("elapsedMetric").textContent = "-";
      document.getElementById("answerText").textContent = "";
      document.getElementById("evidenceList").innerHTML = "";
      document.getElementById("traceJson").textContent = "";
    }

    function renderResult(data) {
      emptyState.classList.add("hidden");
      resultView.classList.remove("hidden");
      document.getElementById("modeMetric").textContent = data.mode || "-";
      document.getElementById("callsMetric").textContent = String(data.llm_call_count ?? 0);
      document.getElementById("cacheMetric").textContent = cacheText(data);
      document.getElementById("elapsedMetric").textContent = elapsedText(data);
      document.getElementById("answerText").textContent = data.answer || "";
      renderEvidence(data.evidence || []);
      document.getElementById("traceJson").textContent = JSON.stringify({
        build: data.build,
        retrieval: data.retrieval,
        llm_usage: data.llm_usage,
        warnings: data.warnings,
        trace: data.trace
      }, null, 2);
    }

    function renderEvidence(items) {
      const list = document.getElementById("evidenceList");
      list.innerHTML = "";
      if (!items.length) {
        const empty = document.createElement("div");
        empty.className = "muted";
        empty.textContent = "无 evidence";
        list.appendChild(empty);
        return;
      }
      items.forEach((item) => {
        const row = document.createElement("div");
        row.className = "evidence-item";
        const top = document.createElement("div");
        top.className = "evidence-top";
        top.innerHTML = `<span>${escapeHtml(item.evidence_id || "")} · ${escapeHtml(item.title || item.item_id || "")}</span><span>${escapeHtml(item.pages || "")}</span>`;
        const text = document.createElement("div");
        text.className = "evidence-text";
        text.textContent = item.text_preview || "";
        row.appendChild(top);
        row.appendChild(text);
        list.appendChild(row);
      });
    }

    function renderError(error) {
      emptyState.classList.add("hidden");
      resultView.classList.remove("hidden");
      document.getElementById("modeMetric").textContent = "error";
      document.getElementById("callsMetric").textContent = "0";
      document.getElementById("cacheMetric").textContent = "-";
      document.getElementById("elapsedMetric").textContent = "-";
      document.getElementById("answerText").innerHTML = `<span class="error">${escapeHtml(error.message || String(error))}</span>`;
      document.getElementById("evidenceList").innerHTML = "";
      document.getElementById("traceJson").textContent = "";
    }

    function cacheText(data) {
      if (!data || !data.build) return "-";
      if (typeof data.build.cache_hit === "boolean") return data.build.cache_hit ? "hit" : "miss";
      if (typeof data.build.used_index === "boolean") return data.build.used_index ? "index" : "direct";
      return "-";
    }

    function elapsedText(data) {
      const value = data && data.timings ? data.timings.total_elapsed_ms : null;
      return value === null || value === undefined ? "-" : `${value} ms`;
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }
  </script>
</body>
</html>
"""
