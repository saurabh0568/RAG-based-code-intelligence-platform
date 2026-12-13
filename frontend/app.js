/* ============================================================
   RAG Code Intelligence — frontend controller
   ============================================================ */
"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  repo: null,
  info: null,
  providers: null,
  jobId: null,
  pollTimer: null,
  busy: false,
};

const RUBRIC_LABELS = {
  addresses_error: "Addresses error",
  uses_context: "Uses context",
  correctness_safety: "Correctness & safety",
  completeness: "Completeness",
};

/* ---------------- helpers ---------------- */
function escapeHtml(value) {
  return String(value == null ? "" : value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatMs(ms) {
  if (ms == null || isNaN(ms)) return "—";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function formatTokens(n) {
  if (n == null || n === "" || isNaN(n)) return "—";
  return Number(n).toLocaleString();
}

async function fetchJSON(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const text = await res.text();
  let data = {};
  if (text) {
    try {
      data = JSON.parse(text);
    } catch (_) {
      data = { detail: text };
    }
  }
  if (!res.ok) throw new Error(data.detail || data.message || `HTTP ${res.status}`);
  return data;
}

/* ---------------- state / providers ---------------- */
async function loadState() {
  try {
    const data = await fetchJSON("/api/state");
    state.providers = data.providers || {};
    renderProviders(data.providers || {});
    renderEmbedding(data.embedding || {});
    if (data.info) applyRepo(data.info, { silent: true });
    const ts = $("treeSitterBadge");
    if (data.tree_sitter) {
      ts.textContent = "AST parser";
      ts.classList.remove("hidden");
    }
  } catch (err) {
    console.warn("state load failed", err);
  }
}

function renderProviders(providers) {
  const gem = $("geminiProvider");
  const groq = $("groqProvider");
  gem.classList.toggle("on", !!providers.gemini);
  groq.classList.toggle("on", !!providers.groq);
  gem.title = providers.gemini
    ? `Gemini ready · ${providers.gemini_model || ""}`
    : "GEMINI_API_KEY is not set in .env";
  groq.title = providers.groq
    ? `Groq ready · ${providers.groq_model || ""}`
    : "GROQ_API_KEY is not set in .env";
}

function renderEmbedding(embedding) {
  const el = $("embedInfo");
  if (!embedding || !embedding.model) return;
  el.textContent = `embedding: ${embedding.model}`;
  el.title = embedding.backend || "";
}

/* ---------------- sidebar render ---------------- */
function applyRepo(info, opts = {}) {
  if (!info) return;
  state.repo = info.name;
  state.info = info;

  $("emptySidebar").classList.add("hidden");
  $("repoPanel").classList.remove("hidden");
  renderRepoCard(info);
  renderCommits(info.commits || []);
  renderChunks(info.chunks || []);

  $("chatRepoName").textContent = info.name;
  $("chatRepoMeta").textContent =
    `${info.chunks_indexed} chunks · ${info.files_indexed} files · ${info.branch || "main"}`;

  const ts = $("treeSitterBadge");
  ts.textContent = info.tree_sitter ? "AST parser" : "regex fallback";
  ts.classList.remove("hidden");

  updateSendState();
  if (!opts.silent) {
    $("repoUrl").value = info.url || "";
  }
}

function renderRepoCard(info) {
  const langs = (info.languages || [])
    .map((l) => `<span class="tag">${escapeHtml(l.name)} · ${l.chunks}</span>`)
    .join("");
  const commitCount = (info.commits || []).length;
  $("repoCard").innerHTML = `
    <div class="repo-name"><span class="repo-dot"></span>${escapeHtml(info.name)}</div>
    <a class="repo-url" href="${escapeHtml(info.url)}" target="_blank" rel="noopener">${escapeHtml(info.url)}</a>
    <div class="repo-stats">
      <div class="stat"><span class="v">${info.files_indexed ?? 0}</span><span class="l">files</span></div>
      <div class="stat"><span class="v">${info.chunks_indexed ?? 0}</span><span class="l">chunks</span></div>
      <div class="stat"><span class="v">${commitCount}</span><span class="l">commits</span></div>
    </div>
    <div class="repo-tags">
      <span class="tag red">${escapeHtml(info.branch || "main")}</span>
      ${langs}
    </div>`;
}

function renderCommits(commits) {
  $("commitCount").textContent = commits.length ? `${commits.length}` : "";
  if (!commits.length) {
    $("commitList").innerHTML = `<div class="hint">No commit history available.</div>`;
    return;
  }
  $("commitList").innerHTML = commits
    .slice(0, 40)
    .map(
      (c) => `
      <div class="commit-item">
        <div class="commit-top">
          <span class="commit-hash">${escapeHtml(c.hash)}</span>
          <span class="commit-msg" title="${escapeHtml(c.message)}">${escapeHtml(c.message)}</span>
        </div>
        <div class="commit-meta">${escapeHtml(c.author || "unknown")} · ${escapeHtml(c.date || "")}</div>
      </div>`
    )
    .join("");
}

function renderChunks(chunks) {
  $("chunkCount").textContent = chunks.length ? `${chunks.length}` : "";
  if (!chunks.length) {
    $("chunkList").innerHTML = `<div class="hint">No chunks indexed.</div>`;
    return;
  }
  $("chunkList").innerHTML = chunks
    .slice(0, 150)
    .map(
      (c) => `
      <div class="chunk-item">
        <div class="chunk-name" title="${escapeHtml(c.name)}">${escapeHtml(c.name)}</div>
        <div class="chunk-file" title="${escapeHtml(c.file_path)}">${escapeHtml(c.file_path)}:${c.start_line}-${c.end_line}</div>
        <div class="chunk-foot">
          <span class="mini-badge red">${escapeHtml(c.language)}</span>
          <span class="mini-badge">${c.commits || 0} commits</span>
        </div>
      </div>`
    )
    .join("");
}

/* ---------------- indexing ---------------- */
function setIndexProgress(percent, message) {
  $("progressBar").style.width = `${Math.max(2, percent || 0)}%`;
  $("indexStatusPct").textContent = `${Math.round(percent || 0)}%`;
  if (message) $("indexStatusMsg").textContent = message;
}

async function startIndex() {
  const url = $("repoUrl").value.trim();
  if (!url) {
    $("repoUrl").focus();
    return;
  }
  const btn = $("indexBtn");
  btn.disabled = true;
  btn.querySelector(".btn-label").textContent = "Indexing";
  $("indexStatus").classList.remove("hidden");
  setIndexProgress(2, "Starting...");

  try {
    const data = await fetchJSON("/api/repo/index", {
      method: "POST",
      body: JSON.stringify({ url }),
    });
    state.jobId = data.job_id;
    pollJob();
  } catch (err) {
    setIndexProgress(0, `Error: ${err.message}`);
    btn.disabled = false;
    btn.querySelector(".btn-label").textContent = "Index";
  }
}

async function pollJob() {
  if (!state.jobId) return;
  try {
    const job = await fetchJSON(`/api/repo/job/${state.jobId}`);
    setIndexProgress(job.percent || 0, job.message || "");
    if (job.status === "done") {
      applyRepo(job.repo);
      finishIndexing(true);
      return;
    }
    if (job.status === "error") {
      setIndexProgress(job.percent || 0, `Error: ${job.error || "indexing failed"}`);
      finishIndexing(false);
      return;
    }
    state.pollTimer = setTimeout(pollJob, 1100);
  } catch (err) {
    setIndexProgress(0, `Error: ${err.message}`);
    finishIndexing(false);
  }
}

function finishIndexing(success) {
  const btn = $("indexBtn");
  btn.disabled = false;
  btn.querySelector(".btn-label").textContent = "Index";
  state.jobId = null;
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
  if (success) {
    setTimeout(() => setIndexProgress(100, "Indexing complete."), 100);
  }
}

async function resetRepo() {
  try {
    await fetchJSON("/api/reset", { method: "POST" });
  } catch (_) {
    /* ignore */
  }
  location.reload();
}

/* ---------------- chat ---------------- */
function hideWelcome() {
  const w = $("welcome");
  if (w) w.remove();
}

function addUserMessage(text) {
  hideWelcome();
  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
  $("messages").appendChild(row);
  scrollToBottom();
}

function addAssistantRow() {
  const row = document.createElement("div");
  row.className = "msg-row";
  row.innerHTML = `
    <div class="avatar assistant">R</div>
    <div class="assistant-body">
      <div class="typing"><span></span><span></span><span></span></div>
    </div>`;
  $("messages").appendChild(row);
  scrollToBottom();
  return row.querySelector(".assistant-body");
}

function scrollToBottom() {
  const m = $("messages");
  m.scrollTop = m.scrollHeight;
}

async function sendMessage() {
  const input = $("tracebackInput");
  const text = input.value.trim();
  if (!text || state.busy) return;
  if (!state.repo) {
    input.blur();
    $("repoUrl").focus();
    return;
  }

  addUserMessage(text);
  input.value = "";
  autoResize();
  updateSendState();

  state.busy = true;
  updateSendState();
  const body = addAssistantRow();

  try {
    const data = await fetchJSON("/api/chat", {
      method: "POST",
      body: JSON.stringify({ traceback: text }),
    });
    renderAnswer(body, data);
  } catch (err) {
    body.innerHTML = `<div class="error-block">${escapeHtml(err.message)}</div>`;
  } finally {
    state.busy = false;
    updateSendState();
    scrollToBottom();
  }
}

/* ---------------- answer rendering ---------------- */
function renderOtherCandidates(retrieved) {
  if (!retrieved || retrieved.length <= 1) return "";
  const rows = retrieved
    .slice(1)
    .map(
      (r) => `
      <div class="commit-item">
        <div class="commit-top">
          <span class="commit-hash">#${escapeHtml(r.final_score)}</span>
          <span class="commit-msg"><b>${escapeHtml(r.name)}</b> · ${escapeHtml(r.file_path)}:${r.start_line}-${r.end_line}</span>
        </div>
        <div class="commit-meta">${escapeHtml(r.language)} · code_sim ${r.code_sim} · lex ${r.lex_score}</div>
      </div>`
    )
    .join("");
  return `
    <div class="answer-block">
      <div class="section-label">Other retrieved chunks</div>
      <div class="commit-list" style="max-height:200px">${rows}</div>
    </div>`;
}

function renderRubric(rubric) {
  const rows = Object.keys(RUBRIC_LABELS)
    .map((key) => {
      const val = rubric && rubric[key] != null ? Number(rubric[key]) : 0;
      const pct = Math.max(0, Math.min(100, (val / 25) * 100));
      return `
        <div class="rubric-row">
          <span>${escapeHtml(RUBRIC_LABELS[key])}</span>
          <div class="rubric-track"><div class="rubric-fill" style="width:${pct}%"></div></div>
          <span class="rubric-val">${val}/25</span>
        </div>`;
    })
    .join("");
  return `<div class="rubric">${rows}</div>`;
}

function renderAnswer(el, data) {
  const parts = [];
  const parsed = data.parsed_error || {};
  const top = (data.retrieved || [])[0];
  const fix = data.fix || {};
  const judge = data.judge || {};
  const timings = data.timings || {};

  /* detected error summary */
  parts.push(`
    <div class="notice">
      Detected <b>${escapeHtml(parsed.error_type || "error")}</b>${
        parsed.function ? ` in <b>${escapeHtml(parsed.function)}</b>` : ""
      } · ${(parsed.frames || []).length} frame(s) · searched ${
        timings.pool ?? 0
      } chunks in ${formatMs(timings.retrieval_ms)} (query embed ${formatMs(timings.query_embed_ms)}).
    </div>`);

  /* retrieved chunk */
  if (top) {
    parts.push(`
      <div class="answer-block">
        <div class="section-label">Retrieved from database <span class="badge red">top-1</span></div>
        <div class="chunk-card">
          <div class="chunk-head">
            <span class="chunk-title">${escapeHtml(top.file_path)} :: ${escapeHtml(top.name)}</span>
            <span class="badge red">${escapeHtml(top.language)}</span>
            <span class="badge">lines ${top.start_line}-${top.end_line}</span>
          </div>
          <div class="chunk-scores">
            <span class="score-chip">code_sim ${top.code_sim}</span>
            <span class="score-chip">hist_sim ${top.hist_sim}</span>
            <span class="score-chip">lex ${top.lex_score}</span>
            <span class="score-chip">final ${top.final_score}</span>
          </div>
          <pre class="code"><code>${escapeHtml(top.code)}</code></pre>
        </div>
      </div>`);
    parts.push(renderOtherCandidates(data.retrieved));
  }

  /* Gemini run meta */
  parts.push(`
    <div class="run-meta">
      <span class="meta-chip accent">Gemini latency <b>${formatMs(fix.latency_ms)}</b></span>
      <span class="meta-chip">input tokens <b>${formatTokens(fix.input_tokens)}</b></span>
      <span class="meta-chip">output tokens <b>${formatTokens(fix.output_tokens)}</b></span>
      <span class="meta-chip">model <b>${escapeHtml(fix.model || "—")}</b></span>
    </div>`);

  /* Gemini fix */
  parts.push(`
    <div class="answer-block">
      <div class="section-label">Gemini fix ${
        fix.available
          ? `<span class="badge red">${escapeHtml(fix.model || "gemini")}</span>`
          : `<span class="badge">unavailable</span>`
      }</div>
      ${fix.error ? `<div class="notice">${escapeHtml(fix.error)}</div>` : ""}
      <div class="code-wrap"><pre class="code"><code>${escapeHtml(fix.code || "")}</code></pre></div>
    </div>`);

  /* Groq judge */
  const verdictClass = String(judge.verdict || "skipped").toLowerCase();
  const scoreBlock =
    judge.score != null
      ? `<div class="judge-top">
           <div class="judge-score">${judge.score}<small>/100</small></div>
           <span class="verdict ${verdictClass}">${escapeHtml(judge.verdict)}</span>
         </div>`
      : `<div class="judge-top">
           <div class="judge-score">—</div>
           <span class="verdict ${verdictClass}">${escapeHtml(judge.verdict || "skipped")}</span>
         </div>`;

  const issues =
    judge.issues && judge.issues.length
      ? `<ul class="judge-issues">${judge.issues
          .map((i) => `<li>${escapeHtml(i)}</li>`)
          .join("")}</ul>`
      : "";

  parts.push(`
    <div class="answer-block">
      <div class="section-label">Groq evaluation <span class="verdict ${verdictClass}">${escapeHtml(
        judge.verdict || "skipped"
      )}</span></div>
      <div class="judge-card">
        ${scoreBlock}
        ${judge.rubric && Object.keys(judge.rubric).length ? renderRubric(judge.rubric) : ""}
        ${judge.reason ? `<div class="judge-reason">${escapeHtml(judge.reason)}</div>` : ""}
        ${issues}
        <div class="run-meta" style="margin-bottom:0;margin-top:12px">
          <span class="meta-chip">Groq latency <b>${formatMs(judge.latency_ms)}</b></span>
          <span class="meta-chip">input tokens <b>${formatTokens(judge.input_tokens)}</b></span>
          <span class="meta-chip">output tokens <b>${formatTokens(judge.output_tokens)}</b></span>
          <span class="meta-chip">model <b>${escapeHtml(judge.model || "—")}</b></span>
        </div>
      </div>
    </div>`);

  el.innerHTML = parts.join("");
  scrollToBottom();
}

/* ---------------- composer ---------------- */
function autoResize() {
  const input = $("tracebackInput");
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 220)}px`;
}

function updateSendState() {
  const input = $("tracebackInput");
  const btn = $("sendBtn");
  const ready = !!state.repo && !state.busy && input.value.trim().length > 0;
  btn.disabled = !ready;
  input.placeholder = state.repo
    ? "Paste a traceback or error message..."
    : "Index a repository on the left to start...";
}

/* ---------------- wiring ---------------- */
function wire() {
  $("indexBtn").addEventListener("click", startIndex);
  $("repoUrl").addEventListener("keydown", (e) => {
    if (e.key === "Enter") startIndex();
  });
  $("resetBtn").addEventListener("click", resetRepo);

  const input = $("tracebackInput");
  input.addEventListener("input", () => {
    autoResize();
    updateSendState();
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  $("sendBtn").addEventListener("click", sendMessage);

  $("menuBtn").addEventListener("click", () => {
    $("sidebar").classList.toggle("open");
  });
}

document.addEventListener("DOMContentLoaded", () => {
  wire();
  updateSendState();
  autoResize();
  loadState();
});
