/* BanglaGuard NLP — Interactive Frontend
   Designed & Developed by Ohi */

const state = {
  history: [],
  lastBatchResults: [],
  dsPage: 1,
  dsTotalPages: 1,
  analyticsLoaded: false,
  datasetLoaded: false,
};

const LABEL_COLORS = {
  "not bully": "#10b981",
  troll: "#f59e0b",
  sexual: "#e11d48",
  religious: "#ef4444",
  threat: "#b91c1c",
};

const MODEL_SHORT_NAMES = {
  "Word+Char TF-IDF + Calibrated SVM (Local Engine)": "Word+Char TF-IDF + Calibrated SVM",
  "TF-IDF + LogisticRegression": "TF-IDF + Logistic Regression",
  "TF-IDF + LinearSVC": "TF-IDF + Linear SVM",
  "TF-IDF + MultinomialNB": "TF-IDF + Multinomial NB",
};

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 42;

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function labelPillHtml(label) {
  const safeCls = "pill-" + String(label).toLowerCase().replace(/\s+/g, "-");
  return `<span class="pill ${safeCls}">${escapeHtml(label)}</span>`;
}

let toastTimer = null;
function showToast(msg) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2200);
}

/* ==========================================================================
   SVG DONUT CHART RENDERER (100% OFFLINE)
   ========================================================================== */
function renderSvgDonut(container, slices, centerTitle, centerSub) {
  const total = slices.reduce((acc, s) => acc + s.value, 0) || 1;
  const radius = 56;
  const circ = 2 * Math.PI * radius;
  let offset = 0;

  const circles = slices
    .filter((s) => s.value > 0)
    .map((s) => {
      const len = (s.value / total) * circ;
      const seg = `<circle cx="78" cy="78" r="${radius}" fill="none" stroke="${s.color}"
        stroke-width="19" stroke-dasharray="${len.toFixed(2)} ${(circ - len).toFixed(2)}"
        stroke-dashoffset="${(-offset).toFixed(2)}" />`;
      offset += len;
      return seg;
    })
    .join("");

  const legend = slices
    .map((s) => {
      const pct = ((s.value / total) * 100).toFixed(1);
      return `
      <div class="legend-item">
        <span class="legend-left">
          <span class="legend-swatch" style="background:${s.color};"></span>
          <span>${escapeHtml(s.label)}</span>
        </span>
        <span class="legend-val">${s.value.toLocaleString()} (${pct}%)</span>
      </div>`;
    })
    .join("");

  container.innerHTML = `
    <div class="donut-svg-box">
      <svg width="156" height="156" viewBox="0 0 156 156" style="transform:rotate(-90deg);">
        <circle cx="78" cy="78" r="${radius}" fill="none" stroke="var(--track-bg)" stroke-width="19" />
        ${circles}
      </svg>
      <div class="donut-center">
        <strong>${escapeHtml(centerTitle)}</strong>
        <span>${escapeHtml(centerSub)}</span>
      </div>
    </div>
    <div class="donut-legend">${legend}</div>
  `;
}

/* ==========================================================================
   LIGHT / DARK THEME
   ========================================================================== */
function initTheme() {
  const saved = localStorage.getItem("banglaguard_theme") || "light";
  applyTheme(saved);

  const toggleBtn = document.getElementById("themeToggle");
  if (!toggleBtn) return;
  toggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    const next = current === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("banglaguard_theme", next);
  });
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  document.getElementById("sunIcon")?.classList.toggle("hidden", theme === "light");
  document.getElementById("moonIcon")?.classList.toggle("hidden", theme === "dark");
}

/* ==========================================================================
   INIT & MODEL STATUS
   ========================================================================== */
async function initApp() {
  initTheme();
  setupTabs();
  setupDetector();
  setupBatch();
  setupDatasetExplorer();

  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (data.dataset_rows) {
      document.getElementById("heroTotalRows").textContent = data.dataset_rows.toLocaleString();
    }
    const localModel = (data.models || []).find((m) => m.id === "tfidf_svm");
    if (localModel && localModel.accuracy) {
      document.getElementById("heroModelAcc").textContent = `${(localModel.accuracy * 100).toFixed(1)}%`;
    }
  } catch (err) {
    console.error("Status error:", err);
  }
}

/* ==========================================================================
   TABS
   ========================================================================== */
function switchTab(tabName) {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    const active = b.dataset.tab === tabName;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });

  if (tabName === "dataset" && !state.datasetLoaded) {
    loadDatasetPage(1);
  }
  if (tabName === "analytics" && !state.analyticsLoaded) {
    loadAnalytics();
  }
}

function setupTabs() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
}

/* ==========================================================================
   TAB 1: LIVE DETECTOR
   ========================================================================== */
function updateCharCounter(text) {
  const trimmed = text.trim();
  const words = trimmed ? trimmed.split(/\s+/).length : 0;
  document.getElementById("charCounter").textContent = `${words} words`;
}

function setupDetector() {
  const input = document.getElementById("commentInput");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const clearBtn = document.getElementById("clearBtn");

  input.addEventListener("input", () => updateCharCounter(input.value));
  input.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      runSinglePrediction();
    }
  });

  analyzeBtn.addEventListener("click", runSinglePrediction);
  clearBtn.addEventListener("click", () => {
    input.value = "";
    updateCharCounter("");
    document.getElementById("verdictResult").classList.add("hidden");
    document.getElementById("verdictPlaceholder").classList.remove("hidden");
    document.getElementById("latencyBadge").textContent = "Ready";
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      input.value = chip.dataset.text;
      updateCharCounter(input.value);
      runSinglePrediction();
    });
  });

  document.getElementById("clearHistoryBtn").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });
}

async function runSinglePrediction() {
  const input = document.getElementById("commentInput");
  const comment = input.value.trim();
  if (!comment) {
    input.focus();
    return;
  }

  const btn = document.getElementById("analyzeBtn");
  const model = "auto";
  btn.disabled = true;
  btn.innerHTML = `<span>Analyzing...</span>`;

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ comment, model }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Prediction failed.");
      return;
    }

    renderVerdict(data);
    state.history.unshift(data);
    if (state.history.length > 20) state.history.pop();
    renderHistory();
  } catch (err) {
    showToast("Error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg><span>Analyze</span>`;
  }
}

function renderVerdict(data) {
  document.getElementById("verdictPlaceholder").classList.add("hidden");
  document.getElementById("verdictResult").classList.remove("hidden");

  document.getElementById("verdictHero").style.borderLeftColor = data.color;

  const sev = document.getElementById("severityBadge");
  sev.textContent = data.severity;
  sev.style.background = data.color;

  document.getElementById("verdictClass").textContent = data.label;

  const titleEl = document.getElementById("verdictTitle");
  titleEl.textContent = data.title;
  titleEl.style.color = data.color;

  document.getElementById("verdictBnTitle").textContent = data.bn_title;
  document.getElementById("verdictModel").textContent = data.model_name;
  document.getElementById("latencyBadge").textContent = `${data.latency_ms} ms`;

  // Animated SVG Gauge
  const arc = document.getElementById("gaugeArc");
  const targetOffset = GAUGE_CIRCUMFERENCE * (1 - Math.min(100, Math.max(0, data.confidence)) / 100);
  arc.style.stroke = data.color;
  arc.style.strokeDasharray = `${GAUGE_CIRCUMFERENCE.toFixed(2)}`;
  requestAnimationFrame(() => {
    arc.style.strokeDashoffset = `${targetOffset.toFixed(2)}`;
  });
  document.getElementById("confidenceNum").textContent = `${data.confidence.toFixed(1)}%`;

  document.getElementById("probBars").innerHTML = data.probabilities
    .map(
      (item) => `
      <div class="prob-row">
        <span class="prob-lbl">
          <span class="prob-dot" style="background:${item.color};"></span>
          ${escapeHtml(item.label)}
        </span>
        <div class="prob-track">
          <div class="prob-fill" style="width:${Math.max(item.score, 1.5)}%; background:${item.color};"></div>
        </div>
        <span class="prob-pct">${item.score.toFixed(1)}%</span>
      </div>`
    )
    .join("");
}

function renderHistory() {
  const card = document.getElementById("historyCard");
  const tbody = document.getElementById("historyTableBody");

  if (!state.history.length) {
    card.classList.add("hidden");
    tbody.innerHTML = "";
    return;
  }

  card.classList.remove("hidden");
  tbody.innerHTML = state.history
    .map(
      (item) => `
      <tr>
        <td class="bn-cell">${escapeHtml(item.comment)}</td>
        <td style="font-weight:700;color:${item.is_bully ? "#e11d48" : "#059669"};">
          ${item.is_bully ? "Cyberbullying" : "Safe"}
        </td>
        <td>${labelPillHtml(item.label)}</td>
        <td><strong>${item.confidence.toFixed(1)}%</strong></td>
        <td style="font-size:12px;color:var(--text-muted);">${item.latency_ms} ms</td>
      </tr>`
    )
    .join("");
}

/* ==========================================================================
   TAB 2: BATCH MODERATION
   ========================================================================== */
function setupBatch() {
  document.getElementById("runBatchBtn").addEventListener("click", runBatchPrediction);
  document.getElementById("clearBatchBtn").addEventListener("click", () => {
    document.getElementById("batchInput").value = "";
    document.getElementById("batchSummarySection").classList.add("hidden");
    document.getElementById("exportCsvBtn").classList.add("hidden");
  });

  document.getElementById("batchFileInput").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const content = String(ev.target.result || "");
      const lines = content
        .split(/\r?\n/)
        .map((l) => l.trim().replace(/^"(.*)"$/, "$1"))
        .filter((l) => l && l.toLowerCase() !== "comment");
      document.getElementById("batchInput").value = lines.slice(0, 200).join("\n");
      showToast(`Loaded ${Math.min(lines.length, 200)} comments`);
    };
    reader.readAsText(file, "UTF-8");
  });

  document.getElementById("exportCsvBtn").addEventListener("click", exportBatchCsv);
}

async function runBatchPrediction() {
  const text = document.getElementById("batchInput").value.trim();
  if (!text) return;

  const btn = document.getElementById("runBatchBtn");
  const model = "auto";
  btn.disabled = true;
  btn.textContent = "Analyzing...";

  try {
    const res = await fetch("/api/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ comments: text, model }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Batch failed.");
      return;
    }

    state.lastBatchResults = data.results;
    document.getElementById("batchTotal").textContent = data.summary.total;
    document.getElementById("batchSafe").textContent = data.summary.safe;
    document.getElementById("batchBully").textContent = data.summary.bully;
    document.getElementById("batchRate").textContent = `${data.summary.bully_rate}%`;
    document.getElementById("batchMetaBadge").textContent = `${data.summary.latency_ms} ms`;

    const catSlices = Object.entries(data.summary.category_counts)
      .filter(([, cnt]) => cnt > 0)
      .sort((a, b) => b[1] - a[1])
      .map(([lbl, cnt]) => ({
        label: lbl,
        value: cnt,
        color: LABEL_COLORS[lbl] || "#06b6d4",
      }));

    renderSvgDonut(
      document.getElementById("batchDonutWrap"),
      catSlices,
      `${data.summary.bully_rate}%`,
      "Toxic"
    );

    document.getElementById("batchTableBody").innerHTML = data.results
      .map(
        (r, i) => `
        <tr>
          <td style="color:var(--text-muted);font-weight:700;">${i + 1}</td>
          <td class="bn-cell">${escapeHtml(r.comment)}</td>
          <td style="font-weight:700;color:${r.is_bully ? "#e11d48" : "#059669"};">
            ${r.is_bully ? "Cyberbullying" : "Safe"}
          </td>
          <td>${labelPillHtml(r.label)}</td>
          <td><strong>${r.confidence.toFixed(1)}%</strong></td>
        </tr>`
      )
      .join("");

    document.getElementById("batchSummarySection").classList.remove("hidden");
    document.getElementById("exportCsvBtn").classList.remove("hidden");
  } catch (err) {
    showToast("Error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg><span>Analyze Batch</span>`;
  }
}

function exportBatchCsv() {
  if (!state.lastBatchResults.length) return;
  const header = ["#", "Comment", "Status", "Category", "Confidence (%)", "Model"];
  const rows = state.lastBatchResults.map((r, i) => [
    i + 1,
    `"${String(r.comment).replaceAll('"', '""')}"`,
    r.is_bully ? "Cyberbullying" : "Safe",
    r.label,
    r.confidence.toFixed(2),
    `"${r.model_name}"`,
  ]);
  const csv = "\uFEFF" + [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "bangla_cyberbullying_report.csv";
  a.click();
  URL.revokeObjectURL(url);
  showToast("CSV downloaded");
}

/* ==========================================================================
   TAB 3: DATASET EXPLORER
   ========================================================================== */
function setupDatasetExplorer() {
  document.getElementById("dsFilterBtn").addEventListener("click", () => loadDatasetPage(1));
  document.getElementById("dsSearch").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadDatasetPage(1);
  });
  ["dsLabel", "dsCategory", "dsGender"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => loadDatasetPage(1));
  });
  document.getElementById("prevPageBtn").addEventListener("click", () => {
    if (state.dsPage > 1) loadDatasetPage(state.dsPage - 1);
  });
  document.getElementById("nextPageBtn").addEventListener("click", () => {
    if (state.dsPage < state.dsTotalPages) loadDatasetPage(state.dsPage + 1);
  });
}

async function loadDatasetPage(page) {
  const q = document.getElementById("dsSearch").value.trim();
  const label = document.getElementById("dsLabel").value;
  const category = document.getElementById("dsCategory").value;
  const gender = document.getElementById("dsGender").value;

  const params = new URLSearchParams({ q, label, category, gender, page, per_page: 12 });
  const tbody = document.getElementById("datasetTableBody");
  tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">Loading...</td></tr>`;

  try {
    const res = await fetch(`/api/dataset?${params.toString()}`);
    const data = await res.json();
    state.datasetLoaded = true;
    state.dsPage = data.page;
    state.dsTotalPages = data.total_pages;

    document.getElementById("datasetCountBadge").textContent =
      `${data.total_filtered.toLocaleString()} / ${data.total_dataset.toLocaleString()}`;
    document.getElementById("pageIndicator").textContent =
      `Page ${data.page} of ${data.total_pages.toLocaleString()}`;
    document.getElementById("prevPageBtn").disabled = data.page <= 1;
    document.getElementById("nextPageBtn").disabled = data.page >= data.total_pages;

    if (!data.rows.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">কোনো কমেন্ট পাওয়া যায়নি।</td></tr>`;
      return;
    }

    tbody.innerHTML = data.rows
      .map(
        (r) => `
        <tr>
          <td style="color:var(--text-muted);font-weight:700;">#${r.row_id}</td>
          <td class="bn-cell"><div class="comment-clamp" title="${escapeHtml(r.comment)}">${escapeHtml(r.comment)}</div></td>
          <td>${labelPillHtml(r.label)}</td>
          <td>${escapeHtml(r.category)}</td>
          <td>${escapeHtml(r.gender)}</td>
          <td>${r.reacts}</td>
          <td>
            <button class="btn btn-outline btn-sm test-row-btn" data-comment="${escapeHtml(r.comment)}">
              Test →
            </button>
          </td>
        </tr>`
      )
      .join("");

    document.querySelectorAll(".test-row-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const txt = btn.dataset.comment;
        document.getElementById("commentInput").value = txt;
        updateCharCounter(txt);
        switchTab("detector");
        runSinglePrediction();
      });
    });
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">Error: ${escapeHtml(err.message)}</td></tr>`;
  }
}

/* ==========================================================================
   TAB 4: ANALYTICS
   ========================================================================== */
async function loadAnalytics() {
  try {
    const res = await fetch("/api/analytics");
    const data = await res.json();
    state.analyticsLoaded = true;

    const ds = data.dataset;
    const best = data.benchmarks[0];

    document.getElementById("anRawRows").textContent = ds.total_raw.toLocaleString();
    document.getElementById("anUniqueRows").textContent = ds.total_unique.toLocaleString();
    document.getElementById("anBestAcc").textContent = `${(best.accuracy * 100).toFixed(2)}%`;
    document.getElementById("anBestF1").textContent = `${(best.macro_f1 * 100).toFixed(2)}%`;

    document.getElementById("benchmarkChart").innerHTML = data.benchmarks
      .map((m) => {
        const cleanName = MODEL_SHORT_NAMES[m.model] || m.model;
        return `
        <div>
          <div class="bar-head">
            <span>${escapeHtml(cleanName)}</span>
            <span class="bar-score">${(m.accuracy * 100).toFixed(2)}% Acc • ${(m.macro_f1 * 100).toFixed(2)}% F1</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${(m.accuracy * 100).toFixed(1)}%;"></div>
          </div>
        </div>`;
      })
      .join("");

    const distSlices = Object.entries(ds.raw_label_counts)
      .sort((a, b) => b[1] - a[1])
      .map(([lbl, cnt]) => ({
        label: lbl,
        value: cnt,
        color: LABEL_COLORS[lbl] || "#06b6d4",
      }));

    renderSvgDonut(
      document.getElementById("analyticsDonutWrap"),
      distSlices,
      ds.total_raw.toLocaleString(),
      "Comments"
    );

    document.getElementById("perClassTableBody").innerHTML = data.per_class_metrics
      .map(
        (r) => `
        <tr>
          <td>${labelPillHtml(r.label)}</td>
          <td>${(r.precision * 100).toFixed(2)}%</td>
          <td>${(r.recall * 100).toFixed(2)}%</td>
          <td><strong style="color:var(--text-main);">${(r.f1 * 100).toFixed(2)}%</strong></td>
          <td>${r.support.toLocaleString()}</td>
        </tr>`
      )
      .join("");

    const labels = ds.label_names;
    const cm = data.confusion_matrix;
    let html = `<table class="cm-table"><thead><tr><th>True \\ Pred</th>`;
    labels.forEach((l) => (html += `<th>${escapeHtml(l)}</th>`));
    html += `</tr></thead><tbody>`;

    cm.forEach((row, i) => {
      const rowSum = row.reduce((a, b) => a + b, 0) || 1;
      html += `<tr><th>${escapeHtml(labels[i])}</th>`;
      row.forEach((val, j) => {
        const ratio = val / rowSum;
        const isDiag = i === j;
        const alpha = Math.max(0.1, Math.min(0.92, ratio));
        const bg = isDiag
          ? `rgba(16, 185, 129, ${alpha.toFixed(2)})`
          : `rgba(244, 63, 94, ${(alpha * 0.85).toFixed(2)})`;
        const txtCol = alpha > 0.44 ? "#ffffff" : "var(--text-main)";
        html += `<td class="cm-cell" style="background:${bg};color:${txtCol};">${val}<small>${(ratio * 100).toFixed(0)}%</small></td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    document.getElementById("confusionMatrixWrap").innerHTML = html;
  } catch (err) {
    console.error("Analytics load error:", err);
  }
}

document.addEventListener("DOMContentLoaded", initApp);
