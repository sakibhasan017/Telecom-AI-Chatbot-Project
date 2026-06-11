let chartInstance = null;
let chatBusy = false;

function schema() {
  return window.APP_SCHEMA || { columns: [] };
}

function stats() {
  return window.APP_STATS || { rows: 0, columns: 0 };
}

function etaSchema() {
  return window.ETA_SCHEMA || { defaults: {}, trained: false, mae: null };
}

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

function populateChatStats() {
  const s = stats();
  const e = etaSchema();

  setText("stat-rows", Number(s.rows || 0).toLocaleString());
  setText("stat-cols", Number(s.columns || 0).toLocaleString());
  setText(
    "stat-mae",
    e.mae !== null && e.mae !== undefined ? `${Number(e.mae).toFixed(3)} hrs` : "—"
  );

  const modelEl = document.getElementById("stat-model");
  if (modelEl) {
    modelEl.textContent = e.trained ? "ETA trained" : "Fallback ETA";
  }
}

function fillSelect(id, values, placeholder) {
  const el = document.getElementById(id);
  if (!el) return;

  el.innerHTML = "";

  if (placeholder) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = placeholder;
    el.appendChild(opt);
  }

  (values || []).forEach(v => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    el.appendChild(opt);
  });
}

function populateEtaForm() {
  const defaults = etaSchema().defaults || {};

  fillSelect("eta_severity", defaults["Severity"] || [], "Select Severity");
  fillSelect("eta_client_type", defaults["Client Type"] || [], "Select Client Type");
  fillSelect("eta_client_name", defaults["Client Name"] || [], "Select Client Name");
  fillSelect("eta_service_type", defaults["Service Type"] || [], "Select Service Type");
  fillSelect("eta_from_region", defaults["From Region"] || [], "Select From Region");
  fillSelect("eta_to_region", defaults["To Region"] || [], "Select To Region");
  fillSelect("eta_fault_layer_1", defaults["Fault Layer 1"] || [], "Select Fault Layer 1");
  fillSelect("eta_fault_layer_2", defaults["Fault Layer 2"] || [], "Select Fault Layer 2");
  fillSelect("eta_fault_layer_3", defaults["Fault Layer 3"] || [], "Select Fault Layer 3");
  fillSelect("eta_ring_chain", defaults["Ring/Chain"] || [], "Select Ring/Chain");
  fillSelect("eta_tt_open_through", defaults["TT Open Through"] || [], "Select TT Open Through");

  const now = new Date();
  const pad = n => String(n).padStart(2, "0");
  const local = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}T${pad(now.getHours())}:${pad(now.getMinutes())}`;
  const openEl = document.getElementById("eta_system_datetime");
  if (openEl) openEl.value = local;
}

function openEtaModal() {
  const modal = document.getElementById("eta-modal");
  if (modal) {
    modal.style.display = "flex";
    modal.setAttribute("aria-hidden", "false");
  }
}

function closeEtaModal() {
  const modal = document.getElementById("eta-modal");
  if (modal) {
    modal.style.display = "none";
    modal.setAttribute("aria-hidden", "true");
  }
}

function fillEtaDefaults() {
  const defaults = etaSchema().defaults || {};
  const mapping = {
    "eta_severity": "Severity",
    "eta_client_type": "Client Type",
    "eta_client_name": "Client Name",
    "eta_service_type": "Service Type",
    "eta_from_region": "From Region",
    "eta_to_region": "To Region",
    "eta_fault_layer_1": "Fault Layer 1",
    "eta_fault_layer_2": "Fault Layer 2",
    "eta_fault_layer_3": "Fault Layer 3",
    "eta_ring_chain": "Ring/Chain",
    "eta_tt_open_through": "TT Open Through"
  };

  Object.entries(mapping).forEach(([id, field]) => {
    const el = document.getElementById(id);
    if (el && defaults[field] && defaults[field].length) {
      el.value = defaults[field][0];
    }
  });
}

function closeQuestionMenu() {
  const menu = document.querySelector(".question-menu");
  if (menu && menu.open) {
    menu.open = false;
  }
}

function appendBubble(text, cls) {
  const box = document.getElementById("chat-box");
  if (!box) return null;

  const div = document.createElement("div");
  div.className = cls;
  div.textContent = text;
  box.appendChild(div);

  requestAnimationFrame(() => {
    box.scrollTo({
      top: box.scrollHeight,
      behavior: "smooth"
    });
  });

  return div;
}

function appendTypingBubble() {
  return appendBubble("Thinking...", "system-message typing-message");
}

function renderHighlights(items) {
  const container = document.getElementById("answer-highlights");
  if (!container) return;

  container.innerHTML = "";

  (items || []).forEach(item => {
    const d = document.createElement("div");
    d.className = "highlight-item";
    d.textContent = item;
    container.appendChild(d);
  });
}

function renderTable(rows, columns) {
  const thead = document.querySelector("#insight-table thead");
  const tbody = document.querySelector("#insight-table tbody");
  if (!thead || !tbody) return;

  thead.innerHTML = "";
  tbody.innerHTML = "";

  if (!rows || rows.length === 0) {
    tbody.innerHTML = "<tr><td>No detailed rows to display.</td></tr>";
    return;
  }

  const cols = columns && columns.length ? columns : Object.keys(rows[0] || {});
  const headRow = document.createElement("tr");

  cols.forEach(c => {
    const th = document.createElement("th");
    th.textContent = c;
    headRow.appendChild(th);
  });

  thead.appendChild(headRow);

  rows.forEach(row => {
    const tr = document.createElement("tr");
    cols.forEach(c => {
      const td = document.createElement("td");
      const val = row ? row[c] : "";
      td.textContent = val === null || val === undefined ? "" : String(val);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}

function renderChart(chartData) {
  const canvas = document.getElementById("insightChart");
  if (!canvas) return;

  if (chartInstance) {
    chartInstance.destroy();
    chartInstance = null;
  }

  if (!chartData || !Array.isArray(chartData.labels) || !Array.isArray(chartData.values)) {
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }

  const labels = chartData.labels.map(v => (v === null || v === undefined ? "" : String(v)));
  const values = chartData.values.map(v => Number(v) || 0);

  if (!window.Chart) return;

  chartInstance = new Chart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        label: chartData.title || "Insights",
        data: values,
        backgroundColor: "rgba(110,168,254,0.75)",
        borderColor: "rgba(124,58,237,0.9)",
        borderWidth: 1,
        borderRadius: 8
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      plugins: {
        legend: { display: false }
      },
      scales: {
        x: {
          ticks: { color: "#dbe6fb" },
          grid: { color: "rgba(36,50,79,.35)" }
        },
        y: {
          ticks: { color: "#dbe6fb" },
          grid: { color: "rgba(36,50,79,.35)" }
        }
      }
    }
  });
}

async function postJSON(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });

  const text = await res.text();

  try {
    return JSON.parse(text);
  } catch (err) {
    throw new Error(text || `Server returned non-JSON response (${res.status})`);
  }
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function sendMessage(messageOverride) {
  if (chatBusy) return;

  const input = document.getElementById("user-input");
  const message = (messageOverride ?? input?.value ?? "").trim();
  if (!message) return;

  chatBusy = true;
  appendBubble(message, "user-message");
  if (input) input.value = "";

  const typingBubble = appendTypingBubble();

  try {
    const wait = 1000 + Math.floor(Math.random() * 700);
    await sleep(wait);

    const data = await postJSON("/api/chat", { message });

    if (typingBubble) typingBubble.remove();

    if (!data.ok) {
      appendBubble(data.answer || data.message || "Chatbot error.", "system-message");
      return;
    }

    appendBubble(data.answer || "No answer returned.", "bot-message");
    renderHighlights(data.highlights || []);
    renderTable(
      data.table || [],
      data.table && data.table.length ? Object.keys(data.table[0]) : []
    );
    renderChart(data.chart || null);
  } catch (e) {
    if (typingBubble) typingBubble.remove();
    appendBubble(e.message || "Something went wrong while getting the answer.", "system-message");
  } finally {
    chatBusy = false;
  }
}

function askPreset(question) {
  closeQuestionMenu();
  const input = document.getElementById("user-input");
  if (input) input.value = question;
  sendMessage(question);
}

async function predictEta() {
  const payload = {
    "Severity": document.getElementById("eta_severity")?.value || "",
    "Client Type": document.getElementById("eta_client_type")?.value || "",
    "Client Name": document.getElementById("eta_client_name")?.value || "",
    "Service Type": document.getElementById("eta_service_type")?.value || "",
    "From Region": document.getElementById("eta_from_region")?.value || "",
    "To Region": document.getElementById("eta_to_region")?.value || "",
    "Fault Layer 1": document.getElementById("eta_fault_layer_1")?.value || "",
    "Fault Layer 2": document.getElementById("eta_fault_layer_2")?.value || "",
    "Fault Layer 3": document.getElementById("eta_fault_layer_3")?.value || "",
    "Ring/Chain": document.getElementById("eta_ring_chain")?.value || "",
    "TT Open Through": document.getElementById("eta_tt_open_through")?.value || "",
    "Capacity_Numeric": document.getElementById("eta_capacity_numeric")?.value || null,
    "System Date&Time": document.getElementById("eta_system_datetime")?.value || null,
    "Notes": document.getElementById("eta_notes")?.value || ""
  };

  const result = document.getElementById("eta-result");
  if (result) result.textContent = "Predicting...";

  try {
    const data = await postJSON("/api/eta/predict", payload);

    if (!data.ok) {
      if (result) result.textContent = data.message || "Prediction failed.";
      return;
    }

    if (result) {
      result.innerHTML = `
        <div><strong>${data.message}</strong></div>
        <div style="margin-top:8px;">Predicted restoration time: <strong>${data.predicted_hours} hours</strong></div>
        <div>Likely range: <strong>${data.lower_bound} - ${data.upper_bound} hours</strong></div>
        <div>Model error estimate (MAE): <strong>${data.mae ?? "n/a"} hours</strong></div>
      `;
    }
  } catch (e) {
    if (result) result.textContent = e.message || "Prediction failed.";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  populateChatStats();
  populateEtaForm();

  const input = document.getElementById("user-input");
  if (input) {
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") sendMessage();
    });
  }

  const modal = document.getElementById("eta-modal");
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeEtaModal();
    });
  }

  // Optional: close question dropdown when clicking outside
  document.addEventListener("click", (e) => {
    const menu = document.querySelector(".question-menu");
    if (!menu) return;
    if (!menu.contains(e.target)) {
      menu.open = false;
    }
  });
});

window.openEtaModal = openEtaModal;
window.closeEtaModal = closeEtaModal;
window.predictEta = predictEta;
window.fillEtaDefaults = fillEtaDefaults;
window.sendMessage = sendMessage;
window.askPreset = askPreset;