let __aggFieldTouched = false;

function getSchema() {
  return window.APP_SCHEMA || { columns: [] };
}

function safeGet(id) {
  return document.getElementById(id);
}

function fillSelect(id, items, placeholder) {
  const sel = safeGet(id);
  if (!sel) return;

  sel.innerHTML = "";

  if (placeholder !== null && placeholder !== undefined) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = placeholder;
    sel.appendChild(opt);
  }

  (items || []).forEach(item => {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent = item;
    sel.appendChild(opt);
  });
}

function toggleAggField() {
  const funcEl = safeGet("agg-func");
  const aggField = safeGet("agg-field");
  if (!funcEl || !aggField) return;

  const func = funcEl.value;

  // Keep it enabled for both COUNT(*) and COUNT(field)
  // We only change the placeholder-like UX by updating the first option text.
  const firstOpt = aggField.options && aggField.options.length > 0 ? aggField.options[0] : null;

  if (func === "count") {
    aggField.disabled = false;
    if (firstOpt && firstOpt.value === "") {
      firstOpt.textContent = "Count All Rows (COUNT(*))";
    }
  } else {
    aggField.disabled = false;
    if (firstOpt && firstOpt.value === "") {
      firstOpt.textContent = "Choose Aggregate Field";
    }
  }

  __aggFieldTouched = true;
}

function populateFields() {
  const schema = getSchema();
  const cols = schema.columns || [];

  // If these elements do not exist, we are not on the search page.
  const searchField = safeGet("search-field");
  const sortField = safeGet("sort-field");
  const groupField = safeGet("group-field");
  const aggField = safeGet("agg-field");
  const mttrGroupField = safeGet("mttr-group-field");
  const aggFunc = safeGet("agg-func");

  if (!searchField && !sortField && !groupField && !aggField && !mttrGroupField) {
    return;
  }

  fillSelect("search-field", ["all", ...cols], "All Fields");
  fillSelect("sort-field", ["", ...cols], "No Sorting");
  fillSelect("group-field", cols, "Choose Group Field");
  fillSelect("agg-field", ["", ...cols], "Count All Rows (COUNT(*))");
  fillSelect(
    "mttr-group-field",
    [schema.district_col || "", ...cols].filter(Boolean),
    schema.district_col || "Choose District Field"
  );

  if (aggFunc) {
    aggFunc.addEventListener("change", toggleAggField);
  }

  toggleAggField();
}

function renderTable(rows, columns) {
  const thead = document.querySelector("#results-table thead");
  const tbody = document.querySelector("#results-table tbody");
  if (!thead || !tbody) return;

  thead.innerHTML = "";
  tbody.innerHTML = "";

  if (!rows || rows.length === 0) {
    tbody.innerHTML = `<tr><td>No rows found.</td></tr>`;
    return;
  }

  const cols = columns && columns.length ? columns : Object.keys(rows[0]);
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
      const v = row[c];
      td.textContent = (v === null || v === undefined) ? "" : String(v);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}

function showResult(message, rows, columns) {
  const meta = safeGet("result-meta");
  const summary = safeGet("result-summary");

  if (meta) meta.textContent = message || "Done";
  if (summary) {
    summary.innerHTML = `<span class="badge">Success</span> ${message || ""}`;
  }

  renderTable(rows || [], columns || []);
}

function showError(message) {
  const meta = safeGet("result-meta");
  const summary = safeGet("result-summary");

  if (meta) meta.textContent = "Error";
  if (summary) {
    summary.innerHTML = `<span class="badge" style="background:rgba(245,158,11,.12);color:#fde68a;">Error</span> ${message}`;
  }

  renderTable([], []);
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

async function runSearch() {
  try {
    const searchValue = safeGet("search-value");
    const searchField = safeGet("search-field");
    const searchOperator = safeGet("search-operator");
    const sortField = safeGet("sort-field");
    const sortDir = safeGet("sort-dir");
    const searchLimit = safeGet("search-limit");

    if (!searchValue || !searchField || !searchOperator || !sortField || !sortDir || !searchLimit) {
      showError("Search form is not available on this page.");
      return;
    }

    const payload = {
      query: searchValue.value,
      field: searchField.value,
      operator: searchOperator.value,
      value: searchValue.value,
      sort_field: sortField.value,
      sort_dir: sortDir.value,
      limit: searchLimit.value
    };

    const data = await postJSON("/api/search", payload);
    if (!data.ok) return showError(data.message || "Search failed");
    showResult(data.message, data.rows, data.columns);
  } catch (e) {
    showError(e.message || "Something went wrong while getting the answer.");
  }
}

async function lookupTicket() {
  try {
    const ticketNoEl = safeGet("lookup-ticket");
    const scridEl = safeGet("lookup-scrid");

    if (!ticketNoEl || !scridEl) {
      showError("Lookup form is not available on this page.");
      return;
    }

    const ticketNo = ticketNoEl.value.trim();
    const scrid = scridEl.value.trim();

    const data = await postJSON("/api/lookup", { ticket_no: ticketNo, scrid: scrid });
    if (!data.ok) return showError(data.message || "Lookup failed");
    showResult(data.message, data.rows, data.columns);
  } catch (e) {
    showError(e.message || "Lookup failed");
  }
}

async function runAggregate() {
  try {
    const groupField = safeGet("group-field");
    const aggField = safeGet("agg-field");
    const aggFunc = safeGet("agg-func");
    const aggLimit = safeGet("agg-limit");

    if (!groupField || !aggField || !aggFunc || !aggLimit) {
      showError("Aggregation form is not available on this page.");
      return;
    }

    const payload = {
      group_field: groupField.value,
      agg_field: aggField.value,
      agg_func: aggFunc.value,
      sort_dir: "desc",
      limit: aggLimit.value
    };

    const data = await postJSON("/api/aggregate", payload);
    if (!data.ok) return showError(data.message || "Aggregation failed");
    showResult(data.message, data.rows, data.columns);
  } catch (e) {
    showError(e.message || "Aggregation failed");
  }
}

async function runMTTR() {
  try {
    const mttrGroupField = safeGet("mttr-group-field");

    if (!mttrGroupField) {
      showError("MTTR form is not available on this page.");
      return;
    }

    const payload = { group_field: mttrGroupField.value };
    const data = await postJSON("/api/mttr", payload);
    if (!data.ok) return showError(data.message || "MTTR failed");
    showResult(data.message, data.rows, data.columns);
  } catch (e) {
    showError(e.message || "MTTR failed");
  }
}

function resetSearch() {
  const ids = ["search-value", "lookup-ticket", "lookup-scrid"];
  ids.forEach(id => {
    const el = safeGet(id);
    if (el) el.value = "";
  });

  const meta = safeGet("result-meta");
  const summary = safeGet("result-summary");
  const thead = document.querySelector("#results-table thead");
  const tbody = document.querySelector("#results-table tbody");

  if (meta) meta.textContent = "Waiting for a query";
  if (summary) summary.innerHTML = "";
  if (thead) thead.innerHTML = "";
  if (tbody) tbody.innerHTML = "";
}

document.addEventListener("DOMContentLoaded", () => {
  populateFields();
});

window.runSearch = runSearch;
window.lookupTicket = lookupTicket;
window.runAggregate = runAggregate;
window.runMTTR = runMTTR;
window.resetSearch = resetSearch;
window.toggleAggField = toggleAggField;