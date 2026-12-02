const state = { health: null, metrics: null, predictions: [], filtered: [], options: {} };
const byId = (id) => document.getElementById(id);
const numberFormat = new Intl.NumberFormat("es-ES");
const percentFormat = new Intl.NumberFormat("es-ES", { style: "percent", maximumFractionDigits: 1 });
const displayNames = {
  "PAYLOAD": "PAYLOAD",
  "ROCKET BODY": "ROCKET BODY",
  "DEBRIS": "DEBRIS",
};

function text(id, value) {
  byId(id).textContent = value;
}

function percent(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? percentFormat.format(parsed) : "—";
}

function safeRatio(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? Math.min(1, Math.max(0, parsed)) : 0;
}

function classChip(label) {
  const chip = document.createElement("span");
  chip.className = "class-chip";
  if (label === "DEBRIS") chip.classList.add("debris");
  if (label === "ROCKET BODY") chip.classList.add("rocket");
  chip.textContent = displayNames[label] || label || "Sin clase";
  return chip;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, {
      ...options,
      headers: { "Content-Type": "application/json", ...options.headers },
    });
  } catch {
    throw new Error("No se puede conectar con el dashboard. Comprueba que el servicio está iniciado.");
  }
  let body;
  try {
    body = await response.json();
  } catch {
    throw new Error("El dashboard recibió una respuesta inesperada.");
  }
  if (!response.ok) throw new Error(body.error || "No se pudo completar la solicitud.");
  return body;
}

async function refreshDashboard() {
  const button = byId("refresh-button");
  button.disabled = true;
  button.classList.add("is-loading");
  const results = await Promise.allSettled([
    request("/dashboard-api/health"),
    request("/dashboard-api/metrics"),
    request("/dashboard-api/predictions"),
    request("/dashboard-api/logs"),
    request("/dashboard-api/options"),
  ]);
  const [health, metrics, predictions, logs, options] = results;
  const errors = [];
  if (health.status === "fulfilled") {
    state.health = health.value;
    renderHealth(state.health);
  } else {
    setHealth("offline");
    errors.push(health.reason.message);
  }
  if (metrics.status === "fulfilled") {
    state.metrics = metrics.value;
    renderMetrics(state.metrics);
  } else {
    errors.push(metrics.reason.message);
  }
  if (predictions.status === "fulfilled") {
    state.predictions = Array.isArray(predictions.value) ? predictions.value : [];
    renderPredictions();
  } else {
    errors.push(predictions.reason.message);
  }
  if (logs.status === "fulfilled") {
    byId("recent-logs").textContent = logs.value.join("\n") || "Sin actividad registrada.";
  }
  if (options.status === "fulfilled") {
    state.options = options.value;
    renderOptions(state.options);
  }
  renderAlert(errors.length ? [...new Set(errors)].join(" ") : "");
  const updatedAt = state.metrics?.updated_at;
  text("last-updated", updatedAt ? `Datos del pipeline · ${formatDate(updatedAt)}` : "Actualización completada");
  button.disabled = false;
  button.classList.remove("is-loading");
}

function formatDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "fecha no disponible"
    : new Intl.DateTimeFormat("es-ES", { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function setHealth(status) {
  const pill = byId("service-pill");
  const dot = pill.querySelector(".status-dot");
  pill.className = `service-pill ${status === "ok" ? "" : status === "degraded" ? "degraded" : "offline"}`;
  dot.className = `status-dot ${status === "ok" ? "ok" : status === "degraded" ? "warning" : "error"}`;
  const label = status === "ok" ? "Servicio operativo" : status === "degraded" ? "Servicio degradado" : "API no disponible";
  pill.lastElementChild.textContent = label;
  text("sidebar-status-text", label);
  byId("sidebar-status-dot").className = `status-dot ${status === "ok" ? "ok" : status === "degraded" ? "warning" : "error"}`;
}

function renderHealth(health) {
  const status = health.status === "ok" ? "ok" : "degraded";
  setHealth(status);
  const artifacts = health.artifacts || {};
  const list = byId("artifact-list");
  list.replaceChildren();
  for (const [name, available] of Object.entries(artifacts)) {
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = name;
    const statusLabel = document.createElement("span");
    statusLabel.className = `artifact-state ${available ? "" : "missing"}`;
    const dot = document.createElement("span");
    dot.className = `status-dot ${available ? "ok" : "warning"}`;
    const value = document.createElement("span");
    value.textContent = available ? "Disponible" : "No disponible";
    statusLabel.append(dot, value);
    item.append(label, statusLabel);
    list.append(item);
  }
  if (!Object.keys(artifacts).length) {
    list.innerHTML = '<li class="empty-note">El backend no informó del estado de los artefactos.</li>';
  }
}

function renderMetrics(metrics) {
  const run = metrics.predictions || {};
  const model = metrics.model || {};
  const rowsIn = Number(metrics.rows_in) || 0;
  const rowsValid = Number(metrics.rows_valid) || 0;
  const objects = Number(run.objects) || 0;
  const explained = Number(run.explained) || 0;
  const f1 = safeRatio(model.f1_macro);
  const baseline = safeRatio(model.baseline_f1_macro);
  const accuracy = safeRatio(model.accuracy);
  const errorRate = safeRatio(metrics.error_rate);

  text("metric-rows", numberFormat.format(rowsIn));
  text("metric-valid", `${numberFormat.format(rowsValid)} filas válidas`);
  text("metric-predictions", numberFormat.format(objects));
  text("metric-explained", `${numberFormat.format(explained)} explicaciones generadas`);
  text("metric-f1", percent(model.f1_macro));
  text("metric-baseline", `Baseline: ${percent(model.baseline_f1_macro)}`);
  text("metric-quality", percent(1 - errorRate));
  text("metric-invalid", `${percent(errorRate)} de filas inválidas`);
  text("model-accuracy", percent(model.accuracy));
  text("model-f1", percent(model.f1_macro));
  text("model-f1-label", percent(f1));
  text("baseline-label", percent(baseline));
  byId("model-f1-bar").style.width = `${f1 * 100}%`;
  byId("baseline-bar").style.width = `${baseline * 100}%`;
  renderBars(byId("class-distribution"), run.by_type || {}, "objetos");
  renderRecent(state.predictions);
}

function renderBars(container, values, unit) {
  container.replaceChildren();
  const entries = Object.entries(values).sort((a, b) => Number(b[1]) - Number(a[1]));
  if (!entries.length) {
    const empty = document.createElement("p");
    empty.className = "empty-note";
    empty.textContent = "Esta ejecución no produjo predicciones.";
    container.append(empty);
    return;
  }
  const max = Math.max(...entries.map(([, value]) => Number(value) || 0), 1);
  for (const [label, rawValue] of entries) {
    const value = Number(rawValue) || 0;
    const row = document.createElement("div");
    row.className = "bar-row";
    const name = document.createElement("span");
    name.className = "bar-name";
    name.textContent = label;
    const track = document.createElement("span");
    track.className = "bar-track";
    const fill = document.createElement("span");
    fill.className = "bar-fill";
    fill.style.display = "block";
    const fraction = unit === "probabilidad" ? safeRatio(value) : value / max;
    fill.style.width = `${fraction * 100}%`;
    track.append(fill);
    const count = document.createElement("strong");
    count.className = "bar-count";
    count.title = `${numberFormat.format(value)} ${unit}`;
    count.textContent = unit === "probabilidad" ? percent(value) : numberFormat.format(value);
    row.append(name, track, count);
    container.append(row);
  }
}

function renderOptions(options) {
  for (const [field, values] of [["COUNTRY", options.COUNTRY || []], ["SITE", options.SITE || []]]) {
    const select = document.querySelector(`[name="${field}"]`);
    const previous = select.value;
    select.replaceChildren(new Option("Sin especificar", ""));
    for (const value of values) select.add(new Option(value, value));
    if (values.includes(previous)) select.value = previous;
  }
}

function renderRecent(items) {
  const body = byId("recent-table-body");
  body.replaceChildren();
  const recent = [...items].sort((a, b) => Number(b.PROBABILITY) - Number(a.PROBABILITY)).slice(0, 5);
  if (!recent.length) {
    body.append(emptyRow(3, "No hay predicciones en la última ejecución."));
    return;
  }
  for (const item of recent) {
    const row = document.createElement("tr");
    const objectCell = document.createElement("td");
    const name = document.createElement("span");
    name.className = "object-name";
    name.textContent = item.SATNAME || "Sin nombre";
    const id = document.createElement("span");
    id.className = "object-id";
    id.textContent = item.NORAD_CAT_ID ?? "—";
    objectCell.append(name, id);
    const classCell = document.createElement("td");
    classCell.append(classChip(item.PREDICTED_TYPE));
    const probability = document.createElement("td");
    probability.className = "probability-cell";
    probability.append(probabilityDisplay(item.PROBABILITY));
    row.append(objectCell, classCell, probability);
    body.append(row);
  }
}

function emptyRow(columns, message) {
  const row = document.createElement("tr");
  const cell = document.createElement("td");
  cell.colSpan = columns;
  cell.className = "empty-cell";
  cell.textContent = message;
  row.append(cell);
  return row;
}

function probabilityDisplay(value) {
  const ratio = safeRatio(value);
  const wrapper = document.createElement("span");
  wrapper.className = "probability-line";
  const track = document.createElement("span");
  track.className = "bar-track";
  const fill = document.createElement("span");
  fill.className = "bar-fill";
  fill.style.display = "block";
  fill.style.width = `${ratio * 100}%`;
  track.append(fill);
  const label = document.createElement("strong");
  label.textContent = percent(value);
  wrapper.append(track, label);
  return wrapper;
}

function renderPredictions() {
  const classes = [...new Set(state.predictions.map((item) => item.PREDICTED_TYPE).filter(Boolean))].sort();
  const classFilter = byId("class-filter");
  const previous = classFilter.value;
  classFilter.replaceChildren(new Option("Todas las clases", ""));
  for (const value of classes) classFilter.add(new Option(value, value));
  if (classes.includes(previous)) classFilter.value = previous;
  renderRecent(state.predictions);
  filterPredictions();
}

function filterPredictions() {
  const query = byId("search-input").value.trim().toLocaleLowerCase("es");
  const selectedClass = byId("class-filter").value;
  const minimum = Number(byId("confidence-filter").value) / 100;
  byId("confidence-value").textContent = `${Math.round(minimum * 100)}%`;
  state.filtered = state.predictions
    .filter((item) => {
      const searchable = `${item.SATNAME || ""} ${item.NORAD_CAT_ID ?? ""}`.toLocaleLowerCase("es");
      return (!query || searchable.includes(query))
        && (!selectedClass || item.PREDICTED_TYPE === selectedClass)
        && safeRatio(item.PROBABILITY) >= minimum;
    })
    .sort((a, b) => Number(b.PROBABILITY) - Number(a.PROBABILITY));
  const body = byId("explorer-table-body");
  body.replaceChildren();
  for (const item of state.filtered) {
    const row = document.createElement("tr");
    for (const value of [item.NORAD_CAT_ID ?? "—", item.SATNAME || "Sin nombre", item.OBJECT_TYPE || "—"]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    const prediction = document.createElement("td");
    prediction.append(classChip(item.PREDICTED_TYPE));
    const probability = document.createElement("td");
    probability.className = "probability-cell";
    probability.append(probabilityDisplay(item.PROBABILITY));
    const explanation = document.createElement("td");
    explanation.className = "explanation-cell";
    explanation.title = item.EXPLANATION || "";
    explanation.textContent = item.EXPLANATION || "—";
    row.append(prediction, probability, explanation);
    body.append(row);
  }
  if (!state.filtered.length) body.append(emptyRow(6, ""));
  byId("empty-results").hidden = state.filtered.length > 0;
  text("results-count", `${numberFormat.format(state.filtered.length)} de ${numberFormat.format(state.predictions.length)} objetos`);
  byId("export-button").disabled = !state.filtered.length;
}

function exportCsv() {
  if (!state.filtered.length) return;
  const columns = ["NORAD_CAT_ID", "SATNAME", "OBJECT_TYPE", "PREDICTED_TYPE", "PROBABILITY", "EXPLANATION"];
  const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const lines = [columns.map(quote).join(",")];
  for (const item of state.filtered) lines.push(columns.map((key) => quote(item[key])).join(","));
  const blob = new Blob(["\uFEFF", lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a");
  const url = URL.createObjectURL(blob);
  link.href = url;
  link.download = "orbit-watch-predicciones.csv";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setView(name) {
  const labels = { overview: "Resumen", explorer: "Explorar objetos", predict: "Nueva predicción" };
  for (const view of Object.keys(labels)) byId(`view-${view}`).hidden = view !== name;
  for (const button of document.querySelectorAll(".nav-item")) {
    button.classList.toggle("active", button.dataset.view === name);
    button.setAttribute("aria-current", button.dataset.view === name ? "page" : "false");
  }
  text("breadcrumb-current", labels[name]);
  if (name === "explorer") byId("search-input").focus({ preventScroll: true });
}

function renderAlert(message) {
  const alert = byId("global-alert");
  alert.textContent = message;
  alert.hidden = !message;
}

async function submitPrediction(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const values = new FormData(form);
  const numeric = (name) => values.get(name) === "" ? null : Number(values.get(name));
  const payload = {
    LAUNCH: values.get("LAUNCH"),
    DECAY: values.get("DECAY") || "",
    APOGEE: numeric("APOGEE"),
    PERIGEE: numeric("PERIGEE"),
    PERIOD: numeric("PERIOD"),
    INCLINATION: numeric("INCLINATION"),
    COUNTRY: values.get("COUNTRY") || "",
    SITE: values.get("SITE") || "",
    RCS_SIZE: values.get("RCS_SIZE") || "",
    explain: values.get("explain") === "on",
  };
  const button = byId("predict-button");
  button.disabled = true;
  button.textContent = "Clasificando…";
  byId("prediction-error").hidden = true;
  try {
    const result = await request("/dashboard-api/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    renderPredictionResult(result);
  } catch (error) {
    byId("prediction-error").textContent = error.message;
    byId("prediction-error").hidden = false;
  } finally {
    button.disabled = false;
    button.innerHTML = '<span aria-hidden="true">✳</span> Clasificar objeto';
  }
}

function renderPredictionResult(result) {
  const prediction = result.prediction || {};
  text("result-class", prediction.object_type || "Sin resultado");
  text("result-confidence", percent(prediction.probability));
  renderBars(byId("result-bars"), prediction.probabilities || {}, "probabilidad");
  byId("result-placeholder").hidden = true;
  byId("prediction-result").hidden = false;
  const explanationBox = byId("explanation-box");
  const explanation = result.explanation || result.explanation_error;
  explanationBox.hidden = !explanation;
  if (explanation) {
    byId("result-explanation").textContent = explanation;
    if (result.explanation_error) {
      byId("result-explanation").classList.add("explanation-unavailable");
    } else {
      byId("result-explanation").classList.remove("explanation-unavailable");
    }
  }
}

function applySample() {
  const form = byId("prediction-form");
  form.elements.LAUNCH.value = "2020-05-01";
  form.elements.DECAY.value = "";
  form.elements.APOGEE.value = "550";
  form.elements.PERIGEE.value = "540";
  form.elements.PERIOD.value = "95";
  form.elements.INCLINATION.value = "53";
  form.elements.COUNTRY.value = state.options.COUNTRY?.includes("US") ? "US" : "";
  form.elements.SITE.value = state.options.SITE?.includes("AFETR") ? "AFETR" : "";
  form.elements.RCS_SIZE.value = "SMALL";
  form.elements.explain.checked = false;
}

document.querySelectorAll("[data-view]").forEach((button) => {
  button.addEventListener("click", () => setView(button.dataset.view));
});
byId("refresh-button").addEventListener("click", refreshDashboard);
byId("search-input").addEventListener("input", filterPredictions);
byId("class-filter").addEventListener("change", filterPredictions);
byId("confidence-filter").addEventListener("input", filterPredictions);
byId("export-button").addEventListener("click", exportCsv);
byId("clear-filters").addEventListener("click", () => {
  byId("search-input").value = "";
  byId("class-filter").value = "";
  byId("confidence-filter").value = "0";
  filterPredictions();
});
byId("prediction-form").addEventListener("submit", submitPrediction);
byId("prediction-form").addEventListener("reset", () => {
  byId("prediction-result").hidden = true;
  byId("result-placeholder").hidden = false;
  byId("prediction-error").hidden = true;
});
byId("sample-button").addEventListener("click", applySample);
refreshDashboard();
