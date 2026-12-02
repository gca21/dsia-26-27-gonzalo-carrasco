import {
  createClassChip,
  createEmptyRow,
  createPredictionExplorer,
  createProbabilityDisplay,
} from "./prediction-explorer.js";

const state = { health: null, metrics: null, predictions: [], options: {} };
const byId = (id) => document.getElementById(id);
const numberFormat = new Intl.NumberFormat("es-ES");
const percentFormat = new Intl.NumberFormat("es-ES", { style: "percent", maximumFractionDigits: 1 });
const explorer = createPredictionExplorer();
let refreshing = false;
let refreshTimer;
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
  if (refreshing) return;
  refreshing = true;
  let retrySoon = false;
  try {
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
      renderRecent(state.predictions);
      explorer.setPredictions(state.predictions);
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
    retrySoon = errors.length > 0;
    const updatedAt = state.metrics?.updated_at;
    text("last-updated", updatedAt ? `Datos del pipeline · ${formatDate(updatedAt)}` : "Actualización completada");
  } finally {
    refreshing = false;
    window.clearTimeout(refreshTimer);
    refreshTimer = window.setTimeout(
      refreshDashboard,
      retrySoon ? 30 * 1000 : 5 * 60 * 1000,
    );
  }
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
    body.append(createEmptyRow(3, "No hay predicciones en la última ejecución."));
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
    classCell.append(createClassChip(item.PREDICTED_TYPE));
    const probability = document.createElement("td");
    probability.className = "probability-cell";
    probability.append(createProbabilityDisplay(item.PROBABILITY));
    row.append(objectCell, classCell, probability);
    body.append(row);
  }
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
byId("prediction-form").addEventListener("submit", submitPrediction);
byId("prediction-form").addEventListener("reset", () => {
  byId("prediction-result").hidden = true;
  byId("result-placeholder").hidden = false;
  byId("prediction-error").hidden = true;
});
byId("sample-button").addEventListener("click", applySample);
refreshDashboard();
