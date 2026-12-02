const MISSING_FILTER = "__MISSING__";
const SORTABLE_COLUMNS = [
  ["NORAD_CAT_ID", "NORAD ID"],
  ["SATNAME", "Nombre"],
  ["OBJECT_TYPE", "Tipo en catálogo"],
  ["PREDICTED_TYPE", "Clase predicha"],
  ["PROBABILITY", "Probabilidad"],
  ["EXPLANATION", "Explicación"],
];
const state = {
  predictions: [],
  filtered: [],
  sortColumn: null,
  sortDirection: "desc",
};
const byId = (id) => document.getElementById(id);
const numberFormat = new Intl.NumberFormat("es-ES");
const percentFormat = new Intl.NumberFormat("es-ES", {
  style: "percent",
  maximumFractionDigits: 1,
});
const displayNames = {
  PAYLOAD: "PAYLOAD",
  "ROCKET BODY": "ROCKET BODY",
  DEBRIS: "DEBRIS",
};

function safeRatio(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? Math.min(1, Math.max(0, parsed)) : 0;
}

function percent(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? percentFormat.format(parsed) : "—";
}

export function createClassChip(label) {
  const chip = document.createElement("span");
  chip.className = "class-chip";
  if (label === "DEBRIS") chip.classList.add("debris");
  if (label === "ROCKET BODY") chip.classList.add("rocket");
  chip.textContent = displayNames[label] || label || "Sin clase";
  return chip;
}

export function createProbabilityDisplay(value) {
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

export function createEmptyRow(columns, message) {
  const row = document.createElement("tr");
  const cell = document.createElement("td");
  cell.colSpan = columns;
  cell.className = "empty-cell";
  cell.textContent = message;
  row.append(cell);
  return row;
}

function updateFilterOptions(select, field, allLabel) {
  const previous = select.value;
  const values = [...new Set(
    state.predictions.map((item) => item[field]).filter((value) => value != null && value !== ""),
  )].sort((a, b) => String(a).localeCompare(String(b), "es", { numeric: true }));
  select.replaceChildren(new Option(allLabel, ""), new Option("Sin especificar", MISSING_FILTER));
  for (const value of values) select.add(new Option(value, value));
  if ([...select.options].some((option) => option.value === previous)) select.value = previous;
}

function matchesFilters(item) {
  const query = byId("search-input").value.trim().toLocaleLowerCase("es");
  const searchable = `${item.SATNAME || ""} ${item.NORAD_CAT_ID ?? ""}`.toLocaleLowerCase("es");
  const classFilter = byId("class-filter").value;
  const catalogTypeFilter = byId("object-type-filter").value;
  const explanationFilter = byId("explanation-filter").value;
  const minimum = Number(byId("confidence-filter").value) / 100;
  const hasExplanation = Boolean(String(item.EXPLANATION ?? "").trim());

  return (!query || searchable.includes(query))
    && (!classFilter || (classFilter === MISSING_FILTER
      ? !String(item.PREDICTED_TYPE ?? "").trim()
      : item.PREDICTED_TYPE === classFilter))
    && (!catalogTypeFilter || (catalogTypeFilter === MISSING_FILTER
      ? !String(item.OBJECT_TYPE ?? "").trim()
      : item.OBJECT_TYPE === catalogTypeFilter))
    && (!explanationFilter || (explanationFilter === "available"
      ? hasExplanation
      : !hasExplanation))
    && safeRatio(item.PROBABILITY) >= minimum;
}

function compareValues(left, right, column) {
  if (column === "NORAD_CAT_ID" || column === "PROBABILITY") {
    const leftNumber = Number(left);
    const rightNumber = Number(right);
    if (Number.isFinite(leftNumber) && Number.isFinite(rightNumber)) {
      return leftNumber - rightNumber;
    }
  }
  return String(left).localeCompare(String(right), "es", {
    numeric: true,
    sensitivity: "base",
  });
}

function sortedPredictions(items) {
  const column = state.sortColumn || "PROBABILITY";
  const direction = state.sortColumn ? state.sortDirection : "desc";
  const multiplier = direction === "asc" ? 1 : -1;

  return items
    .map((item, index) => ({ item, index }))
    .sort((left, right) => {
      const leftValue = left.item[column];
      const rightValue = right.item[column];
      const leftMissing = leftValue == null || leftValue === "";
      const rightMissing = rightValue == null || rightValue === "";
      if (leftMissing !== rightMissing) return leftMissing ? 1 : -1;
      if (leftMissing) return left.index - right.index;
      return compareValues(leftValue, rightValue, column) * multiplier
        || left.index - right.index;
    })
    .map(({ item }) => item);
}

function updateSortControls() {
  for (const heading of document.querySelectorAll("[data-sort-column]")) {
    const column = heading.dataset.sortColumn;
    const active = state.sortColumn === column;
    const button = heading.querySelector("button");
    const label = SORTABLE_COLUMNS.find(([key]) => key === column)?.[1] || column;
    heading.setAttribute(
      "aria-sort",
      active ? (state.sortDirection === "asc" ? "ascending" : "descending") : "none",
    );
    button.setAttribute(
      "aria-label",
      `Ordenar por ${label} ${active && state.sortDirection === "desc" ? "ascendente" : "descendente"}`,
    );
    heading.querySelector(".sort-indicator").textContent = active
      ? (state.sortDirection === "asc" ? "↑" : "↓")
      : "↕";
  }

  const activeColumn = SORTABLE_COLUMNS.find(([key]) => key === state.sortColumn);
  byId("sort-status").textContent = activeColumn
    ? `Ordenadas por ${activeColumn[1].toLocaleLowerCase("es")} · ${state.sortDirection === "desc" ? "descendente" : "ascendente"}`
    : "Orden inicial: probabilidad descendente";
}

function renderRows() {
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
    prediction.append(createClassChip(item.PREDICTED_TYPE));
    const probability = document.createElement("td");
    probability.className = "probability-cell";
    probability.append(createProbabilityDisplay(item.PROBABILITY));
    const explanation = document.createElement("td");
    explanation.className = "explanation-cell";
    explanation.title = item.EXPLANATION || "";
    explanation.textContent = item.EXPLANATION || "—";
    row.append(prediction, probability, explanation);
    body.append(row);
  }
  if (!state.filtered.length) body.append(createEmptyRow(6, ""));
}

function render() {
  byId("confidence-value").textContent = `${byId("confidence-filter").value}%`;
  state.filtered = sortedPredictions(state.predictions.filter(matchesFilters));
  renderRows();
  updateSortControls();
  byId("empty-results").hidden = state.filtered.length > 0;
  byId("export-button").disabled = !state.filtered.length;
  byId("clear-filters").disabled = !hasActiveFilters();
  byId("results-count").textContent =
    `${numberFormat.format(state.filtered.length)} de ${numberFormat.format(state.predictions.length)} objetos`;
}

function hasActiveFilters() {
  return Boolean(
    byId("search-input").value.trim()
    || byId("class-filter").value
    || byId("object-type-filter").value
    || byId("explanation-filter").value
    || Number(byId("confidence-filter").value) > 0,
  );
}

function clearFilters() {
  byId("search-input").value = "";
  byId("class-filter").value = "";
  byId("object-type-filter").value = "";
  byId("explanation-filter").value = "";
  byId("confidence-filter").value = "0";
  render();
}

function sortBy(column) {
  if (state.sortColumn === column) {
    state.sortDirection = state.sortDirection === "desc" ? "asc" : "desc";
  } else {
    state.sortColumn = column;
    state.sortDirection = "desc";
  }
  render();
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

export function createPredictionExplorer() {
  byId("search-input").addEventListener("input", render);
  byId("class-filter").addEventListener("change", render);
  byId("object-type-filter").addEventListener("change", render);
  byId("explanation-filter").addEventListener("change", render);
  byId("confidence-filter").addEventListener("input", render);
  byId("export-button").addEventListener("click", exportCsv);
  byId("clear-filters").addEventListener("click", clearFilters);
  for (const heading of document.querySelectorAll("[data-sort-column]")) {
    heading.querySelector("button").addEventListener(
      "click",
      () => sortBy(heading.dataset.sortColumn),
    );
  }
  render();

  return {
    setPredictions(predictions) {
      state.predictions = Array.isArray(predictions) ? predictions : [];
      updateFilterOptions(byId("class-filter"), "PREDICTED_TYPE", "Todas las clases");
      updateFilterOptions(byId("object-type-filter"), "OBJECT_TYPE", "Todos los tipos");
      render();
    },
  };
}
