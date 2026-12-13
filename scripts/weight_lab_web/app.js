import {ActivationView} from "./activation_view.js";
import {drawHeatmap, drawPlot} from "./charts.js";
import {StudyView} from "./study_view.js";

const $ = id => document.getElementById(id);
const state = {
  token: "",
  inventory: [],
  architecture: null,
  comparison: null,
  probe: null,
  selected: null,
  busy: false,
  runningAction: null,
  preview: null,
  generation: 0,
  indexLimit: 30,
  view: "weights",
};

function fmt(value) {
  if (value == null) return "—";
  if (value !== 0 && Math.abs(value) < 0.001) return value.toExponential(2);
  return Number(value).toLocaleString(undefined, {maximumFractionDigits: 4});
}

function percent(value) {
  if (value == null) return "—";
  if (value !== 0 && Math.abs(value) < 0.00001) return (value * 100).toExponential(2) + "%";
  return (value * 100).toFixed(3) + "%";
}

const cosine = value => value == null ? "—" : value.toFixed(8);
const shortName = name => name.replace("model.language_model.layers.", "layer ").replace(/^model\./, "");

async function api(path, body) {
  const options = body ? {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Lab-Token": state.token},
    body: JSON.stringify(body),
  } : {};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function status(text, error = false) {
  $("status-text").textContent = text;
  $("status").classList.toggle("error", error);
  if (state.runningAction === "trace") $("trace-message").textContent = text;
  if (state.runningAction === "study") studyView.message(text, error);
}

function setBusy(busy) {
  state.busy = busy;
  const controls = ["base", "candidate", "compare", "audit", "inspect", "preview", "export", "method", "alpha", "rank", "seed", "confirm"];
  for (const id of controls) $(id).disabled = busy;
  $("progress").hidden = !busy;
  $("status").setAttribute("aria-busy", String(busy));
  activationView.setBusy(busy);
  studyView.setBusy(busy);
  eligibility();
}

function eligibility() {
  const tensor = state.selected;
  const editable = Boolean(
    tensor && tensor.component === "backbone" && tensor.layer >= 0 && tensor.layer < 24
    && tensor.shape.length === 2 && tensor.parameters <= 16777216 && $("candidate").value,
  );
  $("inspect").disabled = state.busy || !tensor || tensor.parameters > 16777216;
  $("preview").disabled = state.busy || !editable;
  $("compare").disabled = state.busy || !$("candidate").value;
  $("export").disabled = state.busy || !editable || state.preview !== bodyFingerprint() || !$("confirm").checked;
  $("recipe-hint").textContent = editable
    ? "Preview first. No weights are written."
    : "Choose two checkpoints and a backbone matrix (up to 16M values).";
  $("rank").disabled = state.busy || $("method").value !== "lowrank";
}

function invalidatePreview() {
  state.preview = null;
  $("preview-result").hidden = true;
  $("confirm").checked = false;
  $("export-result").textContent = "";
  eligibility();
}
function renderIndex() {
  const search = $("search").value.toLowerCase();
  const component = $("component").value;
  const rows = state.inventory.filter(tensor =>
    (!component || tensor.component === component) && tensor.name.toLowerCase().includes(search));
  $("tensor-count").textContent = rows.length + "/" + state.inventory.length;
  const fragment = document.createDocumentFragment();
  for (const row of rows.slice(0, state.indexLimit)) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tensor-row";
    button.setAttribute("aria-pressed", String(state.selected?.name === row.name));
    const title = document.createElement("span");
    title.textContent = shortName(row.name);
    const metadata = document.createElement("small");
    metadata.textContent = row.shape.join(" × ") + " / " + row.dtype + " / " + row.component;
    button.append(title, metadata);
    button.addEventListener("click", () => selectTensor(row));
    fragment.append(button);
  }
  if (rows.length > state.indexLimit) {
    const more = document.createElement("button");
    more.type = "button";
    more.className = "tensor-row";
    more.textContent = "Show 30 more (" + (rows.length - state.indexLimit) + " remaining)";
    more.addEventListener("click", () => {
      state.indexLimit += 30;
      renderIndex();
    });
    fragment.append(more);
  }
  if (!rows.length) {
    const message = document.createElement("p");
    message.className = "subtle";
    message.textContent = "No matching tensors. Clear your search or component filter.";
    fragment.append(message);
  }
  $("tensors").replaceChildren(fragment);
}

function selectTensor(row) {
  if (state.busy) return;
  state.selected = row;
  $("tensor-name").textContent = row.name;
  $("tensor-meta").textContent = row.shape.join(" × ") + " / " + fmt(row.parameters) + " parameters / " + row.dtype + " / " + row.component;
  $("probe").hidden = true;
  $("probe-empty").hidden = false;
  $("view-label").textContent = "Ready to inspect";
  invalidatePreview();
  renderIndex();
  if (state.view === "weights") renderWeightMap();
  saveURL();
}
function saveURL() {
  const parameters = new URLSearchParams();
  for (const id of ["base", "candidate", "component"]) {
    parameters.set(id, $(id).value);
  }
  if ($("search").value) parameters.set("search", $("search").value);
  if (state.selected) parameters.set("tensor", state.selected.name);
  parameters.set("view", state.view);
  if (state.view === "activations" && activationView.traceId) {
    parameters.set("trace", activationView.traceId);
  }
  if (state.view === "studies" && studyView.study) {
    parameters.set("study", studyView.study.id);
    if (studyView.runId) parameters.set("run", studyView.runId);
  }
  history.replaceState(null, "", "?" + parameters);
}

async function inventory(preferred) {
  const generation = ++state.generation;
  const model = encodeURIComponent($("base").value);
  const [rows, architecture] = await Promise.all([
    api("/api/inventory/" + model),
    api("/api/architecture/" + model),
  ]);
  if (generation !== state.generation) return;
  state.inventory = rows;
  state.architecture = architecture;
  studyView.setMatrices(rows);
  state.selected = null;
  const selected = rows.find(tensor => tensor.name === preferred)
    || rows.find(tensor => tensor.component === "backbone" && tensor.name.endsWith("out_proj.weight"))
    || rows.find(tensor => tensor.component === "backbone" && tensor.shape.length === 2);
  if (selected) selectTensor(selected);
  else renderIndex();
  const parameters = rows.reduce((sum, tensor) => sum + tensor.parameters, 0);
  $("source-note").textContent = fmt(parameters) + " parameters / " + rows.length + " tensors. Header inventory only; this is not a numerical audit.";
  $("path-layer-count").textContent = architecture.layers.length + " configured layers, no on/off switches";
  if (state.view === "weights") renderWeightMap();
  status("Ready. Select a tensor or compare the two checkpoints.");
}
function request(action) {
  return {
    action,
    base: $("base").value,
    candidate: $("candidate").value || null,
    tensor: state.selected?.name,
    method: $("method").value,
    alpha: Number($("alpha").value),
    rank: Number($("rank").value),
    seed: Number($("seed").value),
  };
}
async function run(action) {
  if (state.busy) return;
  state.runningAction = action;
  const body = request(action);
  if (action === "audit") body.candidate = null;
  if (action === "export") body.confirm_copy = $("confirm").checked;
  if (action === "trace") {
    Object.assign(body, activationView.request());
    if (!body.trace_candidate) body.candidate = null;
  }
  if (action === "study") Object.assign(body, studyView.request());
  setBusy(true);
  $("download").hidden = true;
  const messages = {
    export: "Creating an isolated checkpoint copy. This can take several minutes.",
    trace: "Starting a CPU text-prefill trace. Your prompt will be saved locally.",
    study: "Starting the locked CPU study stage. No original weights are modified.",
  };
  status(messages[action] || "Reading real weights on CPU…");
  $("progress").value = 0;
  try {
    const {id} = await api("/api/jobs", body);
    if (action === "study") studyView.started(id);
    localStorage.setItem("weight-lab-job", id);
    await watch(id, action);
  } catch (error) {
    status(error.message, true);
    setBusy(false);
    state.runningAction = null;
  }
}

async function watch(id, action) {
  try {
    const job = await api("/api/jobs/" + id);
    $("progress").value = job.progress;
    if (["error", "cancelled"].includes(job.status)) {
      localStorage.removeItem("weight-lab-job");
      setBusy(false);
      if (action === "study") await studyView.finished(job);
      status(job.message, true);
      state.runningAction = null;
      return;
    }
    if (job.status !== "done") {
      status(job.message);
      window.setTimeout(() => watch(id, action), 700);
      return;
    }
    localStorage.removeItem("weight-lab-job");
    $("download").href = "/api/reports/" + job.report;
    $("download").hidden = false;
    const result = job.result;
    if (action === "inspect") showProbe(result);
    if (action === "compare") showComparison(result);
    if (action === "trace") {
      activationView.show(result, id);
      setView("activations");
    }
    if (action === "study") {
      setBusy(false);
      await studyView.finished(job);
      setView("studies");
    }
    if (action === "audit") {
      $("audit-result").hidden = false;
      $("audit-summary").textContent = `Scanned ${result.tensors.length} main tensors and ${result.codec_tensors.length} codec tensors. Non-finite values: ${result.nonfinite}. Tensor SHA-256 hashes are in the JSON report.`;
    }
    if (action === "preview") {
      state.preview = JSON.stringify({...job.request, action: "preview"});
      $("preview-result").hidden = false;
      metricList($("preview-metrics"), [
        ["Relative L2", percent(result.geometry.relative_l2)],
        ["Changed values", fmt(result.geometry.changed_elements)],
        ["Stored as", result.storage_dtype],
      ]);
      showProbe({...result, view: "preview delta"});
    }
    if (action === "export") {
      $("export-result").textContent = "Verified copy: outputs/weight-lab/" + result.candidate + ". Not evaluated or activated.";
      $("confirm").checked = false;
    }
    setBusy(false);
    const resultNote = ["trace", "study"].includes(action)
      ? "CPU measurements saved; original weights unchanged."
      : "Saved locally; no inference performed.";
    status(`Completed in ${job.elapsed_s.toFixed(1)} s. ${resultNote}`);
    state.runningAction = null;
  } catch (error) {
    localStorage.removeItem("weight-lab-job");
    status(error.message, true);
    setBusy(false);
    state.runningAction = null;
  }
}

function bodyFingerprint() {
  return JSON.stringify(request("preview"));
}
function metricList(target, rows) {
  const entries = rows.map(([label, value]) => {
    const entry = document.createElement("div");
    const name = document.createElement("dt");
    const measurement = document.createElement("dd");
    name.textContent = label;
    measurement.textContent = value;
    entry.append(name, measurement);
    return entry;
  });
  target.replaceChildren(...entries);
}
function showProbe(probe) {
  state.probe = probe;
  $("probe-empty").hidden = true;
  $("probe").hidden = false;
  $("view-label").textContent = probe.view;
  const statistics = probe.stats;
  const geometry = probe.geometry;
  const measurements = geometry ? [
    ["Delta L2", fmt(geometry.delta_l2)],
    ["Relative L2", percent(geometry.relative_l2)],
    ["Cosine", cosine(geometry.cosine)],
    ["Changed values", fmt(geometry.changed_elements)],
  ] : [
    ["RMS", fmt(statistics.rms)],
    ["Min", fmt(statistics.min)],
    ["Max", fmt(statistics.max)],
    ["Non-finite", fmt(statistics.nonfinite)],
  ];
  metricList($("metrics"), measurements);
  $("heatmap-title").textContent = probe.view === "weight" ? "Sampled weights" : "Sampled delta";
  $("heatmap-range").textContent = "±" + fmt(probe.heatmap_scale);
  $("heatmap-note").textContent = probe.heatmap_note + ". Rows × columns; same signed scale across all samples.";
  heatmap(probe.heatmap, probe.heatmap_scale, probe.shape);

  const spectrum = probe.spectrum;
  if (spectrum?.singular_values?.length) {
    $("spectrum-title").textContent = probe.view === "preview delta" ? "Source delta singular values" : "Leading singular values";
    plot("spectrum", spectrum.singular_values, "Rank", "Singular value", 0, spectrum.singular_values.length - 1, false, true);
    const sourceNote = probe.view === "preview delta" ? " Source delta before scaling and storage rounding." : "";
    $("spectrum-note").textContent = `Approximate top ${spectrum.singular_values.length}: ${percent(spectrum.cumulative_energy.at(-1))} of Frobenius energy. Seed ${spectrum.seed}.` + sourceNote;
  } else {
    const canvas = $("spectrum");
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    $("spectrum-note").textContent = "No spectral estimate for this probe. Inspect a matrix, or preview low-rank truncation.";
  }
  plot("histogram", probe.histogram.counts, "Tensor value", "Sample count", probe.histogram.edges[0], probe.histogram.edges.at(-1), true);
  $("histogram-note").textContent = `${fmt(probe.histogram.sample_size)} evenly spaced values, 48 bins. This is a sample, not a full histogram.`;
}
function heatmap(values, scale, shape) {
  drawHeatmap($("heatmap"), values, {
    scale,
    xLabel: "Column index",
    yLabel: "Row index",
    xEnd: String(shape.at(-1) - 1),
    yEnd: String(shape[0] - 1),
  });
}
function plot(id, values, xlabel, ylabel, xmin, xmax, bars=false, rank=false) {
  drawPlot($(id), values, {
    xLabel: xlabel,
    yLabel: ylabel,
    xStart: rank ? "1" : fmt(xmin),
    xEnd: rank ? String(values.length) : fmt(xmax),
    bars,
    format: fmt,
  });
}
function showComparison(comparison) {
  state.comparison = comparison;
  if (state.view === "weights") renderWeightMap();
  $("comparison").hidden = false;
  const gate = comparison.integrity_passed ? "passed" : "not passed";
  const codec = comparison.codec_checked ? (comparison.codec_identical ? "byte-identical" : "changed") : "not checked";
  $("integrity").textContent = `${comparison.changed_count} changed tensors / ${comparison.compared_tensors} compared. Backbone-only + codec gate: ${gate}. Codec: ${codec}. This is not a quality score.`;
  const rows = comparison.changes.map(change => {
    const row = document.createElement("tr");
    const name = document.createElement("td");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = shortName(change.name);
    button.addEventListener("click", () => {
      const tensor = state.inventory.find(tensor => tensor.name === change.name);
      if (tensor) selectTensor(tensor);
    });
    name.append(button);
    row.append(name);
    for (const value of [percent(change.relative_l2), cosine(change.cosine)]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  });
  if (!rows.length) {
    const row = document.createElement("tr");
    const message = document.createElement("td");
    message.colSpan = 3;
    message.textContent = "No changed tensor payloads found.";
    row.append(message);
    rows.push(row);
  }
  $("changes").replaceChildren(...rows);
}

async function init() {
  try {
    const data = await api("/api/catalog");
    state.token = data.token;
    const models = data.models.filter(model => !model.error);
    const parameters = new URLSearchParams(location.search);
    if (!models.length) {
      throw new Error("No supported checkpoints found under models/*/model.safetensors. GGUF files are not editable here.");
    }
    $("base").replaceChildren(...models.map(model => new Option(model.id, model.id)));
    $("candidate").replaceChildren(
      new Option("Weights only (no delta)", ""),
      ...models.map(model => new Option(model.id, model.id)),
    );
    const base = parameters.get("base") || "LFM3-Omni-2B-HF";
    const candidate = parameters.has("candidate")
      ? parameters.get("candidate")
      : "LFM3-Omni-2B-research-study";
    if (models.some(model => model.id === base)) $("base").value = base;
    if (models.some(model => model.id === candidate)) $("candidate").value = candidate;
    if (candidate === "") $("candidate").value = "";
    $("search").value = parameters.get("search") || "";
    $("component").value = parameters.has("component") ? parameters.get("component") : "backbone";
    await inventory(parameters.get("tensor"));
    const view = parameters.get("view");
    setView(["activations", "studies"].includes(view) ? view : "weights");
    if (parameters.get("study")) {
      await studyView.open(parameters.get("study"), parameters.get("run"));
    }
    if (parameters.get("trace")) {
      try {
        const report = await api("/api/traces/" + parameters.get("trace"));
        activationView.show(report.result, parameters.get("trace"));
      } catch (error) {
        status("Saved trace could not be opened: " + error.message, true);
      }
    }
    const previous = localStorage.getItem("weight-lab-job");
    if (previous) {
      try {
        const job = await api("/api/jobs/" + previous);
        state.runningAction = job.action;
        setBusy(true);
        if (job.action === "study") studyView.started(job.id);
        await watch(previous, job.action);
      } catch {
        localStorage.removeItem("weight-lab-job");
        setBusy(false);
      }
    }
  } catch (error) {
    status(error.message, true);
  }
}
for (const action of ["compare", "audit", "inspect", "preview", "export"]) {
  $(action).addEventListener("click", () => run(action));
}
$("base").addEventListener("change", () => {
  state.comparison = null;
  invalidatePreview();
  activationView.clear();
  $("comparison").hidden = true;
  $("audit-result").hidden = true;
  inventory().then(() => setView(state.view)).catch(error => status(error.message, true));
});
$("candidate").addEventListener("change", () => {
  state.comparison = null;
  invalidatePreview();
  activationView.clear();
  $("probe").hidden = true;
  $("probe-empty").hidden = false;
  $("comparison").hidden = true;
  setView(state.view);
  saveURL();
});
for (const id of ["search", "component"]) {
  $(id).addEventListener("input", () => {
    state.indexLimit = 30;
    renderIndex();
    saveURL();
  });
}
for (const id of ["method", "alpha", "rank", "seed"]) {
  $(id).addEventListener("input", () => {
    $("alpha-value").textContent = Number($("alpha").value).toFixed(2);
    const notes = {
      scale: "W′ = Wbase + α (Wcandidate − Wbase)",
      lowrank: "Keep the leading rank-r directions of ΔW, then scale by α.",
      random: "Seeded Gaussian direction, matched to the source delta norm before storage rounding.",
    };
    $("method-note").textContent = notes[$("method").value];
    invalidatePreview();
  });
}
$("confirm").addEventListener("change", eligibility);

function drawLayerMap({layerTypes, values, scale, label, selectedLayer}) {
  const maximum = scale || (values ? Math.max(...values, 1e-30) : 1);
  const buttons = layerTypes.map((kind, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "layer-cell";
    button.dataset.kind = kind;
    button.setAttribute("aria-pressed", String(index === selectedLayer));
    button.setAttribute("aria-label", `Layer ${index}, ${kind.replaceAll("_", " ")}${values ? ", measured " + fmt(values[index]) : ", not measured"}`);
    const number = document.createElement("strong");
    number.textContent = String(index);
    const type = document.createElement("span");
    type.textContent = {conv: "Conv", full_attention: "Full", sliding_attention: "Sliding"}[kind] || "Unknown";
    const value = document.createElement("small");
    value.textContent = values ? fmt(values[index]) : "not measured";
    if (values) {
      const strength = Math.min(70, values[index] / maximum * 70);
      button.style.backgroundColor = `color-mix(in oklab, var(--color-map-signal) ${strength}%, var(--color-paper))`;
    }
    button.append(number, type, value);
    button.addEventListener("click", () => selectLayer(index));
    return button;
  });
  $("layer-map").replaceChildren(...buttons);
  $("map-note").textContent = label;
  $("map-evidence").textContent = values ? (state.view === "activations" ? "Measured activations" : "Measured weight deltas") : "Structure only";
}

function renderWeightMap() {
  if (!state.architecture) return;
  let values = null;
  if (state.comparison) {
    values = state.architecture.layers.map(layer => {
      const prefix = `model.language_model.layers.${layer.index}.`;
      const changes = state.comparison.changes.filter(row => row.name.startsWith(prefix));
      return Math.sqrt(changes.reduce((sum, row) => sum + row.delta_l2 ** 2, 0));
    });
  }
  drawLayerMap({
    layerTypes: state.architecture.layers.map(layer => layer.kind),
    values,
    selectedLayer: state.selected?.layer,
    label: values
      ? "Layer delta L2 across compared tensors. Shared scale across layers; this is weight change, not activation or importance."
      : "Layer types come from the checkpoint configuration. Compare checkpoints to measure weight drift; nothing is animated as activity.",
  });
}

function selectLayer(index) {
  if (state.view === "studies") {
    if (!studyView.study && !state.busy) {
      const matrix = studyView.matrices.find(row => row.layer === index);
      if (matrix) $("study-matrix").value = matrix.name;
    }
    return;
  }
  if (state.view === "activations") {
    activationView.selectLayer(index);
    return;
  }
  if (state.busy) return;
  $("component").value = "backbone";
  $("search").value = `layers.${index}.`;
  const changedName = state.comparison?.changes.find(row => row.name.includes(`layers.${index}.`))?.name;
  const tensor = state.inventory.find(row => row.name === changedName)
    || state.inventory.find(row => row.layer === index && row.shape.length === 2 && row.parameters <= 16777216);
  if (tensor) selectTensor(tensor);
}

function setView(view) {
  state.view = view;
  for (const name of ["weights", "activations", "studies"]) {
    const selected = name === view;
    $(name + "-tab").setAttribute("aria-selected", String(selected));
    $(name + "-tab").tabIndex = selected ? 0 : -1;
    $(name + "-view").hidden = !selected;
  }
  if (view === "activations" && activationView.trace) {
    activationView.render();
  } else if (view === "activations") {
    drawLayerMap({
      layerTypes: state.architecture?.layers.map(layer => layer.kind) || [],
      selectedLayer: -1,
      label: "No trace yet. Activations depend on an input; architecture alone is not activity.",
    });
  } else if (view === "studies") {
    renderStudyMap();
    studyView.renderResult();
  } else {
    renderWeightMap();
    if (state.probe && !$("probe").hidden) showProbe(state.probe);
  }
  saveURL();
}

const activationView = new ActivationView(api, run, data => {
  if (state.view === "activations") {
    drawLayerMap(data);
    saveURL();
  }
}, fmt);

function renderStudyMap() {
  const protocol = studyView.study?.protocol;
  const match = protocol?.tensor.match(/layers\.(\d+)\./);
  drawLayerMap({
    layerTypes: state.architecture?.layers.map(layer => layer.kind) || [],
    selectedLayer: match ? Number(match[1]) : -1,
    label: protocol
      ? `Locked study targets ${protocol.tensor}. This map shows structure, not behavioral importance.`
      : "Choose an output matrix for the study. No direction has a semantic label before testing.",
  });
}

const studyView = new StudyView(api, run, () => ({
  base: $("base").value, candidate: $("candidate").value || null,
}), () => {
  if (state.view === "studies") {
    renderStudyMap();
    saveURL();
  }
}, fmt);

const views = ["weights", "activations", "studies"];
for (const view of views) {
  $(view + "-tab").addEventListener("click", () => setView(view));
  $(view + "-tab").addEventListener("keydown", event => {
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const step = event.key === "ArrowRight" ? 1 : -1;
    const next = views[(views.indexOf(view) + step + views.length) % views.length];
    setView(next);
    $(next + "-tab").focus();
  });
}

let resizePending = false;
window.addEventListener("resize", () => {
  if (resizePending) return;
  resizePending = true;
  requestAnimationFrame(() => {
    resizePending = false;
    if (state.view === "activations") {
      activationView.render();
    } else if (state.view === "studies") {
      studyView.renderResult();
    } else if (state.probe && !$("probe").hidden) {
      showProbe(state.probe);
    }
  });
});
init();
