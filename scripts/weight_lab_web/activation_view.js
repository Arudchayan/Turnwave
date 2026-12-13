import {drawHeatmap} from "./charts.js";

const element = id => document.getElementById(id);
const rms = values => Math.sqrt(values.reduce((sum, value) => sum + value * value, 0) / values.length);

export class ActivationView {
  constructor(api, startJob, updateLayerMap, format) {
    this.api = api;
    this.startJob = startJob;
    this.updateLayerMap = updateLayerMap;
    this.format = format;
    this.trace = null;
    this.traceId = null;
    this.selectedLayer = 0;
    this.grid = null;
    this.busy = false;

    element("trace-run").addEventListener("click", () => this.startJob("trace"));
    for (const id of ["trace-prompt", "trace-consent", "trace-paired"]) {
      element(id).addEventListener("input", () => this.updateControls());
    }
    for (const id of ["trace-metric", "trace-token", "trace-layer"]) {
      element(id).addEventListener("change", () => {
        this.selectedLayer = Number(element("trace-layer").value);
        this.render();
      });
    }
    element("trace-history").addEventListener("change", async () => {
      const identifier = element("trace-history").value;
      if (!identifier) return;
      try {
        const record = await this.api("/api/traces/" + identifier);
        this.show(record.result, identifier);
      } catch (error) {
        element("trace-provenance").textContent = error.message;
      }
    });
    element("activity-map").addEventListener("click", event => this.pickCell(event));
    element("activity-map").addEventListener("mousemove", event => this.describeCell(event));
    element("activity-map").addEventListener("keydown", event => this.moveFocus(event));
    element("activity-map").tabIndex = 0;
    this.refreshHistory();
  }

  request() {
    return {
      prompt: element("trace-prompt").value,
      max_tokens: Number(element("trace-limit").value),
      trace_candidate: element("trace-paired").checked,
      confirm_trace: element("trace-consent").checked,
    };
  }

  setBusy(busy) {
    this.busy = busy;
    for (const id of ["trace-prompt", "trace-limit", "trace-paired", "trace-consent", "trace-history"]) {
      element(id).disabled = busy;
    }
    this.updateControls();
  }

  updateControls() {
    const hasPrompt = element("trace-prompt").value.trim().length > 0;
    element("trace-run").disabled = this.busy || !hasPrompt || !element("trace-consent").checked;
  }

  clear() {
    this.trace = null;
    this.traceId = null;
    element("trace-results").hidden = true;
    element("trace-empty").hidden = false;
    element("trace-consent").checked = false;
    this.updateControls();
  }

  async refreshHistory() {
    try {
      const reports = await this.api("/api/traces");
      const options = [new Option("Select a saved trace", "")];
      for (const report of reports) {
        const date = report.created_at ? new Date(report.created_at).toLocaleString() : "Saved";
        const label = `${report.model} / ${report.tokens} tokens / ${report.paired ? "paired" : "reference"} / ${date}`;
        options.push(new Option(label, report.id));
      }
      element("trace-history").replaceChildren(...options);
      if (this.traceId && reports.some(report => report.id === this.traceId)) {
        element("trace-history").value = this.traceId;
      }
    } catch {
      element("trace-history").replaceChildren(new Option("Saved traces unavailable; retry after a server restart", ""));
    }
  }

  show(trace, identifier = null) {
    if (trace.evidence_class !== "measured_activations" || trace.scope !== "text_prefill") {
      throw new Error("This view requires a measured text-prefill trace");
    }
    this.trace = trace;
    this.traceId = identifier;
    this.selectedLayer = 0;
    element("trace-empty").hidden = true;
    element("trace-results").hidden = false;
    const names = trace.runs.map(run => run.model).join(" versus ");
    const tokenDescription = trace.runs.length === 2 ? "identical prompt tokens in both runs" : "prompt tokens";
    element("trace-provenance").textContent = `${names}. ${trace.tokens.length} ${tokenDescription}. CPU text prefill, not generated output.`;
    element("trace-input-text").textContent = trace.prompt;
    element("trace-token").replaceChildren(
      new Option("All prompt tokens", "-1"),
      ...trace.tokens.map(token => new Option(`${token.index}: ${token.text}`, String(token.index))),
    );
    element("trace-layer").replaceChildren(
      ...trace.layer_types.map((kind, index) => new Option(`${index}: ${kind.replaceAll("_", " ")}`, String(index))),
    );
    element("trace-metric").value = "reference";
    for (const option of element("trace-metric").options) {
      option.disabled = option.value !== "reference" && trace.runs.length < 2;
    }
    element("trace-details").textContent = JSON.stringify({
      scope: trace.scope,
      device: trace.device,
      checkpoints: trace.runs.map(run => ({model: run.model, sha256: run.model_sha256})),
      input_ids_sha256: trace.input_ids_sha256,
      tokenizer_sha256: trace.tokenizer_sha256,
      implementation_sha256: trace.implementation_sha256,
      torch: trace.torch_version,
      transformers: trace.transformers_version,
      limitation: trace.limitation,
    }, null, 2);
    this.render();
    this.refreshHistory();
  }

  selectLayer(index) {
    if (!this.trace || index >= this.trace.layer_types.length) return;
    this.selectedLayer = index;
    element("trace-layer").value = String(index);
    this.render();
  }

  measurements() {
    const metric = element("trace-metric").value;
    const reference = this.trace.runs[0];
    const candidate = this.trace.runs[1];
    if (metric === "difference") return candidate.layers.map(layer => layer.token_delta_rms);
    const run = metric === "candidate" ? candidate : reference;
    return run.layers.map(layer => layer.token_rms);
  }

  render() {
    if (!this.trace) return;
    const metric = element("trace-metric").value;
    const tokenIndex = Number(element("trace-token").value);
    const values = this.measurements();
    // Reference and candidate RMS always share the same scale.
    const scaleRows = metric === "difference"
      ? values
      : this.trace.runs.flatMap(run => run.layers.map(layer => layer.token_rms));
    const scale = Math.max(...scaleRows.flat(), 1e-30);
    const title = metric === "difference" ? "Paired activation-difference RMS" : "Residual-stream RMS";
    element("activity-title").textContent = title + " by layer and token";
    element("activity-scale").textContent = "0 to " + this.format(scale) + " / activation units";
    this.grid = drawHeatmap(element("activity-map"), values, {
      height: 340,
      scale,
      xLabel: "Prompt token index",
      yLabel: "Language layer index",
      highlightRow: this.selectedLayer,
      highlightColumn: tokenIndex,
    });
    element("activity-caption").textContent = "Exact RMS across all hidden channels per cell. Shared absolute scale, not per-layer normalization. Outline marks selection, not activity. Click or use arrow keys; selectors provide the same controls.";
    const selectedValues = values.map(row => tokenIndex >= 0 ? row[tokenIndex] : rms(row));
    this.updateLayerMap({
      layerTypes: this.trace.layer_types,
      values: selectedValues,
      scale,
      label: title + (tokenIndex >= 0 ? ` at token ${tokenIndex}` : " across prompt tokens")
        + `. Shared scale: 0 to ${this.format(scale)} activation units.`,
      selectedLayer: this.selectedLayer,
    });
    this.renderChannels();
    this.renderDetail(values, tokenIndex);
    this.renderProjections(tokenIndex);
  }

  renderChannels() {
    const metric = element("trace-metric").value;
    const reference = this.trace.runs[0].layers[this.selectedLayer];
    const candidate = this.trace.runs[1]?.layers[this.selectedLayer];
    const layer = metric === "candidate" ? candidate : reference;
    let values = layer.channel_values;
    if (metric === "difference") {
      values = candidate.channel_values.map((row, token) =>
        row.map((value, channel) => value - reference.channel_values[token][channel]));
    }
    const scaleRows = metric === "difference"
      ? values
      : [reference, candidate].filter(Boolean).flatMap(item => item.channel_values);
    const scale = Math.max(...scaleRows.flat().map(Math.abs), 1e-30);
    element("channel-title").textContent = `Layer ${this.selectedLayer}: signed ${metric === "difference" ? "activation difference" : "activations"}`;
    drawHeatmap(element("channel-map"), values, {
      height: 280,
      scale,
      xLabel: "Evenly sampled hidden-channel index",
      yLabel: "Prompt token index",
      xStart: String(layer.channel_ids[0]),
      xEnd: String(layer.channel_ids.at(-1)),
      highlightRow: Number(element("trace-token").value),
    });
    element("channel-caption").textContent = `${layer.channel_ids.length} sampled channels out of ${layer.hidden_size}. Signed values, scale ±${this.format(scale)}. Negative is dark, positive is coral. The sample is not a neuron-importance ranking.`;
  }

  renderDetail(values, tokenIndex) {
    const index = this.selectedLayer;
    const value = tokenIndex >= 0 ? values[index][tokenIndex] : rms(values[index]);
    const layer = this.trace.runs[0].layers[index];
    const tokenText = tokenIndex >= 0
      ? `Token ${tokenIndex}: ${this.trace.tokens[tokenIndex].text}`
      : "All prompt tokens";
    const top = layer.top_channels.slice(0, 4).map(item =>
      `${item.channel} (${this.format(item.mean_abs)})`).join(", ");
    element("trace-cell-detail").textContent = `Layer ${index} / ${tokenText} / RMS ${this.format(value)}. Reference channels with highest prompt-mean absolute activation: ${top}. Not causal importance.`;
  }

  renderProjections(tokenIndex) {
    const index = this.selectedLayer;
    const operator = this.trace.layer_types[index] === "conv" ? "conv.out_proj" : "self_attn.o_proj";
    const projections = [
      {key: "operator_output", label: operator},
      {key: "ffn_output", label: "feed_forward.w2"},
    ];
    const rows = projections.map(projection => {
      const row = document.createElement("tr");
      const name = document.createElement("td");
      name.textContent = projection.label;
      row.append(name);
      for (let run = 0; run < 2; run++) {
        const cell = document.createElement("td");
        const values = this.trace.runs[run]?.layers[index].projections[projection.key];
        cell.textContent = values
          ? this.format(tokenIndex >= 0 ? values[tokenIndex] : rms(values))
          : "Not traced";
        row.append(cell);
      }
      return row;
    });
    element("projection-values").replaceChildren(...rows);
  }

  cellAt(event) {
    if (!this.grid) return null;
    const canvas = element("activity-map");
    const bounds = canvas.getBoundingClientRect();
    const x = (event.clientX - bounds.left) * this.grid.width / bounds.width;
    const y = (event.clientY - bounds.top) * this.grid.height / bounds.height;
    const column = Math.floor((x - this.grid.left) / this.grid.cellWidth);
    const row = Math.floor((y - this.grid.top) / this.grid.cellHeight);
    if (column < 0 || column >= this.grid.columns || row < 0 || row >= this.grid.rows) return null;
    return {row, column};
  }

  pickCell(event) {
    const cell = this.cellAt(event);
    if (!cell) return;
    this.selectedLayer = cell.row;
    element("trace-layer").value = String(cell.row);
    element("trace-token").value = String(cell.column);
    this.render();
  }

  describeCell(event) {
    const cell = this.cellAt(event);
    if (!cell) return;
    const value = this.measurements()[cell.row][cell.column];
    element("activity-map").title = `Layer ${cell.row}, token ${cell.column}: ${this.trace.tokens[cell.column].text}. RMS ${this.format(value)}.`;
  }

  moveFocus(event) {
    if (!this.trace || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
    event.preventDefault();
    let token = Math.max(0, Number(element("trace-token").value));
    if (event.key === "ArrowLeft") token = Math.max(0, token - 1);
    if (event.key === "ArrowRight") token = Math.min(this.trace.tokens.length - 1, token + 1);
    if (event.key === "ArrowUp") this.selectedLayer = Math.max(0, this.selectedLayer - 1);
    if (event.key === "ArrowDown") this.selectedLayer = Math.min(this.trace.layer_types.length - 1, this.selectedLayer + 1);
    element("trace-token").value = String(token);
    element("trace-layer").value = String(this.selectedLayer);
    this.render();
  }
}
