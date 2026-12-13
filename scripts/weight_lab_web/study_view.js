import {drawHeatmap, drawPlot, drawSeries} from "./charts.js";

const element = id => document.getElementById(id);
const matrixPattern = /^model\.language_model\.layers\.\d+\.(feed_forward\.w2|self_attn\.o_proj|conv\.out_proj)\.weight$/;
const planControls = [
  "study-title", "study-hypothesis", "study-matrix", "study-rank", "study-direction",
  "study-seed", "study-epsilon", "study-dose", "study-register-consent",
  "study-register", "study-add", "study-example",
];
const effectLabels = {
  observed_dose_effect: "Direction addition in base",
  predicted_dose_effect: "Local linear prediction",
  random_effect: "Matched rank/norm random addition",
  transplant_effect: "Whole-matrix transplant into base",
  rollback_effect: "Whole-matrix rollback in candidate",
  candidate_direction_removal: "Direction removal in candidate",
  noop_error: "No-op reload difference",
};

function cell(value, tag = "td") {
  const item = document.createElement(tag);
  item.textContent = value;
  return item;
}

export class StudyView {
  constructor(api, startJob, models, changed, format) {
    this.api = api;
    this.startJob = startJob;
    this.models = models;
    this.changed = changed;
    this.format = format;
    this.study = null;
    this.result = null;
    this.runId = null;
    this.activeJob = null;
    this.busy = false;
    this.matrices = [];
    this.requestedPhase = "discovery";
    this.initializing = true;
    element("study-new").addEventListener("click", () => this.newDraft());
    element("study-add").addEventListener("click", () => this.addCase());
    element("study-example").addEventListener("click", () => this.loadExample());
    element("study-register").addEventListener("click", () => this.register());
    element("study-history").addEventListener("change", () => this.open(element("study-history").value));
    element("study-runs").addEventListener("change", () => this.openRun(element("study-runs").value));
    element("study-discovery").addEventListener("click", () => this.run("discovery"));
    element("study-confirmation").addEventListener("click", () => this.run("confirmation"));
    element("study-cancel").addEventListener("click", () => this.cancel());
    element("study-save-note").addEventListener("click", () => this.saveNote());
    element("study-case-focus").addEventListener("change", () => this.renderResult());
    element("study-run-consent").addEventListener("change", () => this.updateControls());
    this.newDraft();
    this.initializing = false;
    this.refreshHistory();
  }

  message(text, error = false) {
    element("study-message").textContent = text;
    element("study-message").classList.toggle("error", error);
  }

  setBusy(busy) {
    this.busy = busy;
    this.updateControls();
  }

  updateControls() {
    for (const id of planControls) element(id).disabled = this.busy || Boolean(this.study);
    for (const input of element("study-cases").querySelectorAll("input, textarea, select, button")) {
      input.disabled = this.busy || Boolean(this.study);
    }
    const allowed = Boolean(this.study) && !this.busy && element("study-run-consent").checked;
    const discovered = this.study?.runs.some(run => run.phase === "discovery" && run.status === "done");
    element("study-discovery").disabled = !allowed;
    element("study-confirmation").disabled = !allowed || !discovered;
    element("study-cancel").disabled = !this.activeJob || !this.busy;
    element("study-run-consent").disabled = this.busy;
    element("study-history").disabled = this.busy;
    element("study-new").disabled = this.busy;
    element("study-save-note").disabled = this.busy || !this.runId;
    element("study-runs").disabled = this.busy;
  }

  setMatrices(inventory) {
    this.matrices = inventory.filter(row => matrixPattern.test(row.name) && row.parameters <= 16777216);
    if (!this.study) this.populateMatrices();
  }

  populateMatrices(preferred) {
    element("study-matrix").replaceChildren(...this.matrices.map(row =>
      new Option(row.name.replace("model.language_model.layers.", "layer "), row.name)));
    if (preferred && this.matrices.some(row => row.name === preferred)) element("study-matrix").value = preferred;
    const models = this.models();
    element("study-models").textContent = `Draft source: ${models.base} versus ${models.candidate || "no comparison selected"}.`;
  }

  newDraft() {
    if (this.busy) return;
    this.study = null;
    this.result = null;
    this.runId = null;
    element("study-history").value = "";
    element("study-title").value = "";
    element("study-hypothesis").value = "";
    element("study-cases").replaceChildren();
    for (const split of ["discovery", "confirmation", "confirmation", "control"]) this.addCase({split});
    element("study-register-consent").checked = false;
    element("study-run-consent").checked = false;
    element("study-results").hidden = true;
    element("study-empty").hidden = false;
    element("study-notes-section").hidden = true;
    element("study-state").textContent = "Unregistered draft";
    element("study-lock-label").textContent = "Editable until registration";
    element("study-protocol").textContent = "No protocol has been registered.";
    element("study-stages").replaceChildren(...["Register protocol", "Discovery inputs", "Reserved confirmation + control"].map(text => {
      const item = document.createElement("li");
      item.textContent = text;
      return item;
    }));
    this.populateMatrices();
    this.message("Create a plan. Registration writes a local record; it does not run inference.");
    this.updateControls();
    if (!this.initializing) this.changed();
  }

  addCase(values = {}) {
    if (this.study || this.busy) return;
    if (element("study-cases").children.length >= 8) {
      this.message("Eight cases is the current CPU study limit.", true);
      return;
    }
    const number = element("study-cases").children.length + 1;
    const row = document.createElement("fieldset");
    row.className = "study-case";
    const legend = document.createElement("legend");
    legend.textContent = "Case " + number;
    row.append(legend);
    const fields = [
      ["split", "Split", "select"],
      ["prompt", "Raw prompt", "textarea"],
      ["target", "Target token text", "input"],
      ["foil", "Alternative token text", "input"],
    ];
    for (const [name, labelText, tag] of fields) {
      const label = document.createElement("label");
      label.textContent = labelText;
      const input = document.createElement(tag);
      input.dataset.field = name;
      input.name = `study-case-${number}-${name}`;
      if (tag === "select") {
        for (const split of ["discovery", "confirmation", "control"]) input.add(new Option(split, split));
      } else {
        input.maxLength = name === "prompt" ? 800 : 80;
        if (tag === "input") input.type = "text";
        if (tag === "textarea") input.rows = 2;
      }
      input.value = values[name] || (name === "split" ? "confirmation" : "");
      label.append(input);
      row.append(label);
    }
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "quiet";
    remove.textContent = "Remove case";
    remove.addEventListener("click", () => row.remove());
    row.append(remove);
    element("study-cases").append(row);
  }

  loadExample() {
    element("study-title").value = "Arithmetic pipeline smoke check";
    element("study-hypothesis").value = "Diagnostic only: measure whether a selected edit changes these next-token margins. Four cases cannot establish a general arithmetic improvement.";
    element("study-cases").replaceChildren();
    const examples = [
      {split: "discovery", prompt: "2+2=", target: "4", foil: "5"},
      {split: "confirmation", prompt: "3+3=", target: "6", foil: "7"},
      {split: "confirmation", prompt: "4+4=", target: "8", foil: "9"},
      {split: "control", prompt: "1+1=", target: "2", foil: "3"},
    ];
    examples.forEach(example => this.addCase(example));
    this.message("Loaded illustrative smoke-test inputs, not a validated behavior benchmark. Choose the matrix and protocol settings explicitly.");
  }

  draft() {
    const cases = [...element("study-cases").children].map(row => {
      const result = {};
      for (const input of row.querySelectorAll("[data-field]")) result[input.dataset.field] = input.value;
      return result;
    });
    const models = this.models();
    return {
      ...models,
      title: element("study-title").value,
      hypothesis: element("study-hypothesis").value,
      tensor: element("study-matrix").value,
      rank: Number(element("study-rank").value),
      direction: Number(element("study-direction").value),
      seed: Number(element("study-seed").value),
      epsilon: Number(element("study-epsilon").value),
      dose: Number(element("study-dose").value),
      cases,
    };
  }

  async register() {
    if (!element("study-register-consent").checked) {
      this.message("Confirm local prompt storage and protocol locking first.", true);
      return;
    }
    try {
      const study = await this.api("/api/studies", this.draft());
      await this.refreshHistory();
      await this.open(study.id);
      this.message("Protocol locked. Direction, prompts, and splits cannot change in this study. No inference has run.");
    } catch (error) {
      this.message(error.message, true);
    }
  }

  async refreshHistory() {
    try {
      const records = await this.api("/api/studies");
      element("study-history").replaceChildren(
        new Option("Choose a saved study", ""),
        ...records.map(record => new Option(`${record.title} / ${record.status} / ${record.runs} runs`, record.id)),
      );
      if (this.study) element("study-history").value = this.study.id;
    } catch (error) {
      this.message("Study history is unavailable: " + error.message, true);
    }
  }

  async open(identifier, runId = null) {
    if (!identifier) return;
    try {
      this.study = await this.api("/api/studies/" + identifier);
      this.runId = null;
      this.result = null;
      const protocol = this.study.protocol;
      element("study-title").value = protocol.title;
      element("study-hypothesis").value = protocol.hypothesis;
      this.populateMatrices(protocol.tensor);
      // A saved study can belong to a different checkpoint than the global selector.
      if (element("study-matrix").value !== protocol.tensor) {
        element("study-matrix").add(new Option(protocol.tensor, protocol.tensor));
        element("study-matrix").value = protocol.tensor;
      }
      element("study-models").textContent = `Locked source: ${protocol.base} versus ${protocol.candidate}. Global selectors do not modify this protocol.`;
      for (const name of ["rank", "direction", "seed", "epsilon", "dose"]) {
        element("study-" + name).value = protocol[name];
      }
      element("study-cases").replaceChildren();
      const locked = this.study;
      this.study = null;
      protocol.cases.forEach(caseData => this.addCase(caseData));
      this.study = locked;
      element("study-history").value = identifier;
      element("study-state").textContent = this.study.status;
      element("study-lock-label").textContent = "Immutable local protocol";
      element("study-protocol").textContent = JSON.stringify({
        id: this.study.id, created_at: this.study.created_at,
        protocol_sha256: this.study.protocol_sha256, protocol,
      }, null, 2);
      const discoveryCases = protocol.cases.filter(item => item.split === "discovery").length;
      const confirmationCases = protocol.cases.length - discoveryCases;
      element("study-budget").textContent = `Discovery: ${2 * discoveryCases} forwards. Confirmation + control: ${12 * confirmationCases} forwards across 12 arms. CPU only, 15-minute limit; stop is available. All prompts are stored locally.`;
      element("study-stages").replaceChildren(...[
        ["Protocol locked", true],
        ["Discovery completed", this.study.runs.some(run => run.phase === "discovery" && run.status === "done")],
        ["Confirmation measured (not certified)", this.study.runs.some(run => run.phase === "confirmation" && run.status === "done")],
      ].map(([label, done]) => {
        const item = document.createElement("li");
        item.textContent = label + (done ? " / recorded" : " / not yet");
        return item;
      }));
      element("study-runs").replaceChildren(
        new Option("Choose a run", ""),
        ...this.study.runs.map(run => new Option(`${run.phase} / ${run.status} / ${run.created_at}`, run.id)),
      );
      this.renderNotes();
      const selected = runId || [...this.study.runs].reverse().find(run => run.status === "done")?.id;
      if (selected) await this.openRun(selected);
      else {
        element("study-results").hidden = true;
        element("study-empty").hidden = false;
        element("study-notes-section").hidden = true;
      }
      this.updateControls();
      this.changed();
    } catch (error) {
      this.message(error.message, true);
    }
  }

  async openRun(identifier) {
    const run = this.study?.runs.find(run => run.id === identifier);
    if (!run) return;
    element("study-runs").value = identifier;
    if (run.status !== "done") {
      this.result = null;
      this.runId = null;
      element("study-results").hidden = true;
      element("study-empty").hidden = false;
      element("study-notes-section").hidden = true;
      this.updateControls();
      this.message(`${run.phase}: ${run.status}. ${run.message || "This is not a completed measurement."}`);
      return;
    }
    try {
      const record = await this.api(`/api/studies/${this.study.id}/runs/${run.id}`);
      if (!record.result.complete || record.result.protocol_sha256 !== this.study.protocol_sha256) {
        throw new Error("Report is incomplete or belongs to a different protocol");
      }
      this.result = record.result;
      this.executionProvenance = record.execution_provenance || {
        limitation: "This older report predates server-level execution provenance.",
      };
      this.runId = identifier;
      element("study-results").hidden = false;
      element("study-empty").hidden = true;
      element("study-notes-section").hidden = false;
      element("study-case-focus").replaceChildren(...this.result.rows.map((row, index) =>
        new Option(`${row.case.id} / ${row.case.split} / ${row.case.prompt}`, String(index))));
      element("study-download").href = "/api/reports/" + run.report;
      this.renderResult();
      this.updateControls();
      this.changed();
    } catch (error) {
      this.message(error.message, true);
    }
  }

  request() {
    if (!this.study) throw new Error("Register or open a study first");
    return {
      study_id: this.study.id,
      phase: this.requestedPhase,
      confirm_study: element("study-run-consent").checked,
    };
  }

  run(phase) {
    this.requestedPhase = phase;
    this.startJob("study");
  }

  started(identifier) {
    this.activeJob = identifier;
    this.updateControls();
  }

  async finished(job) {
    this.activeJob = null;
    element("study-run-consent").checked = false;
    await this.refreshHistory();
    await this.open(job.request.study_id, job.status === "done" ? job.id : null);
    this.message(job.status === "done"
      ? `${job.request.phase} completed. Measurements are saved; no model quality or semantic classification is certified.`
      : `${job.status}: ${job.message}`, job.status !== "done");
  }

  async cancel() {
    if (!this.activeJob) return;
    try {
      await this.api(`/api/jobs/${this.activeJob}/cancel`, {});
      this.message("Stop requested. Partial results remain local and will not be marked complete.");
    } catch (error) {
      this.message(error.message, true);
    }
  }

  renderResult() {
    if (!this.result || element("studies-view").hidden) return;
    const result = this.result;
    const row = result.rows[Number(element("study-case-focus").value) || 0];
    const format = this.format;
    element("study-result-title").textContent = result.phase === "discovery" ? "Input-conditioned delta directions" : "Held-out and control measurements";
    element("study-evidence").textContent = result.phase === "discovery" ? "Association, not causation" : "Measured intervention / limited scope";
    element("study-result-scope").textContent = `${result.protocol.tensor}. Direction ${result.direction}, seed ${result.protocol.seed}. ${result.score}.`;
    const responses = row.inputs.base.response_rms;
    const transposed = responses[0].map((_, index) => responses.map(token => token[index]));
    const maximum = Math.max(...responses.flat(), 1e-30);
    drawHeatmap(element("study-response-map"), transposed, {
      scale: maximum, height: 250, xLabel: "Prompt token index", yLabel: "Extracted direction (1-based)",
      yStart: "1", yEnd: String(transposed.length),
    });
    element("study-response-caption").textContent = `Fixed reference-module inputs; RMS of σᵢuᵢ(vᵢᵀh), before normalization and storage rounding. Scale 0 to ${format(maximum)} activation units. Input has ${row.inputs.base.input_shape[1]} features. This is not a behavior score.`;
    const tokenRows = [];
    responses.forEach((values, tokenIndex) => values.forEach((value, directionIndex) => {
      const entry = document.createElement("tr");
      entry.append(
        cell(`${tokenIndex}: ${row.case.token_pieces[tokenIndex]}`),
        cell(String(directionIndex + 1)),
        cell(format(row.inputs.base.coefficients[tokenIndex][directionIndex])),
        cell(format(value)),
      );
      tokenRows.push(entry);
    }));
    element("study-token-values").replaceChildren(...tokenRows);
    drawPlot(element("study-spectrum"), result.spectrum.singular_values, {
      xLabel: "Extracted direction (1-based)", yLabel: "Singular value",
      xStart: "1", xEnd: String(result.spectrum.singular_values.length), format,
    });
    element("study-spectrum-caption").textContent = `Approximate top-${result.spectrum.singular_values.length} SVD, seed ${result.protocol.seed}. Captured Frobenius energy: ${(100 * result.spectrum.cumulative_energy.at(-1)).toFixed(2)}%. Matrix energy is not semantic importance.`;
    const pre = row.inputs.base.full_delta_pre_norm_rms;
    const post = row.inputs.base.full_delta_post_norm_rms;
    const rms = values => Math.sqrt(values.reduce((sum, value) => sum + value * value, 0) / values.length);
    element("study-normalization").textContent = `On identical reference inputs, the full matrix edit changes projection RMS by ${format(rms(pre))} before the branch RMSNorm and ${format(rms(post))} after it. These are actual storage-dtype local changes, not the end-to-end behavioral effect.`;
    element("study-confirmation-results").hidden = result.phase !== "confirmation";
    if (result.phase === "confirmation") this.renderConfirmation(row);
    element("study-result-provenance").textContent = JSON.stringify({
      complete: result.complete, protocol_sha256: result.protocol_sha256,
      provenance: result.provenance, execution_provenance: this.executionProvenance,
      precision: result.precision,
      chosen_case: row.case, realized_edits: row.realized_edits,
      limitation: result.limitation,
    }, null, 2);
  }

  renderConfirmation(row) {
    const protocol = this.result.protocol;
    const baseline = row.scores.base.margin;
    const slope = row.sensitivity.slope;
    const points = [
      [-protocol.epsilon, "minus_epsilon"], [-protocol.epsilon / 2, "minus_half"],
      [0, "base"], [protocol.epsilon / 2, "plus_half"], [protocol.epsilon, "plus_epsilon"],
      [protocol.dose, "direction_dose"],
    ].map(([x, name]) => ({x, y: row.scores[name].margin - baseline})).sort((a, b) => a.x - b.x);
    drawSeries(element("study-dose-chart"), [
      {points},
      {points: points.map(point => ({x: point.x, y: slope * point.x})), dashed: true},
    ], {xLabel: "Direction coefficient α", yLabel: "Logit-margin change", format: this.format});
    const readouts = [
      ["Central slope", row.sensitivity.slope],
      ["Half-step slope", row.sensitivity.half_step_slope],
      ["Step disagreement", row.sensitivity.step_disagreement],
      ["Curvature estimate", row.sensitivity.curvature],
      ["Prediction error at dose", row.sensitivity.prediction_error],
      ["No-op reload error", row.sensitivity.noop_error],
    ].map(([label, value]) => {
      const entry = document.createElement("div");
      entry.append(cell(label, "dt"), cell(this.format(value), "dd"));
      return entry;
    });
    element("study-sensitivity").replaceChildren(...readouts);
    const vanished = Object.entries(row.realized_edits)
      .filter(([name, edit]) => name !== "noop" && edit.changed_elements === 0)
      .map(([name]) => name.replaceAll("_", " "));
    element("study-rounding-warning").textContent = vanished.length
      ? `Storage rounding erased these edits: ${vanished.join(", ")}. A zero response here cannot establish insensitivity to the ideal mathematical direction.`
      : "Edits above are rounded to the checkpoint dtype. Inspect realized edit norms in provenance; pre-rounding random norm matching does not ensure post-rounding matching.";
    element("study-arm-scores").replaceChildren(...Object.entries(row.scores).map(([name, score]) => {
      const result = document.createElement("tr");
      result.append(cell(name.replaceAll("_", " ")), cell(this.format(score.target_logit)),
        cell(this.format(score.foil_logit)), cell(this.format(score.margin)));
      return result;
    }));
    const rows = [];
    for (const [split, effects] of Object.entries(this.result.summary)) {
      for (const [name, label] of Object.entries(effectLabels)) {
        const summary = effects[name];
        const interval = summary.bootstrap_95
          ? summary.bootstrap_95.map(this.format).join(" to ") : "Not estimated (one case)";
        const row = document.createElement("tr");
        row.append(cell(split + " / " + label), cell(String(summary.n)), cell(this.format(summary.mean)), cell(interval));
        rows.push(row);
      }
    }
    element("study-summary").replaceChildren(...rows);
  }

  renderNotes() {
    element("study-notes").replaceChildren(...(this.study?.notes || []).map(note => {
      const entry = document.createElement("article");
      const metadata = document.createElement("p");
      metadata.className = "subtle";
      metadata.textContent = `${note.created_at} / run ${note.run_id.slice(0, 8)} / researcher hypothesis`;
      const text = document.createElement("p");
      text.textContent = note.text;
      entry.append(metadata, text);
      return entry;
    }));
  }

  async saveNote() {
    if (!this.study || !this.runId) return;
    try {
      this.study = await this.api(`/api/studies/${this.study.id}/notes`, {
        run_id: this.runId, text: element("study-note").value,
      });
      element("study-note").value = "";
      this.renderNotes();
      this.message("Interpretation note appended, with its run link and timestamp.");
    } catch (error) {
      this.message(error.message, true);
    }
  }
}
