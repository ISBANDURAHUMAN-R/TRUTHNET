function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function statePill(state) {
  if (state === "available") return `<span class="pill pill-ok">${escapeHtml(state)}</span>`;
  if (state === "untrained" || state === "unavailable") return `<span class="pill pill-warn">${escapeHtml(state)}</span>`;
  if (state === "failed") return `<span class="pill pill-red">${escapeHtml(state)}</span>`;
  return `<span class="pill pill-muted">${escapeHtml(state)}</span>`;
}

function kvRows(obj) {
  const entries = Object.entries(obj || {});
  if (!entries.length) return `<p class="muted">None recorded.</p>`;
  return `<div class="kv-list">${entries
    .map(([k, v]) => `<div class="kv-row"><span class="kv-key">${escapeHtml(k)}</span><span class="kv-val">${escapeHtml(v === null || v === undefined ? "null" : typeof v === "object" ? JSON.stringify(v) : v)}</span></div>`)
    .join("")}</div>`;
}

export function renderCapabilities(el, caps) {
  const deviceLabel = caps.cuda_available ? "CUDA" : "CPU";
  el.innerHTML = `
    <span class="pill pill-red">Python ${escapeHtml(caps.python_version)}</span>
    <span class="pill pill-red">PyTorch ${escapeHtml(caps.torch_version)} (${deviceLabel})</span>
    <span class="pill pill-ok">Phases 1–7 Active</span>
    <span class="pill pill-muted">Checkpoints: ${caps.discovered_checkpoints.length}</span>
  `;
}

export function renderHistory(el, reports, onSelect) {
  if (!reports || !reports.length) {
    el.innerHTML = `<p class="muted">No runs recorded yet.</p>`;
    return;
  }
  el.innerHTML = reports
    .map(
      (r) => `
      <div class="history-item" data-run-id="${escapeHtml(r.run_id)}">
        <div class="hi-top">
          <span>${escapeHtml(r.run_id)}</span>
          <span class="pill pill-red">${escapeHtml(r.decision || "unknown")}</span>
        </div>
        <div class="hi-sub">${escapeHtml(r.input_mode || "")} · ${escapeHtml((r.timestamp_utc || "").slice(0, 19))}</div>
      </div>`
    )
    .join("");
  el.querySelectorAll(".history-item").forEach((node) => {
    node.addEventListener("click", () => onSelect(node.dataset.runId));
  });
}

export function renderReport(report) {
  const dec = report.decision || {};
  const fusion = report.learned_fusion_result || {};
  const unc = report.uncertainty || {};
  const rel = report.reliability_assessment || {};
  const cal = report.calibration_status || {};
  const avail = report.modality_availability || {};
  const attr = report.attribution || {};
  const integrity = report.integrity || {};
  const webRun = report.web_run || {};

  document.getElementById("decision-card").innerHTML = `
    <div class="card-header"><h2>Decision Category</h2><span class="tag">Non-Legal Assessment</span></div>
    <div class="decision-badge">${escapeHtml(dec.decision || "unknown")}</div>
    <p class="muted">${escapeHtml(dec.reason || "")}</p>
    ${kvRows({
      input_mode: (report.input_metadata || {}).input_mode,
      inference_status: fusion.inference_status,
      is_legal_conclusion: dec.is_legal_conclusion,
    })}
  `;

  document.getElementById("availability-card").innerHTML = `
    <div class="card-header"><h2>Modality Availability</h2><span class="tag">Explicit State</span></div>
    <div class="kv-list">
      ${Object.entries(avail)
        .map(([m, st]) => `<div class="kv-row"><span class="kv-key">${escapeHtml(m)}</span><span>${statePill(st)}</span></div>`)
        .join("")}
    </div>
  `;

  const probs = fusion.probabilities;
  document.getElementById("fusion-card").innerHTML = `
    <div class="card-header"><h2>Learned Fusion</h2><span class="tag">${escapeHtml(fusion.model_architecture || "untrained")}</span></div>
    ${
      probs
        ? `
        <div class="kv-list">
          <div class="kv-row"><span class="kv-key">Authentic</span><span class="kv-val">${(probs.authentic * 100).toFixed(2)}%</span></div>
          <div class="kv-row"><span class="kv-key">Manipulated</span><span class="kv-val">${(probs.manipulated * 100).toFixed(2)}%</span></div>
        </div>
        <div class="bar-wrap"><div class="bar-track"><div class="bar-fill" style="width:${Math.round(probs.manipulated * 100)}%"></div></div></div>
      `
        : `<p class="muted">${escapeHtml(fusion.reason || "No trained multimodal checkpoint provided.")}</p>`
    }
  `;

  document.getElementById("uncertainty-card").innerHTML = `
    <div class="card-header"><h2>Uncertainty &amp; Calibration</h2><span class="tag">${cal.calibrated ? "Calibrated" : "Uncalibrated"}</span></div>
    ${kvRows({
      entropy: unc.entropy ?? "N/A",
      normalized_entropy: unc.normalized_entropy ?? "N/A",
      confidence_margin: unc.confidence_margin ?? "N/A",
      temperature: cal.temperature ?? 1.0,
    })}
  `;

  const perRel = {};
  for (const [m, info] of Object.entries(rel.per_modality || {})) {
    perRel[m] = `${info.reliability_score} (${info.availability_state})`;
  }
  document.getElementById("reliability-card").innerHTML = `
    <div class="card-header"><h2>Reliability (${escapeHtml(rel.estimator_type || "heuristic")})</h2></div>
    ${kvRows({ overall: rel.overall_reliability, ...perRel })}
  `;

  document.getElementById("forensic-card").innerHTML = `
    <div class="card-header"><h2>Signal-Processing Measurements</h2><span class="tag">Non-Neural</span></div>
    ${kvRows({
      image: (report.forensic_measurements || {}).image,
      video: (report.forensic_measurements || {}).video,
      audio: (report.forensic_measurements || {}).audio,
      cross_modal: report.cross_modal_evidence,
    })}
  `;

  const imp = ((attr.gradient_attribution || {}).per_modality_importance) || {};
  document.getElementById("attribution-card").innerHTML = `
    <div class="card-header"><h2>Explainability &amp; Ablation</h2><span class="tag">Non-Causal</span></div>
    ${
      attr.status === "unavailable"
        ? `<p class="muted">${escapeHtml(attr.reason)}</p>`
        : kvRows(imp)
    }
  `;

  const imgs = (webRun.artifacts || []).filter((a) => a.kind === "image");
  document.getElementById("visuals-card").innerHTML = `
    <div class="card-header"><h2>Generated Forensic Visualizations</h2><span class="tag">${imgs.length} Artifacts</span></div>
    ${
      imgs.length
        ? `<div class="visuals-grid">${imgs
            .map(
              (img) => `
              <div class="visual-item">
                <div class="kv-val">${escapeHtml(img.relative_path)}</div>
                <img src="${escapeHtml(img.url)}" alt="${escapeHtml(img.name)}" />
              </div>`
            )
            .join("")}</div>`
        : `<p class="muted">No image charts generated for this run.</p>`
    }
  `;

  document.getElementById("integrity-card").innerHTML = `
    <div class="card-header">
      <h2>Integrity, Provenance &amp; Raw Report</h2>
      <button type="button" class="btn-mini" id="btn-toggle-json">Toggle Raw JSON</button>
    </div>
    ${kvRows({
      report_id: report.report_id,
      report_sha256: integrity.report_sha256,
      warnings_count: (report.warnings || []).length,
      errors_count: (report.processing_errors || []).length,
    })}
    <pre class="json-box hidden" id="raw-json-box">${escapeHtml(JSON.stringify(report, null, 2))}</pre>
  `;

  document.getElementById("btn-toggle-json").addEventListener("click", () => {
    document.getElementById("raw-json-box").classList.toggle("hidden");
  });
}
