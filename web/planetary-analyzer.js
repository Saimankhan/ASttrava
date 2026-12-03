/* Planetary Image & Environmental Integrated Analyzer */

const $ = (id) => document.getElementById(id);

const state = {
  targets: [],
  operations: [],
  bodyFilter: "all",
  targetId: "lunar_south_pole",
  lat: 34.75,
  lon: 79.75,
  operation: "contrast_stretch",
  params: {},
  scoringMode: "integrated",
  alpha: 0.6,
  imageTier: "auto",
  missingPolicy: "unavailable",
  vizMode: "side",
  ranked: [],
  lastCompare: null,
  seq: 0,
};

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtPct(v) {
  return v == null || !Number.isFinite(Number(v)) ? "Unavailable" : `${(Number(v) * 100).toFixed(1)}%`;
}

function setStatus(text, kind = "idle") {
  const el = $("paStatus");
  el.textContent = text;
  el.classList.toggle("is-busy", kind === "busy");
  el.classList.toggle("is-error", kind === "error");
}

function renderTargets() {
  const sel = $("targetSelect");
  const filtered = state.targets.filter((t) => state.bodyFilter === "all" || t.body === state.bodyFilter);
  sel.innerHTML = filtered
    .map((t) => `<option value="${esc(t.id)}">${esc(t.body)} · ${esc(t.short_name)}</option>`)
    .join("");
  if (filtered.some((t) => t.id === state.targetId)) {
    sel.value = state.targetId;
  } else if (filtered.length > 0) {
    state.targetId = filtered[0].id;
    sel.value = state.targetId;
  }
}

function renderOps() {
  const sel = $("opSelect");
  sel.innerHTML =
    `<option value="none">Default (2–98% Contrast Stretch)</option>` +
    state.operations.map((op) => `<option value="${esc(op.id)}">${esc(op.name)}</option>`).join("");
  sel.value = state.operation;
  renderOpParams();
}

function renderOpParams() {
  const wrap = $("opParams");
  wrap.innerHTML = "";
  const spec = state.operations.find((o) => o.id === state.operation);
  if (!spec || !spec.params?.length) return;
  for (const p of spec.params) {
    const val = state.params[p.id] ?? p.default;
    state.params[p.id] = val;
    const div = document.createElement("div");
    div.innerHTML = `<div class="pa-param-head"><label for="p_${esc(p.id)}">${esc(p.label)}</label><span class="pa-mono" id="pv_${esc(p.id)}">${esc(val)}</span></div>
      <input id="p_${esc(p.id)}" type="range" min="${p.min}" max="${p.max}" step="${p.step}" value="${val}">`;
    const input = div.querySelector("input");
    input.addEventListener("input", () => {
      state.params[p.id] = Number(input.value);
      $(`pv_${p.id}`).textContent = input.value;
      runCompare();
    });
    wrap.appendChild(div);
  }
}

async function fetchRankedCandidates() {
  setStatus("Ranking candidates…", "busy");
  const beta = Number((1 - state.alpha).toFixed(2));
  const body = {
    target_id: state.targetId,
    top_k: 20,
    min_separation_cells: 3,
    new_only: true,
    min_distance_km: 800,
    max_per_country: 2,
    scoring_mode: state.scoringMode,
    alpha: state.scoringMode === "integrated" ? state.alpha : undefined,
    beta: state.scoringMode === "integrated" ? beta : undefined,
    image_tier: state.imageTier,
    missing_modality: state.missingPolicy,
  };
  const res = await fetch("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  const data = await res.json();
  state.ranked = data.results || [];

  const cov = data.image_coverage;
  $("coverageNote").textContent = cov
    ? `Evaluated ${cov.evaluated_candidates} candidates (${cov.image_available_count} with imagery, ${cov.high_res_sentinel2_count} high-res Sentinel-2) out of ${cov.total_land_cells.toLocaleString()} land cells.`
    : `Environmental-only mode over 78,247 land cells (no image modality applied).`;

  const sel = $("candidateSelect");
  sel.innerHTML = state.ranked
    .map(
      (r) =>
        `<option value="${r.lat},${r.lon}">#${r.rank} ${esc(r.label.text)} (${fmtPct(r.score)})</option>`
    )
    .join("");

  if (state.ranked.length > 0) {
    const first = state.ranked[0];
    state.lat = first.lat;
    state.lon = first.lon;
    $("latInput").value = state.lat;
    $("lonInput").value = state.lon;
    sel.value = `${state.lat},${state.lon}`;
  }
  renderCandidateTable();
}

function renderCandidateTable() {
  const tbody = $("candidateTbody");
  tbody.innerHTML = state.ranked
    .map((r) => {
      const se = r.environmental_score ?? r.score;
      const si = r.image_score ?? null;
      const sc = r.integrated_score ?? r.score;
      const active = Math.abs(r.lat - state.lat) < 0.01 && Math.abs(r.lon - state.lon) < 0.01;
      return `<tr class="${active ? "is-active" : ""}">
        <td class="num">#${r.rank}</td>
        <td>${esc(r.label.text)}</td>
        <td class="num">${r.lat.toFixed(2)}°, ${r.lon.toFixed(2)}°</td>
        <td class="num">${fmtPct(se)}</td>
        <td class="num">${si == null ? "—" : fmtPct(si)}</td>
        <td class="num"><b>${fmtPct(sc)}</b></td>
        <td class="num">${esc(r.image_tier || "env-only")}</td>
        <td><button type="button" class="pa-btn-ghost pa-pick-row" data-lat="${r.lat}" data-lon="${r.lon}">Inspect</button></td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll(".pa-pick-row").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.lat = Number(btn.dataset.lat);
      state.lon = Number(btn.dataset.lon);
      $("latInput").value = state.lat;
      $("lonInput").value = state.lon;
      $("candidateSelect").value = `${state.lat},${state.lon}`;
      renderCandidateTable();
      runCompare();
    });
  });
}

async function runCompare() {
  const ticket = ++state.seq;
  setStatus("Comparing…", "busy");
  const beta = Number((1 - state.alpha).toFixed(2));
  try {
    const res = await fetch("/api/planetary/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_id: state.targetId,
        lat: state.lat,
        lon: state.lon,
        operation: state.operation,
        params: state.params,
        scoring_mode: state.scoringMode,
        alpha: state.scoringMode === "integrated" ? state.alpha : undefined,
        beta: state.scoringMode === "integrated" ? beta : undefined,
        image_tier: state.imageTier,
        missing_modality: state.missingPolicy,
      }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    const data = await res.json();
    if (ticket !== state.seq) return;
    state.lastCompare = data;
    renderComparison(data);
    setStatus("Done", "idle");
  } catch (err) {
    if (ticket !== state.seq) return;
    setStatus(`Error: ${err.message}`, "error");
  }
}

function renderComparison(d) {
  const f = d.fusion;
  $("kpiSe").textContent = fmtPct(f.environmental_score);
  $("kpiSeSub").textContent =
    d.environmental.percentile != null
      ? `Percentile: ${d.environmental.percentile}% of Earth land cells`
      : "No valid environmental cell";

  $("kpiSi").textContent = fmtPct(f.image_score);
  $("kpiSiSub").textContent = d.earth_panel.available
    ? `Tier: ${d.earth_panel.metadata.image_tier} · Feature-based Sᵢ`
    : "Earth imagery unavailable under selected tier";

  $("kpiSc").textContent = fmtPct(f.integrated_score);
  const envPctW = f.environmental_contribution != null ? f.environmental_contribution * 100 : 0;
  const imgPctW = f.image_contribution != null ? f.image_contribution * 100 : 0;
  $("contribEnvBar").style.width = `${envPctW.toFixed(1)}%`;
  $("contribImgBar").style.width = `${imgPctW.toFixed(1)}%`;
  $("kpiScSub").textContent =
    f.policy_note ||
    `Mode: ${f.scoring_mode} · α=${f.alpha.toFixed(2)}, β=${f.beta.toFixed(2)} (Env +${(envPctW).toFixed(1)}%, Img +${(imgPctW).toFixed(1)}%)`;

  $("openFinderLink").href = `finder.html#target=${encodeURIComponent(d.target.id)}`;
  $("panelATitle").textContent = `${d.target.body} · ${d.target.short_name}`;
  $("panelBTitle").textContent = `${d.earth_location.label?.text || "Earth"} (${d.earth_location.lat}°, ${d.earth_location.lon}°)`;

  renderPanelsByViz(d);
  renderMeta($("panelAMeta"), d.planetary_panel.metadata, d.operation.name);
  if (d.earth_panel.available) {
    $("panelBGrid").hidden = false;
    $("earthUnavailableNote").hidden = true;
    renderMeta($("panelBMeta"), d.earth_panel.metadata, d.operation.name);
  } else {
    $("panelBGrid").hidden = true;
    $("earthUnavailableNote").hidden = false;
    $("earthUnavailableNote").textContent =
      d.earth_panel.metadata.resolution_note || "No cached imagery available for this coordinate under the selected tier.";
    renderMeta($("panelBMeta"), d.earth_panel.metadata, d.operation.name);
  }

  // Environmental bars
  $("envBars").innerHTML = d.environmental.criteria
    .map((c) => {
      const pct = c.similarity == null ? 0 : c.similarity * 100;
      const off = c.weight === 0 ? " (off)" : "";
      return `<div class="pa-bar-row">
        <span>${esc(c.label)}${off}</span>
        <div class="pa-bar-track"><div class="pa-bar-fill is-env" style="width:${pct.toFixed(1)}%"></div></div>
        <span class="pa-bar-val">${c.similarity == null ? "—" : `${pct.toFixed(0)}%`}</span>
      </div>`;
    })
    .join("");

  // Image feature bars
  if (d.image_similarity) {
    const comps = d.image_similarity.components;
    const labels = {
      texture: "Texture (GLCM + LBP)",
      edge: "Edge (Canny + Sobel)",
      morphology: "Morphology & Roughness",
      frequency: "Frequency (2D FFT)",
      histogram: "Histogram & Entropy",
    };
    $("imgBars").innerHTML = Object.entries(comps)
      .map(([k, v]) => {
        const pct = v * 100;
        return `<div class="pa-bar-row">
          <span>${esc(labels[k] || k)}</span>
          <div class="pa-bar-track"><div class="pa-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="pa-bar-val">${pct.toFixed(1)}%</span>
        </div>`;
      })
      .join("");

    const refCirc = d.planetary_panel.features.morphology.candidate_circular_features;
    const eCirc = d.earth_panel.features.morphology.candidate_circular_features;
    const pm = d.image_similarity.supplementary?.pixel_metrics;
    $("imgFeatureNotes").innerHTML =
      `<b>Candidate circular features</b> (not confirmed impact craters): Planetary=${refCirc.count} (${refCirc.density_per_10k_px}/10k px), Earth=${eCirc.count} (${eCirc.density_per_10k_px}/10k px).` +
      (pm
        ? `<br><b>Supplementary non-aligned pixel metrics:</b> SSIM=${pm.ssim}, PSNR=${pm.psnr_db ?? "∞"} dB (not used as primary cross-planet similarity).`
        : "");
    $("imgMiniCharts").hidden = false;
    drawOverlayGraph(
      $("paHistCanvas"),
      d.planetary_panel.features.histogram.bins_32,
      d.earth_panel.features.histogram.bins_32,
      "bars"
    );
    drawOverlayGraph(
      $("paFftCanvas"),
      d.planetary_panel.features.frequency.radial_profile,
      d.earth_panel.features.frequency.radial_profile,
      "line"
    );
  } else {
    $("imgMiniCharts").hidden = true;
    $("imgBars").innerHTML = `<p class="pa-hint">Image similarity unavailable for this coordinate under the selected tier.</p>`;
    $("imgFeatureNotes").textContent = "";
  }

  $("downloadReportBtn").disabled = false;
  $("downloadImgBtn").disabled = !d.earth_panel.available;
}

function drawOverlayGraph(canvas, planArr, earthArr, style = "bars") {
  if (!canvas || !planArr?.length || !earthArr?.length) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Subtle horizontal grid lines
  ctx.strokeStyle = "#1e1e26";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const y = (h * i) / 4;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  const maxV = Math.max(1e-6, ...planArr, ...earthArr);
  const padTop = 8;
  const padBot = 6;
  const plotH = h - padTop - padBot;

  if (style === "bars") {
    const n = planArr.length;
    const step = w / n;
    for (let i = 0; i < n; i++) {
      const h1 = (planArr[i] / maxV) * plotH;
      const h2 = (earthArr[i] / maxV) * plotH;
      ctx.fillStyle = "rgba(124, 183, 255, 0.55)";
      ctx.fillRect(i * step + 1, h - padBot - h1, Math.max(2, step - 2), h1);
      ctx.fillStyle = "rgba(255, 73, 97, 0.55)";
      ctx.fillRect(i * step + 1, h - padBot - h2, Math.max(2, step - 2), h2);
    }
  } else {
    const drawCurve = (arr, stroke, fill) => {
      const n = arr.length;
      const step = w / Math.max(1, n - 1);
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = i * step;
        const y = h - padBot - (arr[i] / maxV) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.lineTo(w, h - padBot);
      ctx.lineTo(0, h - padBot);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    };
    drawCurve(planArr, "#7cb7ff", "rgba(124, 183, 255, 0.16)");
    drawCurve(earthArr, "#ff4961", "rgba(255, 73, 97, 0.16)");
  }
}

function renderPanelsByViz(d) {
  const mode = state.vizMode;
  $("stagePanels").hidden = mode === "wipe" || mode === "diff";
  $("stageWipe").hidden = mode !== "wipe";
  $("stageDiff").hidden = mode !== "diff";

  const pPanel = d.planetary_panel;
  const ePanel = d.earth_panel;

  const pickImg = (panel, which) => {
    if (!panel || panel.available === false) return "";
    if (which === "edge") return `data:image/png;base64,${panel.edge_png_b64}`;
    if (which === "texture") return `data:image/png;base64,${panel.texture_lbp_png_b64}`;
    if (which === "fft") return `data:image/png;base64,${panel.fft_png_b64}`;
    return `data:image/png;base64,${panel.processed_png_b64}`;
  };

  $("imgPlanOrig").src = `data:image/png;base64,${pPanel.original_png_b64}`;
  $("imgPlanProc").src = pickImg(pPanel, mode);
  const capLabel =
    mode === "edge" ? "Canny Edges" : mode === "texture" ? "LBP Texture" : mode === "fft" ? "2D FFT Spectrum" : d.operation.name;
  $("capPlanProc").textContent = capLabel;
  $("capEarthProc").textContent = capLabel;

  if (ePanel.available) {
    $("imgEarthOrig").src = `data:image/png;base64,${ePanel.original_png_b64}`;
    $("imgEarthProc").src = pickImg(ePanel, mode);
    $("wipePlanet").src = `data:image/png;base64,${pPanel.processed_png_b64}`;
    $("wipeEarth").src = `data:image/png;base64,${ePanel.processed_png_b64}`;
  }

  if (d.difference_map?.png_b64) {
    $("imgDiff").src = `data:image/png;base64,${d.difference_map.png_b64}`;
    $("diffNote").textContent = d.difference_map.note;
  }
}

function renderMeta(dl, meta, opName) {
  const prep = meta.preprocessing || {};
  const rows = [
    ["Sensor", meta.sensor || "—"],
    ["Dataset", meta.source_url ? `<a href="${esc(meta.source_url)}" target="_blank" rel="noopener">${esc(meta.dataset_id)}</a>` : esc(meta.dataset_id)],
    ["Resolution", meta.resolution_note || "—"],
    ["Acquisition", meta.acquisition_date || "—"],
    ["Operation", opName],
    ["No-data %", prep.nodata_fraction != null ? `${(prep.nodata_fraction * 100).toFixed(2)}%` : "—"],
  ];
  dl.innerHTML = rows.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join("");
}

async function runEvaluation() {
  setStatus("Evaluating models…", "busy");
  const beta = Number((1 - state.alpha).toFixed(2));
  try {
    const res = await fetch("/api/planetary/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_id: state.targetId,
        alpha: state.alpha,
        beta,
        image_tier: state.imageTier,
      }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    const ev = await res.json();
    const box = $("evalResults");
    box.hidden = false;
    const fmtM = (m) =>
      `<p>ROC-AUC: ${m.roc_auc ?? "—"}</p><p>Avg Precision: ${m.average_precision ?? "—"}</p><p>Precision / Recall: ${m.precision ?? "—"} / ${m.recall ?? "—"}</p><p>n(+/-): ${m.n_pos} / ${m.n_neg}</p>`;
    box.innerHTML = `
      <div class="pa-eval-cards">
        <div class="pa-eval-card"><h4>Environmental-Only</h4>${fmtM(ev.models.environmental_only)}</div>
        <div class="pa-eval-card"><h4>Image-Only</h4>${fmtM(ev.models.image_only)}</div>
        <div class="pa-eval-card"><h4>Integrated (${ev.weights.alpha}/${ev.weights.beta})</h4>${fmtM(ev.models.integrated)}</div>
      </div>
      <div class="pa-table-wrap">
        <table class="pa-table">
          <thead><tr><th>α (Env)</th><th>β (Img)</th><th>Spearman ρ vs Env</th><th>Top-5 Overlap</th><th>Top Site</th><th>Top Score</th></tr></thead>
          <tbody>${ev.weight_sensitivity
            .map(
              (w) =>
                `<tr><td class="num">${w.alpha}</td><td class="num">${w.beta}</td><td class="num">${w.spearman_vs_env}</td><td class="num">${(w.top_k_overlap_vs_env * 100).toFixed(0)}%</td><td>${esc(w.top_candidate_id)}</td><td class="num">${fmtPct(w.top_score)}</td></tr>`
            )
            .join("")}</tbody>
        </table>
      </div>
      <p class="pa-hint"><b>Feature Ablation ROC-AUC (Integrated):</b> ${Object.entries(ev.feature_ablation_roc_auc)
        .map(([k, v]) => `drop ${k}=${v ?? "—"}`)
        .join(" · ")}</p>
      <p class="pa-hint"><b>Limitations:</b> ${esc(ev.limitations.join(" "))}</p>
    `;
    setStatus("Evaluation ready", "idle");
  } catch (err) {
    setStatus(`Eval error: ${err.message}`, "error");
  }
}

async function init() {
  // Parse optional URL query params (?target=jezero_crater&lat=...&lon=...)
  const qs = new URLSearchParams(location.search);
  if (qs.get("target")) state.targetId = qs.get("target");
  if (qs.get("lat")) state.lat = Number(qs.get("lat"));
  if (qs.get("lon")) state.lon = Number(qs.get("lon"));

  setStatus("Loading…", "busy");
  try {
    const [tRes, oRes] = await Promise.all([
      fetch("/api/targets").then((r) => r.json()),
      fetch("/api/dip/operations").then((r) => r.json()),
    ]);
    state.targets = tRes.targets || [];
    state.operations = oRes.operations || [];
    renderTargets();
    renderOps();

    document.querySelectorAll(".pa-body-tabs .pa-seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        state.bodyFilter = btn.dataset.body;
        document.querySelectorAll(".pa-body-tabs .pa-seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
        renderTargets();
        await fetchRankedCandidates();
        await runCompare();
      });
    });

    $("targetSelect").addEventListener("change", async (e) => {
      state.targetId = e.target.value;
      await fetchRankedCandidates();
      await runCompare();
    });

    $("candidateSelect").addEventListener("change", (e) => {
      const [la, lo] = e.target.value.split(",").map(Number);
      state.lat = la;
      state.lon = lo;
      $("latInput").value = la;
      $("lonInput").value = lo;
      renderCandidateTable();
      runCompare();
    });

    $("applyCoordBtn").addEventListener("click", () => {
      state.lat = Number($("latInput").value);
      state.lon = Number($("lonInput").value);
      runCompare();
    });

    $("tierSelect").addEventListener("change", async (e) => {
      state.imageTier = e.target.value;
      await fetchRankedCandidates();
      await runCompare();
    });

    $("opSelect").addEventListener("change", (e) => {
      state.operation = e.target.value;
      state.params = {};
      renderOpParams();
      runCompare();
    });

    document.querySelectorAll(".pa-mode-tabs .pa-seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        state.scoringMode = btn.dataset.mode;
        document.querySelectorAll(".pa-mode-tabs .pa-seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
        $("weightBox").hidden = state.scoringMode !== "integrated";
        await fetchRankedCandidates();
        await runCompare();
      });
    });

    $("alphaSlider").addEventListener("input", (e) => {
      state.alpha = Number(e.target.value);
      const beta = Number((1 - state.alpha).toFixed(2));
      $("alphaReadout").textContent = `${state.alpha.toFixed(2)} / ${beta.toFixed(2)}`;
      runCompare();
    });
    $("alphaSlider").addEventListener("change", async () => {
      await fetchRankedCandidates();
    });

    $("missingPolicySelect").addEventListener("change", async (e) => {
      state.missingPolicy = e.target.value;
      await fetchRankedCandidates();
      await runCompare();
    });

    document.querySelectorAll(".pa-viz-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.vizMode = btn.dataset.viz;
        document.querySelectorAll(".pa-viz-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
        if (state.lastCompare) renderPanelsByViz(state.lastCompare);
      });
    });

    $("wipeSlider").addEventListener("input", (e) => {
      const pct = Number(e.target.value);
      $("wipeOverlay").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
      $("wipeLine").style.left = `${pct}%`;
    });

    $("runEvalBtn").addEventListener("click", runEvaluation);

    $("downloadReportBtn").addEventListener("click", () => {
      if (!state.lastCompare) return;
      const blob = new Blob([JSON.stringify(state.lastCompare, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `astrava-comparison-${state.targetId}-${state.lat}_${state.lon}.json`;
      a.click();
    });

    $("downloadImgBtn").addEventListener("click", () => {
      const b64 = state.lastCompare?.earth_panel?.processed_png_b64;
      if (!b64) return;
      const a = document.createElement("a");
      a.href = `data:image/png;base64,${b64}`;
      a.download = `astrava-earth-processed-${state.operation}.png`;
      a.click();
    });

    await fetchRankedCandidates();
    if (qs.get("lat") && qs.get("lon")) {
      const qLat = Number(qs.get("lat"));
      const qLon = Number(qs.get("lon"));
      if (Number.isFinite(qLat) && Number.isFinite(qLon)) {
        state.lat = qLat;
        state.lon = qLon;
        $("latInput").value = qLat;
        $("lonInput").value = qLon;
        const sel = $("candidateSelect");
        const matched = state.ranked.find((r) => Math.abs(r.lat - qLat) < 0.05 && Math.abs(r.lon - qLon) < 0.05);
        if (matched) {
          sel.value = `${matched.lat},${matched.lon}`;
        } else {
          const opt = document.createElement("option");
          opt.value = `${qLat},${qLon}`;
          opt.textContent = `Selected from Globe (${qLat.toFixed(2)}°, ${qLon.toFixed(2)}°)`;
          sel.prepend(opt);
          sel.value = opt.value;
        }
        renderCandidateTable();
      }
    }
    await runCompare();
  } catch (err) {
    setStatus(`Init error: ${err.message}`, "error");
  }
}

init();
