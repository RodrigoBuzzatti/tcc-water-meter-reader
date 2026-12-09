/* TCC Water Meter Reader — PT-BR Lightweight Web UI */

const STATUS_META = {
  OK: { label: "OK", cls: "pill-ok" },
  NO_DETECTION: { label: "Não Detectado", cls: "pill-danger" },
  LOW_CONFIDENCE: { label: "Baixa Confiança", cls: "pill-warn" },
  ROLLOVER_DETECTED: { label: "Virada Detectada", cls: "pill-blue" },
  ANOMALY_DECREASE: { label: "Leitura Menor", cls: "pill-danger" },
  ANOMALY_SPIKE: { label: "Pico de Consumo", cls: "pill-warn" },
};

const state = {
  units: [],
  mediaStream: null,
  lastPrediction: null,
};

const el = (id) => document.getElementById(id);

function todayISO() {
  const now = new Date();
  const offset = now.getTimezoneOffset();
  const local = new Date(now.getTime() - offset * 60000);
  return local.toISOString().slice(0, 10);
}

function formatDateBR(iso) {
  if (!iso) return "—";
  const [y, m, d] = iso.split("-");
  return `${d}/${m}/${y}`;
}

function showToast(msg) {
  const toast = el("toast");
  toast.textContent = msg;
  toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toast.classList.add("hidden"), 3400);
}

/* ==================== TABS ==================== */
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", b === btn ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${target}`);
    });
    if (target === "history") {
      loadHistory();
    }
  });
});

/* ==================== UNITS ==================== */
async function loadUnits(preserveSelection = true) {
  const refDate = el("reading-date").value || todayISO();
  const prevSelected = preserveSelection ? el("unit-select").value : null;

  const res = await fetch(`/api/v1/units?reading_date=${encodeURIComponent(refDate)}`);
  if (!res.ok) return;
  state.units = await res.json();

  const readCount = state.units.filter((u) => u.read_on_date).length;
  el("progress-pill").textContent = `${readCount} / ${state.units.length} lidas na data`;

  const select = el("unit-select");
  const filterUnit = el("filter-unit");
  const prevFilter = filterUnit.value;

  select.innerHTML = "";
  filterUnit.innerHTML = '<option value="">Todas as Unidades</option>';

  for (const u of state.units) {
    const check = u.read_on_date ? " ✓" : "";
    const lastStr = u.last_integer_m3 !== null ? ` (última: ${String(u.last_integer_m3).padStart(4, "0")} m³)` : "";
    const opt = document.createElement("option");
    opt.value = u.id;
    opt.textContent = `${u.label}${check}${lastStr}`;
    select.appendChild(opt);

    const fopt = document.createElement("option");
    fopt.value = u.id;
    fopt.textContent = u.label;
    filterUnit.appendChild(fopt);
  }

  if (prevSelected && state.units.some((u) => u.id === prevSelected)) {
    select.value = prevSelected;
  } else {
    const firstUnread = state.units.find((u) => !u.read_on_date);
    select.value = firstUnread ? firstUnread.id : state.units[0]?.id || "01";
  }
  filterUnit.value = prevFilter;
  updateUnitInfoBar();
}

function updateUnitInfoBar() {
  const unitId = el("unit-select").value;
  const u = state.units.find((item) => item.id === unitId);
  if (!u) return;
  const bar = el("unit-last-info");
  if (u.last_integer_m3 !== null) {
    bar.textContent =
      `${u.label} (${u.integer_digits}+${u.decimal_digits} dígitos) • ` +
      `Última leitura: ${String(u.last_integer_m3).padStart(u.integer_digits, "0")} m³ em ${formatDateBR(u.last_reading_date)}` +
      (u.read_on_date ? " • ✓ Já lida nesta data" : "");
  } else {
    bar.textContent = `${u.label} (${u.integer_digits}+${u.decimal_digits} dígitos) • Nenhuma leitura anterior registrada.`;
  }
}

el("unit-select").addEventListener("change", updateUnitInfoBar);
el("reading-date").addEventListener("change", () => loadUnits(true));

/* ==================== CAMERA & UPLOAD ==================== */
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false,
    });
    state.mediaStream = stream;
    const video = el("webcam-video");
    video.srcObject = stream;
    video.classList.remove("hidden");
    el("upload-preview").classList.add("hidden");
    el("camera-placeholder").classList.add("hidden");
    el("guide-overlay").classList.remove("hidden");
    el("btn-start-cam").classList.add("hidden");
    el("btn-snap").classList.remove("hidden");
    el("btn-stop-cam").classList.remove("hidden");
  } catch (err) {
    showToast("Não foi possível acessar a câmera. Use 'Enviar / Tirar Foto'.");
    console.error(err);
  }
}

function stopCamera() {
  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((t) => t.stop());
    state.mediaStream = null;
  }
  el("webcam-video").classList.add("hidden");
  el("guide-overlay").classList.add("hidden");
  el("btn-start-cam").classList.remove("hidden");
  el("btn-snap").classList.add("hidden");
  el("btn-stop-cam").classList.add("hidden");
  if (el("upload-preview").classList.contains("hidden")) {
    el("camera-placeholder").classList.remove("hidden");
  }
}

el("btn-start-cam").addEventListener("click", startCamera);
el("btn-stop-cam").addEventListener("click", stopCamera);

el("btn-snap").addEventListener("click", () => {
  const video = el("webcam-video");
  if (!video.videoWidth) return;
  const canvas = el("capture-canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob(
    (blob) => {
      if (blob) {
        const preview = el("upload-preview");
        preview.src = URL.createObjectURL(blob);
        predictImageBlob(blob, "webcam_capture.jpg");
      }
    },
    "image/jpeg",
    0.94
  );
});

el("file-input").addEventListener("change", (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  stopCamera();
  const preview = el("upload-preview");
  preview.src = URL.createObjectURL(file);
  preview.classList.remove("hidden");
  el("camera-placeholder").classList.add("hidden");
  predictImageBlob(file, file.name);
  ev.target.value = "";
});

/* ==================== PREDICT ==================== */
async function predictImageBlob(blob, filename) {
  const unitId = el("unit-select").value;
  const readingDate = el("reading-date").value || todayISO();
  const recognizer = el("model-select").value;
  const useClahe = el("clahe-toggle").checked;

  const form = new FormData();
  form.append("unit_id", unitId);
  form.append("reading_date", readingDate);
  form.append("recognizer", recognizer);
  form.append("use_clahe", String(useClahe));
  form.append("image", blob, filename);

  el("loading-bar").classList.remove("hidden");
  try {
    const res = await fetch("/api/v1/readings/predict", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Erro na predição" }));
      showToast(err.detail || "Falha ao processar imagem.");
      return;
    }
    const data = await res.json();
    state.lastPrediction = data;
    renderPrediction(data);
  } catch (err) {
    console.error(err);
    showToast("Erro de conexão com o servidor local.");
  } finally {
    el("loading-bar").classList.add("hidden");
  }
}

function renderPrediction(data) {
  el("review-empty").classList.add("hidden");
  el("review-content").classList.remove("hidden");

  // Status badge
  const meta = STATUS_META[data.validation_status] || { label: data.validation_status, cls: "pill-muted" };
  const badge = el("status-badge");
  badge.textContent = meta.label;
  badge.className = `pill ${meta.cls}`;

  // Crop preview
  const cropImg = el("crop-preview");
  if (data.crop_preview_base64) {
    cropImg.src = data.crop_preview_base64;
    cropImg.classList.remove("hidden");
  } else {
    cropImg.classList.add("hidden");
  }

  const detConfStr = data.detector_confidence !== null ? `${Math.round(data.detector_confidence * 100)}%` : "—";
  const rotStr = data.orientation_degrees !== null ? `${data.orientation_degrees}°` : "—";
  const zoomStr = data.used_center_zoom ? " • Center-Zoom" : "";
  el("inference-meta").textContent =
    `Modelo: ${data.recognizer_used.toUpperCase()} ONNX • Detecção: ${detConfStr}${zoomStr} • Orientação: ${rotStr} • ${data.latency_ms} ms`;

  // Visual digit tiles (4 black integer + 2 red decimal)
  const tiles = el("digit-tiles");
  tiles.innerHTML = "";
  const unit = state.units.find((u) => u.id === data.unit_id);
  const intCount = unit ? unit.integer_digits : 4;
  const digits = data.raw_digits || "";
  const confs = data.char_confidences || [];

  if (!digits) {
    tiles.innerHTML = '<span class="meta-small">Nenhum dígito reconhecido — digite manualmente abaixo.</span>';
  } else {
    for (let i = 0; i < digits.length; i++) {
      if (i === intCount) {
        const sep = document.createElement("span");
        sep.className = "digit-sep";
        sep.textContent = ",";
        tiles.appendChild(sep);
      }
      const isInt = i < intCount;
      const conf = confs[i] ?? null;
      const tile = document.createElement("div");
      tile.className = `digit-tile ${isInt ? "black-drum" : "red-drum"}`;
      if (isInt && conf !== null && conf < 0.85) {
        tile.classList.add("low-conf");
      }
      tile.innerHTML =
        `<div class="digit-char">${digits[i]}</div>` +
        `<div class="digit-conf">${conf !== null ? Math.round(conf * 100) + "%" : "—"}</div>`;
      tiles.appendChild(tile);
    }
  }

  // Warnings & info notes
  const alertsBox = el("alerts-box");
  alertsBox.innerHTML = "";
  const isDanger = data.validation_status === "ANOMALY_DECREASE" || data.validation_status === "NO_DETECTION";
  for (const w of data.warnings || []) {
    const div = document.createElement("div");
    div.className = `alert ${isDanger ? "alert-danger" : "alert-warn"}`;
    div.textContent = `⚠️ ${w}`;
    alertsBox.appendChild(div);
  }
  for (const note of data.info_notes || []) {
    const div = document.createElement("div");
    div.className = "alert alert-info";
    div.textContent = `ℹ️ ${note}`;
    alertsBox.appendChild(div);
  }

  // Delta summary
  const deltaBox = el("delta-summary");
  if (data.previous_integer_m3 !== null) {
    const sign = data.delta_m3 !== null && data.delta_m3 >= 0 ? "+" : "";
    const deltaText = data.delta_m3 !== null ? `${sign}${data.delta_m3} m³` : "—";
    deltaBox.textContent =
      `Leitura anterior: ${String(data.previous_integer_m3).padStart(intCount, "0")} m³ ` +
      `(${formatDateBR(data.previous_reading_date)}) • Consumo calculado: ${deltaText}`;
  } else {
    deltaBox.textContent = "Primeira leitura registrada para esta unidade.";
  }

  el("overwrite-banner").classList.toggle("hidden", !data.will_overwrite_same_day);

  // Fill editable fields
  el("input-int-m3").value = data.integer_str || (data.integer_m3 !== null ? String(data.integer_m3).padStart(intCount, "0") : "");
  el("input-dec").value = data.decimal_str || "";
  el("input-notes").value = "";
}

/* ==================== SAVE READING ==================== */
el("confirm-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const pred = state.lastPrediction;
  if (!pred) return;

  const intStr = el("input-int-m3").value.replace(/\D/g, "");
  const decStr = el("input-dec").value.replace(/\D/g, "");
  if (!intStr) {
    showToast("Informe a leitura inteira em m³.");
    return;
  }

  const unit = state.units.find((u) => u.id === pred.unit_id);
  const intDigits = unit ? unit.integer_digits : 4;
  const decDigits = unit ? unit.decimal_digits : 2;
  const paddedInt = intStr.padStart(intDigits, "0");
  const paddedDec = decStr.padEnd(decDigits, "0").slice(0, decDigits);
  const combinedRaw = `${paddedInt}${paddedDec}`;
  const intVal = parseInt(paddedInt, 10);
  const fullVal = parseFloat(`${paddedInt}.${paddedDec}`);
  const wasEdited = combinedRaw !== (pred.raw_digits || "");

  const payload = {
    unit_id: pred.unit_id,
    reading_date: pred.reading_date,
    temp_image_id: pred.temp_image_id,
    raw_digits: combinedRaw,
    predicted_raw_digits: pred.raw_digits || "",
    integer_m3: intVal,
    full_value_m3: fullVal,
    detector_confidence: pred.detector_confidence,
    min_int_confidence: pred.min_int_confidence,
    min_dec_confidence: pred.min_dec_confidence,
    validation_status: pred.validation_status,
    was_edited: wasEdited,
    notes: el("input-notes").value.trim(),
  };

  try {
    const res = await fetch("/api/v1/readings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Erro ao salvar leitura." }));
      showToast(err.detail || "Erro ao salvar leitura.");
      return;
    }
    const saved = await res.json();
    const actionTxt = saved.was_overwritten ? "atualizada" : "salva";
    showToast(`Leitura da Casa ${saved.unit_id} (${String(saved.integer_m3).padStart(4, "0")} m³) ${actionTxt}!`);

    // Refresh units and auto-advance to the next unread unit
    await loadUnits(false);
    el("review-content").classList.add("hidden");
    el("review-empty").classList.remove("hidden");
    el("status-badge").textContent = "Aguardando foto";
    el("status-badge").className = "pill pill-muted";
    state.lastPrediction = null;
  } catch (err) {
    console.error(err);
    showToast("Falha de rede ao salvar leitura.");
  }
});

/* ==================== HISTORY & CSV ==================== */
function buildHistoryQuery() {
  const params = new URLSearchParams();
  const u = el("filter-unit").value;
  const s = el("filter-start").value;
  const e = el("filter-end").value;
  if (u) params.set("unit_id", u);
  if (s) params.set("start_date", s);
  if (e) params.set("end_date", e);
  return params.toString();
}

async function loadHistory() {
  const qs = buildHistoryQuery();
  el("btn-export-csv").href = `/api/v1/readings/export.csv${qs ? "?" + qs : ""}`;

  const res = await fetch(`/api/v1/readings${qs ? "?" + qs : ""}`);
  if (!res.ok) return;
  const rows = await res.json();
  const tbody = el("history-tbody");

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="10" class="table-empty">Nenhuma leitura encontrada para o filtro atual.</td></tr>';
    return;
  }

  tbody.innerHTML = "";
  for (const r of rows) {
    const st = STATUS_META[r.validation_status] || { label: r.validation_status, cls: "pill-muted" };
    const deltaStr = r.delta_m3 === null ? "—" : `${r.delta_m3 >= 0 ? "+" : ""}${r.delta_m3} m³`;
    const confStr = r.min_int_confidence !== null ? `${Math.round(r.min_int_confidence * 100)}%` : "—";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>Casa ${r.unit_id}</strong></td>
      <td>${formatDateBR(r.reading_date)}</td>
      <td><strong>${String(r.integer_m3).padStart(4, "0")}</strong></td>
      <td>${r.full_value_m3.toFixed(2)}</td>
      <td>${deltaStr}</td>
      <td><span class="pill ${st.cls}">${st.label}</span></td>
      <td>${confStr}</td>
      <td>${r.was_edited ? "Sim" : "Não"}</td>
      <td class="notes-col">${escapeHtml(r.notes || "")}</td>
      <td>
        ${r.raw_image_url ? '<button class="btn btn-outline btn-sm btn-view">🖼️ Foto</button>' : ""}
        <button class="btn btn-danger-sm btn-del" title="Excluir leitura">🗑️</button>
      </td>
    `;
    const viewBtn = tr.querySelector(".btn-view");
    if (viewBtn) {
      viewBtn.addEventListener("click", () => openPhotoModal(r));
    }
    tr.querySelector(".btn-del").addEventListener("click", async () => {
      if (!confirm(`Excluir leitura da Casa ${r.unit_id} em ${formatDateBR(r.reading_date)}?`)) return;
      const dres = await fetch(`/api/v1/readings/${r.id}`, { method: "DELETE" });
      if (dres.ok) {
        showToast("Leitura excluída.");
        await loadHistory();
        await loadUnits(true);
      }
    });
    tbody.appendChild(tr);
  }
}

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

el("btn-apply-filters").addEventListener("click", loadHistory);
el("btn-clear-filters").addEventListener("click", () => {
  el("filter-unit").value = "";
  el("filter-start").value = "";
  el("filter-end").value = "";
  loadHistory();
});

/* ==================== PHOTO MODAL ==================== */
function openPhotoModal(row) {
  el("modal-title").textContent = `Casa ${row.unit_id} — ${formatDateBR(row.reading_date)}`;
  el("modal-meta").textContent =
    `Confirmado: ${String(row.integer_m3).padStart(4, "0")} m³ (${row.full_value_m3.toFixed(2)}) • ` +
    `Predição IA: ${row.predicted_raw_digits || "—"} • Editado: ${row.was_edited ? "Sim" : "Não"}` +
    (row.notes ? ` • OBS: ${row.notes}` : "");
  const rawImg = el("modal-raw-img");
  const cropImg = el("modal-crop-img");
  rawImg.src = row.raw_image_url ? `${row.raw_image_url}?t=${Date.now()}` : "";
  cropImg.src = row.crop_image_url ? `${row.crop_image_url}?t=${Date.now()}` : "";
  cropImg.classList.toggle("hidden", !row.crop_image_url);
  el("photo-modal").classList.remove("hidden");
}

function closePhotoModal() {
  el("photo-modal").classList.add("hidden");
}

el("modal-close").addEventListener("click", closePhotoModal);
el("modal-backdrop").addEventListener("click", closePhotoModal);

/* ==================== INIT ==================== */
(async function init() {
  el("reading-date").value = todayISO();
  await loadUnits(false);
})();
