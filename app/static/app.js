// 🍎 Data Labeling Studio - Unified Application
const state = {
  jobId: null,
  queued: [],
  uploaded: 0,
  results: [],
  filter: "all",
  sort: "name",
  view: "gallery",
  currentImage: null,
  predictions: [],
  shapes: [],
  tool: "circle",
  isDrawing: false,
  drawStart: null,
  undoStack: [],
  redoStack: [],
};

const $ = (id) => document.getElementById(id);

function switchView(name) {
  state.view = name;
  document.querySelectorAll(".view-section").forEach(s => s.classList.remove("active"));
  document.querySelectorAll(".nav-tab").forEach(t => t.classList.remove("active"));
  $(name + "View").classList.add("active");
  document.querySelector(`[data-view="${name}"]`).classList.add("active");
  if (name === "assisted") initAssistedView();
  if (name === "review") initReviewView();
}

// Init when DOM ready
document.addEventListener("DOMContentLoaded", () => {
  // Nav tabs
  document.querySelectorAll(".nav-tab").forEach(tab => {
    tab.addEventListener("click", () => {
      const view = tab.dataset.view;
      if (view === "gallery") switchView("gallery");
      if (view === "assisted" && state.results.length) switchView("assisted");
      if (view === "review" && state.results.length) switchView("review");
    });
  });
  
  // Gallery events
  $("drop")?.addEventListener("dragover", e => {
    e.preventDefault();
    $("drop").classList.add("over");
  });
  $("drop")?.addEventListener("dragleave", () => $("drop").classList.remove("over"));
  $("drop")?.addEventListener("drop", e => {
    e.preventDefault();
    $("drop").classList.remove("over");
    addToQueue(e.dataTransfer.files);
  });
  $("fileInput")?.addEventListener("change", e => addToQueue(e.target.files));
  $("folderInput")?.addEventListener("change", e => addToQueue(e.target.files));
  $("runBtn")?.addEventListener("click", runDetection);
  $("resetBtn")?.addEventListener("click", resetJob);
  $("filter")?.addEventListener("change", e => {
    state.filter = e.target.value;
    renderGrid();
  });
  $("sort")?.addEventListener("change", e => {
    state.sort = e.target.value;
    renderGrid();
  });
  
  // Assisted toolbar
  document.querySelectorAll(".tool-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tool-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.tool = btn.dataset.tool;
    });
  });
  $("undoBtn")?.addEventListener("click", undoAction);
  $("redoBtn")?.addEventListener("click", redoAction);
  $("clearBtn")?.addEventListener("click", clearShapes);
  $("acceptPredBtn")?.addEventListener("click", acceptPred);
  $("rejectPredBtn")?.addEventListener("click", rejectPred);
  $("submitBtn")?.addEventListener("click", submitLabels);
  
  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if (state.view !== "assisted") return;
    if (e.key === "c" || e.key === "C") document.querySelector('[data-tool="circle"]')?.click();
    if (e.key === "b" || e.key === "B") document.querySelector('[data-tool="box"]')?.click();
    if (e.key === "z" || e.key === "Z") {
      e.preventDefault();
      if (e.shiftKey) redoAction();
      else undoAction();
    }
    if (e.key === "Enter") submitLabels();
  });
});

// GALLERY FUNCTIONS
async function createJob() {
  const conf = parseFloat($("conf").value);
  const iou = parseFloat($("iou").value);
  const r = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conf, iou }),
  });
  if (!r.ok) throw new Error("Failed to create job");
  state.jobId = (await r.json()).id;
  updateJobStatus();
}

async function uploadQueued() {
  if (!state.queued.length) return;
  if (!state.jobId) await createJob();
  const BATCH = 50;
  const total = state.uploaded + state.queued.length;
  $("queue").textContent = `Uploading ${state.uploaded} / ${total}…`;
  while (state.queued.length) {
    const chunk = state.queued.splice(0, BATCH);
    const form = new FormData();
    chunk.forEach(f => form.append("files", f, f.name));
    const r = await fetch(`/api/jobs/${state.jobId}/upload`, { method: "POST", body: form });
    if (!r.ok) {
      $("queue").textContent = "Upload failed";
      return;
    }
    state.uploaded = (await r.json()).uploaded;
    $("queue").textContent = `Uploaded ${state.uploaded} / ${total}`;
  }
  $("runBtn").disabled = false;
  $("resetBtn").hidden = false;
}

function addToQueue(files) {
  const imgs = [...files].filter(f => /\.(jpe?g|png|bmp|webp|tiff?)$/i.test(f.name));
  state.queued.push(...imgs);
  $("queue").textContent = `${state.queued.length} in queue…`;
  uploadQueued();
}

async function runDetection() {
  $("runBtn").disabled = true;
  $("progressPanel").classList.add("active");
  const r = await fetch(`/api/jobs/${state.jobId}/run`, { method: "POST" });
  if (!r.ok) {
    $("progressText").textContent = "Error";
    return;
  }
  pollStatus();
}

async function pollStatus() {
  const r = await fetch(`/api/jobs/${state.jobId}`);
  const j = await r.json();
  const pct = j.total ? Math.round(100 * j.processed / j.total) : 0;
  $("bar").style.width = pct + "%";
  $("progressText").textContent = `${j.status} — ${j.processed}/${j.total}`;
  if (j.status === "done") {
    await loadResults();
    $("progressPanel").classList.remove("active");
  } else if (j.status !== "error") {
    setTimeout(pollStatus, 800);
  }
}

async function loadResults() {
  const r = await fetch(`/api/jobs/${state.jobId}/images?limit=3500`);
  const j = await r.json();
  state.results = j.items;
  $("results").classList.add("active");
  $("resultsCount").textContent = `${j.total} images`;
  $("csvLink").href = `/api/jobs/${state.jobId}/download.csv`;
  $("zipLink").href = `/api/jobs/${state.jobId}/download.zip`;
  $("finalLink").href = `/api/jobs/${state.jobId}/final.zip`;
  renderGrid();
}

function renderGrid() {
  let items = state.results.slice();
  if (state.filter === "with") items = items.filter(x => x.n_boxes > 0);
  if (state.filter === "without") items = items.filter(x => x.n_boxes === 0);
  if (state.filter === "reviewed") items = items.filter(x => x.reviewed);
  if (state.filter === "unreviewed") items = items.filter(x => !x.reviewed);
  if (state.sort === "name") items.sort((a, b) => a.name.localeCompare(b.name));
  if (state.sort === "boxes_desc") items.sort((a, b) => b.n_boxes - a.n_boxes);
  if (state.sort === "boxes_asc") items.sort((a, b) => a.n_boxes - b.n_boxes);

  const grid = $("grid");
  grid.innerHTML = "";
  items.forEach(it => {
    const card = document.createElement("div");
    card.className = "card" + (it.reviewed ? " reviewed" : "");
    const src = it.annotated ? `/api/jobs/${state.jobId}/annotated/${it.stem}.jpg?t=${Date.now()}` : `/api/jobs/${state.jobId}/original/${it.name}`;
    card.innerHTML = `${it.reviewed ? '<div class="review-flag">✓</div>' : ''}<img loading="lazy" src="${src}" alt="${it.name}"><div class="card-caption"><span>${it.name}</span><span class="badge">${it.n_boxes}</span></div>`;
    grid.appendChild(card);
  });
}

function resetJob() {
  state.jobId = null;
  state.queued = [];
  state.uploaded = 0;
  state.results = [];
  $("runBtn").disabled = true;
  $("progressPanel").classList.remove("active");
  $("results").classList.remove("active");
  $("queue").textContent = "";
  $("resetBtn").hidden = true;
  updateJobStatus();
}

function updateJobStatus() {
  if (state.jobId) {
    $("jobStatus").textContent = `Job: ${state.jobId.substring(0, 8)}`;
    $("jobStatus").classList.add("active");
  }
}

// ASSISTED LABELING FUNCTIONS
let canvas = null, ctx = null, currentImageBitmap = null;

async function initAssistedView() {
  if (state.currentImage) return;
  try {
    const res = await fetch(`/api/jobs/${state.jobId}/assisted/start`, { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    loadAssistedImage(await res.json());
  } catch (e) {
    alert("Failed: " + e.message);
    switchView("gallery");
  }
}

async function loadAssistedImage(data) {
  state.currentImage = data.image;
  state.predictions = data.predictions || [];
  state.shapes = [];
  state.undoStack = [];
  state.redoStack = [];
  
  $("imageCounter").textContent = `${data.image.index}/${data.image.total}`;
  $("imageName").textContent = data.image.name;
  $("progressFill").style.width = (data.progress.percent || 0) + "%";
  $("progressText").textContent = `${data.progress.labeled}/${data.progress.labeled + data.progress.remaining}`;
  
  const img = new Image();
  img.onload = () => {
    if (!canvas) {
      canvas = $("canvas");
      ctx = canvas.getContext("2d");
      setupCanvasEvents();
    }
    canvas.width = img.width;
    canvas.height = img.height;
    ctx.drawImage(img, 0, 0);
    currentImageBitmap = ctx.getImageData(0, 0, canvas.width, canvas.height);
    redrawCanvas();
    renderPredictionsList();
    updateStats();
  };
  img.src = `/api/jobs/${state.jobId}/original/${data.image.name}`;
}

function setupCanvasEvents() {
  canvas.addEventListener("mousedown", startDraw);
  canvas.addEventListener("mousemove", moveDraw);
  canvas.addEventListener("mouseup", endDraw);
  canvas.addEventListener("click", eraserClick);
}

function startDraw(e) {
  const rect = canvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) / canvas.width;
  const y = (e.clientY - rect.top) / canvas.height;
  if (state.tool !== "eraser") {
    state.isDrawing = true;
    state.drawStart = { x, y };
  }
}

function moveDraw(e) {
  if (!state.isDrawing) return;
  const rect = canvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) / canvas.width;
  const y = (e.clientY - rect.top) / canvas.height;
  redrawCanvas();
  const dx = x - state.drawStart.x;
  const dy = y - state.drawStart.y;
  const w = Math.abs(dx), h = Math.abs(dy);
  const cx = state.drawStart.x + dx / 2, cy = state.drawStart.y + dy / 2;
  ctx.globalAlpha = 0.3;
  ctx.strokeStyle = "#667eea";
  ctx.lineWidth = 2;
  if (state.tool === "circle") {
    ctx.beginPath();
    ctx.arc(cx * canvas.width, cy * canvas.height, Math.min(w, h) / 2 * canvas.width, 0, Math.PI * 2);
    ctx.stroke();
  } else {
    ctx.strokeRect((cx - w / 2) * canvas.width, (cy - h / 2) * canvas.height, w * canvas.width, h * canvas.height);
  }
  ctx.globalAlpha = 1;
}

function endDraw(e) {
  if (!state.isDrawing) return;
  const rect = canvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) / canvas.width;
  const y = (e.clientY - rect.top) / canvas.height;
  const dx = x - state.drawStart.x, dy = y - state.drawStart.y;
  const w = Math.abs(dx), h = Math.abs(dy);
  if (w > 0.02 && h > 0.02) {
    state.undoStack.push(JSON.parse(JSON.stringify(state.shapes)));
    state.shapes.push({ shape: state.tool, cls: 0, cx: state.drawStart.x + dx / 2, cy: state.drawStart.y + dy / 2, w, h });
    updateStats();
  }
  state.isDrawing = false;
  redrawCanvas();
}

function eraserClick(e) {
  if (state.tool !== "eraser") return;
  const rect = canvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) / canvas.width;
  const y = (e.clientY - rect.top) / canvas.height;
  for (let i = state.shapes.length - 1; i >= 0; i--) {
    const s = state.shapes[i];
    if (Math.abs(x - s.cx) < s.w / 2 && Math.abs(y - s.cy) < s.h / 2) {
      state.undoStack.push(JSON.parse(JSON.stringify(state.shapes)));
      state.shapes.splice(i, 1);
      updateStats();
      redrawCanvas();
      return;
    }
  }
}

function redrawCanvas() {
  if (!ctx) return;
  if (currentImageBitmap) ctx.putImageData(currentImageBitmap, 0, 0);
  state.shapes.forEach(s => {
    const isPred = state.predictions.includes(s);
    ctx.strokeStyle = isPred ? "#FF9800" : "#667eea";
    ctx.lineWidth = 2;
    ctx.globalAlpha = isPred ? 0.7 : 1;
    const px = s.cx * canvas.width, py = s.cy * canvas.height;
    const pw = s.w * canvas.width, ph = s.h * canvas.height;
    if (s.shape === "circle") {
      ctx.beginPath();
      ctx.arc(px, py, Math.min(pw, ph) / 2, 0, Math.PI * 2);
      ctx.stroke();
    } else {
      ctx.strokeRect(px - pw / 2, py - ph / 2, pw, ph);
    }
  });
  ctx.globalAlpha = 1;
}

function renderPredictionsList() {
  const list = $("predictionsList");
  if (!state.predictions.length) {
    list.innerHTML = "<div style='text-align:center;padding:20px;color:#999;'>No predictions</div>";
    return;
  }
  list.innerHTML = state.predictions.map((p, i) => `<div class="pred-item" data-idx="${i}">${p.shape} (${Math.round(p.conf * 100)}%)</div>`).join("");
  list.querySelectorAll(".pred-item").forEach(el => {
    el.addEventListener("click", () => {
      const idx = parseInt(el.dataset.idx);
      const pred = state.predictions[idx];
      const sIdx = state.shapes.findIndex(s => s === pred);
      if (sIdx >= 0) state.shapes.splice(sIdx, 1);
      else state.shapes.push(pred);
      updateStats();
      redrawCanvas();
      renderPredictionsList();
    });
  });
}

function updateStats() {
  const circles = state.shapes.filter(s => s.shape === "circle").length;
  const boxes = state.shapes.filter(s => s.shape === "box").length;
  $("circleCount").textContent = circles;
  $("boxCount").textContent = boxes;
  $("submitBtn").disabled = state.shapes.length === 0;
}

function undoAction() {
  if (state.undoStack.length) {
    state.redoStack.push(JSON.parse(JSON.stringify(state.shapes)));
    state.shapes = state.undoStack.pop();
    updateStats();
    redrawCanvas();
  }
}

function redoAction() {
  if (state.redoStack.length) {
    state.undoStack.push(JSON.parse(JSON.stringify(state.shapes)));
    state.shapes = state.redoStack.pop();
    updateStats();
    redrawCanvas();
  }
}

function clearShapes() {
  state.undoStack.push(JSON.parse(JSON.stringify(state.shapes)));
  state.shapes = [];
  updateStats();
  redrawCanvas();
}

function acceptPred() {
  state.shapes = JSON.parse(JSON.stringify(state.predictions));
  updateStats();
  redrawCanvas();
}

function rejectPred() {
  state.shapes = state.shapes.filter(s => !state.predictions.includes(s));
  updateStats();
  redrawCanvas();
}

async function submitLabels() {
  $("submitBtn").disabled = true;
  try {
    const res = await fetch(`/api/jobs/${state.jobId}/assisted/submit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stem: state.currentImage.stem, boxes: state.shapes }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    if (data.completed) {
      alert("All images labeled!");
      await loadResults();
      switchView("gallery");
    } else {
      loadAssistedImage(data);
    }
  } catch (e) {
    alert("Error: " + e.message);
    $("submitBtn").disabled = false;
  }
}

// REVIEW VIEW
function initReviewView() {
  $("reviewView").innerHTML = "<div style='padding:40px;text-align:center;color:#999;'><p>Review mode (coming soon)</p></div>";
}
