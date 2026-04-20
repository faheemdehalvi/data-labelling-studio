/* ----------------------------------------------------------------------
   Apple Bounding-Box Labeler — gallery + review editor
   ---------------------------------------------------------------------- */

const state = {
  jobId: null,
  queued: [],
  uploaded: 0,
  results: [],         // [{name, stem, n_boxes, annotated, reviewed}]
  filter: "all",
  sort: "name",
  view: "gallery",     // "gallery" | "review"
  reviewIdx: 0,
  boxes: [],           // current editor boxes in normalized coords
  selected: -1,
  dirty: false,
  imgSize: { w: 0, h: 0 },
};

const $ = (id) => document.getElementById(id);

/* ---------------- Upload + job lifecycle ---------------- */

async function createJob() {
  const conf = parseFloat($("conf").value);
  const iou = parseFloat($("iou").value);
  const r = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conf, iou }),
  });
  if (!r.ok) throw new Error("failed to create job");
  const j = await r.json();
  state.jobId = j.id;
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
    for (const f of chunk) form.append("files", f, f.name);
    const r = await fetch(`/api/jobs/${state.jobId}/upload`, { method: "POST", body: form });
    if (!r.ok) { $("queue").textContent = `Upload failed at ${state.uploaded}/${total}`; return; }
    const j = await r.json();
    state.uploaded = j.uploaded;
    $("queue").textContent = `Uploaded ${state.uploaded} / ${total}`;
  }
  $("runBtn").disabled = state.uploaded === 0;
  $("resetBtn").hidden = false;
}

function addToQueue(files) {
  const imgs = [...files].filter(f => /\.(jpe?g|png|bmp|webp|tiff?)$/i.test(f.name));
  state.queued.push(...imgs);
  $("queue").textContent = `${state.queued.length} in queue…`;
  uploadQueued();
}

async function pollStatus() {
  const r = await fetch(`/api/jobs/${state.jobId}`);
  const j = await r.json();
  const pct = j.total ? Math.round(100 * j.processed / j.total) : 0;
  $("bar").style.width = pct + "%";
  $("progressText").textContent =
    `${j.status} — ${j.processed}/${j.total} images · ${j.detections} apples detected`;
  if (j.status === "done") await loadResults();
  else if (j.status === "error") $("progressText").textContent = "Error: " + j.error;
  else setTimeout(pollStatus, 800);
}

async function runDetection() {
  $("runBtn").disabled = true;
  $("progressPanel").hidden = false;
  const r = await fetch(`/api/jobs/${state.jobId}/run`, { method: "POST" });
  if (!r.ok) { $("progressText").textContent = "Failed to start: " + (await r.text()); return; }
  pollStatus();
}

async function loadResults() {
  const r = await fetch(`/api/jobs/${state.jobId}/images?limit=3500`);
  const j = await r.json();
  state.results = j.items;
  $("results").hidden = false;
  $("resultsCount").textContent = `(${j.total} images)`;
  updateReviewedCount();
  $("csvLink").href = `/api/jobs/${state.jobId}/download.csv`;
  $("zipLink").href = `/api/jobs/${state.jobId}/download.zip`;
  $("finalLink").href = `/api/jobs/${state.jobId}/final.zip`;
  renderGrid();
}

function updateReviewedCount() {
  const n = state.results.filter(x => x.reviewed).length;
  $("reviewedCount").textContent = `— ${n} reviewed`;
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
  for (const it of items) {
    const card = document.createElement("div");
    card.className = "card" + (it.reviewed ? " reviewed" : "");
    const src = it.annotated
      ? `/api/jobs/${state.jobId}/annotated/${it.stem}.jpg?t=${Date.now()}`
      : `/api/jobs/${state.jobId}/original/${it.name}`;
    card.innerHTML = `
      ${it.reviewed ? '<div class="review-flag">✓</div>' : ''}
      <img class="thumb" loading="lazy" src="${src}" alt="${it.name}">
      <div class="caption">
        <span class="name" title="${it.name}">${it.name}</span>
        <span class="badge ${it.n_boxes === 0 ? 'zero' : ''}">${it.n_boxes}</span>
      </div>`;
    card.addEventListener("click", () => openReview(it.stem));
    grid.appendChild(card);
  }
}

function reset() {
  state.jobId = null; state.queued = []; state.uploaded = 0; state.results = [];
  $("runBtn").disabled = true;
  $("progressPanel").hidden = true;
  $("results").hidden = true;
  $("queue").textContent = "";
  $("resetBtn").hidden = true;
  $("bar").style.width = "0%";
}

/* ---------------- Review editor ---------------- */

function switchView(v) {
  state.view = v;
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.view === v));
  $("galleryView").hidden = v !== "gallery";
  $("reviewView").hidden = v !== "review";
}

async function openReview(stem) {
  const idx = state.results.findIndex(x => x.stem === stem);
  if (idx < 0) return;
  state.reviewIdx = idx;
  switchView("review");
  await loadReviewImage();
}

async function loadReviewImage() {
  const item = state.results[state.reviewIdx];
  if (!item) return;
  $("reviewName").textContent = item.name;
  $("reviewPos").textContent = `${state.reviewIdx + 1} / ${state.results.length}`;
  $("reviewStatus").textContent = item.reviewed ? "reviewed" : "unreviewed";
  $("reviewStatus").className = "badge " + (item.reviewed ? "ok" : "");
  setSaveStatus("");

  // load original image + boxes
  const img = $("reviewImg");
  const loader = new Promise((res, rej) => { img.onload = res; img.onerror = rej; });
  img.src = `/api/jobs/${state.jobId}/original/${item.name}`;
  const [, bx] = await Promise.all([loader, fetch(`/api/jobs/${state.jobId}/boxes/${item.stem}`).then(r => r.json())]);
  state.boxes = bx.boxes.map(b => ({ ...b }));
  state.selected = -1;
  state.dirty = false;
  resizeCanvas();
  drawBoxes();
}

function resizeCanvas() {
  const img = $("reviewImg");
  const canvas = $("reviewCanvas");
  const r = img.getBoundingClientRect();
  canvas.width = r.width;
  canvas.height = r.height;
  canvas.style.width = r.width + "px";
  canvas.style.height = r.height + "px";
  state.imgSize = { w: r.width, h: r.height };
}
window.addEventListener("resize", () => { if (state.view === "review") { resizeCanvas(); drawBoxes(); } });

function boxToPx(b) {
  const { w, h } = state.imgSize;
  return {
    x: (b.cx - b.w / 2) * w,
    y: (b.cy - b.h / 2) * h,
    width: b.w * w,
    height: b.h * h,
  };
}

function drawBoxes() {
  const c = $("reviewCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  state.boxes.forEach((b, i) => {
    const { x, y, width, height } = boxToPx(b);
    const isSel = i === state.selected;
    ctx.lineWidth = isSel ? 3 : 2;
    ctx.strokeStyle = isSel ? "#2d9c5a" : "#e34b3a";
    ctx.fillStyle = isSel ? "rgba(45,156,90,0.15)" : "rgba(227,75,58,0.08)";
    ctx.fillRect(x, y, width, height);
    ctx.strokeRect(x, y, width, height);
    if (isSel) {
      // corner handles
      ctx.fillStyle = "#2d9c5a";
      [[x, y], [x + width, y], [x, y + height], [x + width, y + height]].forEach(([hx, hy]) => {
        ctx.fillRect(hx - 4, hy - 4, 8, 8);
      });
    }
  });
  $("boxCount").textContent = `${state.boxes.length} boxes`;
}

/* ---- mouse interaction ---- */
const drag = { mode: null, start: null, orig: null, boxIdx: -1, corner: null };

function pxToNorm(x, y) {
  const { w, h } = state.imgSize;
  return { x: Math.max(0, Math.min(1, x / w)), y: Math.max(0, Math.min(1, y / h)) };
}

function hitTest(px, py) {
  // corners first (for currently-selected), then body (topmost)
  if (state.selected >= 0) {
    const b = state.boxes[state.selected];
    const { x, y, width, height } = boxToPx(b);
    const corners = [
      { c: "nw", cx: x, cy: y },
      { c: "ne", cx: x + width, cy: y },
      { c: "sw", cx: x, cy: y + height },
      { c: "se", cx: x + width, cy: y + height },
    ];
    for (const c of corners) {
      if (Math.abs(px - c.cx) <= 6 && Math.abs(py - c.cy) <= 6) {
        return { type: "corner", idx: state.selected, corner: c.c };
      }
    }
  }
  for (let i = state.boxes.length - 1; i >= 0; i--) {
    const { x, y, width, height } = boxToPx(state.boxes[i]);
    if (px >= x && px <= x + width && py >= y && py <= y + height) {
      return { type: "body", idx: i };
    }
  }
  return { type: "empty" };
}

function setupCanvas() {
  const c = $("reviewCanvas");

  c.addEventListener("mousedown", (e) => {
    const rect = c.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const hit = hitTest(px, py);
    if (hit.type === "corner") {
      drag.mode = "resize";
      drag.corner = hit.corner;
      drag.boxIdx = hit.idx;
      drag.orig = { ...state.boxes[hit.idx] };
      state.selected = hit.idx;
    } else if (hit.type === "body") {
      state.selected = hit.idx;
      drag.mode = "move";
      drag.boxIdx = hit.idx;
      drag.orig = { ...state.boxes[hit.idx] };
      drag.start = pxToNorm(px, py);
    } else {
      // draw new box
      state.selected = -1;
      drag.mode = "draw";
      drag.start = pxToNorm(px, py);
      state.boxes.push({ cls: 0, cx: drag.start.x, cy: drag.start.y, w: 0, h: 0, conf: null });
      drag.boxIdx = state.boxes.length - 1;
    }
    drawBoxes();
  });

  window.addEventListener("mousemove", (e) => {
    if (!drag.mode) return;
    const rect = c.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const n = pxToNorm(px, py);

    if (drag.mode === "draw") {
      const b = state.boxes[drag.boxIdx];
      const x1 = Math.min(drag.start.x, n.x), y1 = Math.min(drag.start.y, n.y);
      const x2 = Math.max(drag.start.x, n.x), y2 = Math.max(drag.start.y, n.y);
      b.cx = (x1 + x2) / 2; b.cy = (y1 + y2) / 2;
      b.w = x2 - x1; b.h = y2 - y1;
    } else if (drag.mode === "move") {
      const b = state.boxes[drag.boxIdx];
      b.cx = Math.max(b.w / 2, Math.min(1 - b.w / 2, drag.orig.cx + (n.x - drag.start.x)));
      b.cy = Math.max(b.h / 2, Math.min(1 - b.h / 2, drag.orig.cy + (n.y - drag.start.y)));
    } else if (drag.mode === "resize") {
      const b = state.boxes[drag.boxIdx];
      const o = drag.orig;
      let x1 = o.cx - o.w / 2, y1 = o.cy - o.h / 2;
      let x2 = o.cx + o.w / 2, y2 = o.cy + o.h / 2;
      if (drag.corner.includes("n")) y1 = n.y;
      if (drag.corner.includes("s")) y2 = n.y;
      if (drag.corner.includes("w")) x1 = n.x;
      if (drag.corner.includes("e")) x2 = n.x;
      [x1, x2] = [Math.min(x1, x2), Math.max(x1, x2)];
      [y1, y2] = [Math.min(y1, y2), Math.max(y1, y2)];
      b.cx = (x1 + x2) / 2; b.cy = (y1 + y2) / 2;
      b.w = Math.max(0.005, x2 - x1); b.h = Math.max(0.005, y2 - y1);
    }
    drawBoxes();
  });

  window.addEventListener("mouseup", () => {
    if (drag.mode === "draw") {
      const b = state.boxes[drag.boxIdx];
      if (b.w < 0.01 || b.h < 0.01) {
        state.boxes.splice(drag.boxIdx, 1);
      } else {
        state.selected = drag.boxIdx;
        markDirty();
      }
    } else if (drag.mode === "move" || drag.mode === "resize") {
      markDirty();
    }
    drag.mode = null; drag.start = null; drag.orig = null; drag.boxIdx = -1; drag.corner = null;
    drawBoxes();
  });
}

function markDirty() {
  state.dirty = true;
  setSaveStatus("unsaved", "dirty");
}

function setSaveStatus(text, cls = "") {
  const el = $("saveStatus");
  el.textContent = text;
  el.className = cls;
}

/* ---- save / approve / navigate ---- */

async function saveBoxes() {
  const stem = state.results[state.reviewIdx].stem;
  const r = await fetch(`/api/jobs/${state.jobId}/boxes/${stem}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ boxes: state.boxes }),
  });
  if (!r.ok) { setSaveStatus("save failed", "dirty"); return false; }
  state.dirty = false;
  state.results[state.reviewIdx].n_boxes = state.boxes.length;
  setSaveStatus("saved", "ok");
  return true;
}

async function approve() {
  if (state.dirty) await saveBoxes();
  const stem = state.results[state.reviewIdx].stem;
  const r = await fetch(`/api/jobs/${state.jobId}/review/${stem}`, { method: "POST" });
  if (!r.ok) return;
  state.results[state.reviewIdx].reviewed = true;
  $("reviewStatus").textContent = "reviewed";
  $("reviewStatus").className = "badge ok";
  updateReviewedCount();
  await navigate(1);
}

async function navigate(delta) {
  if (state.dirty) {
    if (!confirm("Discard unsaved edits on this image?")) return;
  }
  const n = state.reviewIdx + delta;
  if (n < 0 || n >= state.results.length) return;
  state.reviewIdx = n;
  await loadReviewImage();
}

/* ---------------- Wiring ---------------- */

function wire() {
  const drop = $("drop");
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => {
    const files = [];
    if (e.dataTransfer.items) {
      const entries = [...e.dataTransfer.items].map(i => i.webkitGetAsEntry && i.webkitGetAsEntry());
      const walk = (entry) => new Promise(res => {
        if (!entry) return res();
        if (entry.isFile) entry.file(f => { files.push(f); res(); });
        else if (entry.isDirectory) {
          const reader = entry.createReader();
          const readAll = () => reader.readEntries(async chunk => {
            if (!chunk.length) return res();
            await Promise.all(chunk.map(walk));
            readAll();
          });
          readAll();
        } else res();
      });
      Promise.all(entries.map(walk)).then(() => addToQueue(files));
    } else {
      addToQueue(e.dataTransfer.files);
    }
  });
  $("fileInput").addEventListener("change", e => addToQueue(e.target.files));
  $("folderInput").addEventListener("change", e => addToQueue(e.target.files));
  $("runBtn").addEventListener("click", runDetection);
  $("resetBtn").addEventListener("click", reset);
  $("filter").addEventListener("change", e => { state.filter = e.target.value; renderGrid(); });
  $("sort").addEventListener("change", e => { state.sort = e.target.value; renderGrid(); });
  $("reviewModeBtn").addEventListener("click", () => { if (state.results.length) openReview(state.results[0].stem); });

  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => {
    if (t.dataset.view === "review" && state.results.length) openReview(state.results[state.reviewIdx || 0].stem);
    else if (t.dataset.view === "gallery") { switchView("gallery"); renderGrid(); }
  }));

  $("prevBtn").addEventListener("click", () => navigate(-1));
  $("nextBtn").addEventListener("click", () => navigate(1));
  $("saveBtn").addEventListener("click", saveBoxes);
  $("approveBtn").addEventListener("click", approve);
  $("exitReviewBtn").addEventListener("click", () => { switchView("gallery"); renderGrid(); });

  document.addEventListener("keydown", (e) => {
    if (state.view !== "review") return;
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "Delete" || e.key === "Backspace") {
      if (state.selected >= 0) { state.boxes.splice(state.selected, 1); state.selected = -1; markDirty(); drawBoxes(); e.preventDefault(); }
    } else if (e.key === "ArrowRight" || e.key === "n" || e.key === "N") navigate(1);
    else if (e.key === "ArrowLeft" || e.key === "p" || e.key === "P") navigate(-1);
    else if (e.key === "s" || e.key === "S") saveBoxes();
    else if (e.key === "a" || e.key === "A") approve();
    else if (e.key === "Escape") { state.selected = -1; drawBoxes(); }
  });

  setupCanvas();
}

wire();
