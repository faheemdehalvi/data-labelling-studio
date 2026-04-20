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
  boxes: [],           // current shapes in normalized coords: {shape, cls, cx, cy, w, h, conf}
  selected: -1,
  dirty: false,
  imgSize: { w: 0, h: 0 },
  drawMode: "circle",  // "box" | "circle" (circles give precise size — default)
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
  state.boxes = bx.boxes.map(b => ({ shape: "box", ...b }));
  state.selected = -1;
  state.dirty = false;
  resizeCanvas();
  drawBoxes();
}

function resizeCanvas() {
  const img = $("reviewImg");
  const canvas = $("reviewCanvas");
  const wrap = $("canvasWrap");
  const ir = img.getBoundingClientRect();
  const wr = wrap.getBoundingClientRect();
  canvas.width = ir.width;
  canvas.height = ir.height;
  canvas.style.width = ir.width + "px";
  canvas.style.height = ir.height + "px";
  canvas.style.left = (ir.left - wr.left) + "px";
  canvas.style.top = (ir.top - wr.top) + "px";
  state.imgSize = { w: ir.width, h: ir.height };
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

function confidenceColor(conf) {
  // null/undefined (user-drawn): neutral accent. otherwise bucket by threshold.
  if (conf == null) return { stroke: "#e34b3a", fill: "rgba(227,75,58,0.08)", level: "user" };
  if (conf >= 0.70)  return { stroke: "#2d9c5a", fill: "rgba(45,156,90,0.10)",  level: "high" };
  if (conf >= 0.40)  return { stroke: "#e0a93a", fill: "rgba(224,169,58,0.12)", level: "medium" };
  return                     { stroke: "#e34b3a", fill: "rgba(227,75,58,0.14)", level: "low" };
}

function drawBoxes() {
  const c = $("reviewCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  // sort low→high so low-conf renders first, high on top (== more visible)
  const order = state.boxes
    .map((b, i) => ({ b, i, conf: b.conf == null ? 2 : b.conf }))
    .sort((a, z) => a.conf - z.conf);
  let low = 0, med = 0, high = 0;
  order.forEach(({ b, i }) => {
    const { x, y, width, height } = boxToPx(b);
    const isSel = i === state.selected;
    const col = confidenceColor(b.conf);
    if      (col.level === "high")   high++;
    else if (col.level === "medium") med++;
    else if (col.level === "low")    low++;
    ctx.lineWidth = isSel ? 3 : 2;
    ctx.strokeStyle = isSel ? "#38bdf8" : col.stroke;
    ctx.fillStyle = isSel ? "rgba(56,189,248,0.18)" : col.fill;
    if (b.shape === "circle") {
      const cx = x + width / 2, cy = y + height / 2;
      const r = Math.min(width, height) / 2;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
      if (isSel) {
        ctx.fillStyle = "#2d9c5a";
        // 4 cardinal handles for radius resize
        [[cx + r, cy], [cx - r, cy], [cx, cy + r], [cx, cy - r]].forEach(([hx, hy]) => {
          ctx.fillRect(hx - 4, hy - 4, 8, 8);
        });
      }
    } else {
      ctx.fillRect(x, y, width, height);
      ctx.strokeRect(x, y, width, height);
      if (isSel) {
        ctx.fillStyle = "#2d9c5a";
        [[x, y], [x + width, y], [x, y + height], [x + width, y + height]].forEach(([hx, hy]) => {
          ctx.fillRect(hx - 4, hy - 4, 8, 8);
        });
      }
    }
  });
  const nc = state.boxes.filter(b => b.shape === "circle").length;
  const nb = state.boxes.length - nc;
  const total = state.boxes.length;
  $("boxCount").textContent =
    `${nb} box · ${nc} circle · ${total} total  ` +
    `(H:${high} M:${med} L:${low})`;
}

/* ---- mouse interaction ---- */
const drag = { mode: null, start: null, orig: null, boxIdx: -1, corner: null };

function pxToNorm(x, y) {
  const { w, h } = state.imgSize;
  return { x: Math.max(0, Math.min(1, x / w)), y: Math.max(0, Math.min(1, y / h)) };
}

function hitTest(px, py) {
  // handles on the currently-selected shape first
  if (state.selected >= 0) {
    const b = state.boxes[state.selected];
    const { x, y, width, height } = boxToPx(b);
    if (b.shape === "circle") {
      const cx = x + width / 2, cy = y + height / 2, r = Math.min(width, height) / 2;
      const handles = [
        { c: "e", hx: cx + r, hy: cy },
        { c: "w", hx: cx - r, hy: cy },
        { c: "s", hx: cx, hy: cy + r },
        { c: "n", hx: cx, hy: cy - r },
      ];
      for (const h of handles) {
        if (Math.abs(px - h.hx) <= 6 && Math.abs(py - h.hy) <= 6) {
          return { type: "corner", idx: state.selected, corner: h.c };
        }
      }
    } else {
      const corners = [
        { c: "nw", hx: x, hy: y },
        { c: "ne", hx: x + width, hy: y },
        { c: "sw", hx: x, hy: y + height },
        { c: "se", hx: x + width, hy: y + height },
      ];
      for (const h of corners) {
        if (Math.abs(px - h.hx) <= 6 && Math.abs(py - h.hy) <= 6) {
          return { type: "corner", idx: state.selected, corner: h.c };
        }
      }
    }
  }
  // body test (topmost first)
  for (let i = state.boxes.length - 1; i >= 0; i--) {
    const b = state.boxes[i];
    const { x, y, width, height } = boxToPx(b);
    if (b.shape === "circle") {
      const cx = x + width / 2, cy = y + height / 2, r = Math.min(width, height) / 2;
      if ((px - cx) ** 2 + (py - cy) ** 2 <= r * r) return { type: "body", idx: i };
    } else {
      if (px >= x && px <= x + width && py >= y && py <= y + height) return { type: "body", idx: i };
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
      // draw new shape in the current mode
      state.selected = -1;
      drag.mode = "draw";
      drag.start = pxToNorm(px, py);
      state.boxes.push({
        shape: state.drawMode, cls: 0,
        cx: drag.start.x, cy: drag.start.y, w: 0, h: 0, conf: null,
      });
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

    const b = state.boxes[drag.boxIdx];
    const aspect = state.imgSize.w / state.imgSize.h;  // so circles look round in px

    if (drag.mode === "draw") {
      if (b.shape === "circle") {
        // drag.start is the center; distance → radius (in px-equivalent norm)
        const dx = (n.x - drag.start.x) * state.imgSize.w;
        const dy = (n.y - drag.start.y) * state.imgSize.h;
        const rpx = Math.sqrt(dx * dx + dy * dy);
        b.cx = drag.start.x; b.cy = drag.start.y;
        b.w = (2 * rpx) / state.imgSize.w;
        b.h = (2 * rpx) / state.imgSize.h;
      } else {
        const x1 = Math.min(drag.start.x, n.x), y1 = Math.min(drag.start.y, n.y);
        const x2 = Math.max(drag.start.x, n.x), y2 = Math.max(drag.start.y, n.y);
        b.cx = (x1 + x2) / 2; b.cy = (y1 + y2) / 2;
        b.w = x2 - x1; b.h = y2 - y1;
      }
    } else if (drag.mode === "move") {
      b.cx = Math.max(b.w / 2, Math.min(1 - b.w / 2, drag.orig.cx + (n.x - drag.start.x)));
      b.cy = Math.max(b.h / 2, Math.min(1 - b.h / 2, drag.orig.cy + (n.y - drag.start.y)));
    } else if (drag.mode === "resize") {
      const o = drag.orig;
      if (b.shape === "circle") {
        // radius = distance from center (in px), keeps center fixed
        const dx = (n.x - o.cx) * state.imgSize.w;
        const dy = (n.y - o.cy) * state.imgSize.h;
        const rpx = Math.max(4, Math.sqrt(dx * dx + dy * dy));
        b.w = (2 * rpx) / state.imgSize.w;
        b.h = (2 * rpx) / state.imgSize.h;
      } else {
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

async function propagateLabels() {
  if (state.dirty) {
    if (!(await saveBoxes())) return;
  }
  const stem = state.results[state.reviewIdx].stem;
  if (!state.boxes.length) {
    setSaveStatus("nothing to propagate", "dirty");
    return;
  }
  setSaveStatus("finding similar images…");
  const r = await fetch(`/api/jobs/${state.jobId}/propagate/${stem}?k=5&threshold=0.92`, { method: "POST" });
  if (!r.ok) { setSaveStatus("propagate failed", "dirty"); return; }
  const j = await r.json();
  const applied = j.results.filter(x => x.applied);
  setSaveStatus(`propagated to ${j.n_applied} similar image${j.n_applied === 1 ? "" : "s"}`, "ok");
  const touched = new Set(applied.map(a => a.stem));
  for (const it of state.results) {
    if (touched.has(it.stem)) { it.n_boxes = state.boxes.length; it.annotated = true; }
  }
  updateReviewedCount();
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
  $("reviewModeBtn").addEventListener("click", async () => {
    if (!state.results.length) return;
    // active-learning: start with the highest-priority unreviewed image
    try {
      const r = await fetch(`/api/jobs/${state.jobId}/next-image`);
      if (r.ok) { const j = await r.json(); if (j.stem) { openReview(j.stem); return; } }
    } catch {}
    openReview(state.results[0].stem);
  });

  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => {
    if (t.dataset.view === "review" && state.results.length) openReview(state.results[state.reviewIdx || 0].stem);
    else if (t.dataset.view === "gallery") { switchView("gallery"); renderGrid(); }
  }));

  $("prevBtn").addEventListener("click", () => navigate(-1));
  $("nextBtn").addEventListener("click", () => navigate(1));
  $("saveBtn").addEventListener("click", saveBoxes);
  $("approveBtn").addEventListener("click", approve);
  $("exitReviewBtn").addEventListener("click", () => { switchView("gallery"); renderGrid(); });
  $("propagateBtn").addEventListener("click", propagateLabels);

  document.querySelectorAll(".mode-toggle .mode").forEach(btn => {
    btn.addEventListener("click", () => {
      state.drawMode = btn.dataset.mode;
      document.querySelectorAll(".mode-toggle .mode").forEach(b => b.classList.toggle("active", b === btn));
    });
  });
  $("convertBtn").addEventListener("click", () => {
    if (state.selected < 0) return;
    const b = state.boxes[state.selected];
    b.shape = b.shape === "circle" ? "box" : "circle";
    if (b.shape === "circle") {
      // square the bbox so circle == 2r x 2r
      const r = Math.min(b.w, b.h) / 2;
      b.w = 2 * r; b.h = 2 * r;
    }
    markDirty(); drawBoxes();
  });

  document.addEventListener("keydown", (e) => {
    if (state.view !== "review") return;
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "Delete" || e.key === "Backspace") {
      if (state.selected >= 0) { state.boxes.splice(state.selected, 1); state.selected = -1; markDirty(); drawBoxes(); e.preventDefault(); }
    } else if (e.key === "ArrowRight" || e.key === "n" || e.key === "N") navigate(1);
    else if (e.key === "ArrowLeft" || e.key === "p" || e.key === "P") navigate(-1);
    else if (e.key === "s" || e.key === "S") saveBoxes();
    else if (e.key === "a" || e.key === "A") approve();
    else if (e.key === "b" || e.key === "B") { state.drawMode = "box"; document.querySelectorAll(".mode-toggle .mode").forEach(b => b.classList.toggle("active", b.dataset.mode === "box")); }
    else if (e.key === "c" || e.key === "C") { state.drawMode = "circle"; document.querySelectorAll(".mode-toggle .mode").forEach(b => b.classList.toggle("active", b.dataset.mode === "circle")); }
    else if (e.key === "t" || e.key === "T") { $("convertBtn").click(); }
    else if (e.key === "Escape") { state.selected = -1; drawBoxes(); }
  });

  setupCanvas();
}

wire();
