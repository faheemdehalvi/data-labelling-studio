const state = {
  jobId: null,
  queued: [],           // File objects waiting to upload
  uploaded: 0,
  results: [],
  filter: "all",
  sort: "name",
};

const $ = (id) => document.getElementById(id);
const API = (path) => `/api/jobs${path}`;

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
  return j;
}

async function uploadQueued() {
  if (!state.queued.length) return;
  if (!state.jobId) await createJob();
  const BATCH = 50; // upload files in chunks so we can show progress
  const total = state.queued.length;
  let sent = 0;
  $("queue").textContent = `Uploading 0 / ${total}…`;
  while (state.queued.length) {
    const chunk = state.queued.splice(0, BATCH);
    const form = new FormData();
    for (const f of chunk) form.append("files", f, f.name);
    const r = await fetch(`/api/jobs/${state.jobId}/upload`, { method: "POST", body: form });
    if (!r.ok) {
      $("queue").textContent = `Upload failed at ${sent}/${total}`;
      return;
    }
    const j = await r.json();
    state.uploaded = j.uploaded;
    sent += chunk.length;
    $("queue").textContent = `Uploaded ${state.uploaded} / ${total}`;
  }
  $("runBtn").disabled = state.uploaded === 0;
  $("resetBtn").hidden = false;
}

function addToQueue(files) {
  const imgs = [...files].filter(f => /\.(jpe?g|png|bmp|webp|tiff?)$/i.test(f.name));
  state.queued.push(...imgs);
  $("queue").textContent = `${state.queued.length} files queued (${imgs.length} added)`;
  uploadQueued();
}

async function pollStatus() {
  const r = await fetch(`/api/jobs/${state.jobId}`);
  const j = await r.json();
  const pct = j.total ? Math.round(100 * j.processed / j.total) : 0;
  $("bar").style.width = pct + "%";
  $("progressText").textContent =
    `${j.status} — ${j.processed}/${j.total} images · ${j.detections} apples detected`;
  if (j.status === "done") {
    await loadResults();
  } else if (j.status === "error") {
    $("progressText").textContent = "Error: " + j.error;
  } else {
    setTimeout(pollStatus, 800);
  }
}

async function runDetection() {
  $("runBtn").disabled = true;
  $("progressPanel").hidden = false;
  const r = await fetch(`/api/jobs/${state.jobId}/run`, { method: "POST" });
  if (!r.ok) {
    $("progressText").textContent = "Failed to start: " + (await r.text());
    return;
  }
  pollStatus();
}

async function loadResults() {
  const r = await fetch(`/api/jobs/${state.jobId}/images?limit=3500`);
  const j = await r.json();
  state.results = j.items;
  $("results").hidden = false;
  $("resultsCount").textContent = `(${j.total} images)`;
  $("csvLink").href = `/api/jobs/${state.jobId}/download.csv`;
  $("zipLink").href = `/api/jobs/${state.jobId}/download.zip`;
  renderGrid();
}

function renderGrid() {
  let items = state.results.slice();
  if (state.filter === "with") items = items.filter(x => x.n_boxes > 0);
  if (state.filter === "without") items = items.filter(x => x.n_boxes === 0);
  if (state.sort === "name") items.sort((a, b) => a.name.localeCompare(b.name));
  if (state.sort === "boxes_desc") items.sort((a, b) => b.n_boxes - a.n_boxes);
  if (state.sort === "boxes_asc") items.sort((a, b) => a.n_boxes - b.n_boxes);

  const grid = $("grid");
  grid.innerHTML = "";
  for (const it of items) {
    const card = document.createElement("div");
    card.className = "card";
    const src = it.annotated
      ? `/api/jobs/${state.jobId}/annotated/${it.stem}.jpg`
      : `/api/jobs/${state.jobId}/original/${it.name}`;
    card.innerHTML = `
      <img class="thumb" loading="lazy" src="${src}" alt="${it.name}">
      <div class="caption">
        <span class="name" title="${it.name}">${it.name}</span>
        <span class="badge ${it.n_boxes === 0 ? 'zero' : ''}">${it.n_boxes}</span>
      </div>`;
    card.addEventListener("click", () => openModal(it));
    grid.appendChild(card);
  }
}

function openModal(it) {
  $("modal").hidden = false;
  $("modalName").textContent = it.name;
  $("modalBoxes").textContent = `${it.n_boxes} detections`;
  $("toggleOverlay").checked = true;
  $("modalImg").src = `/api/jobs/${state.jobId}/annotated/${it.stem}.jpg`;
  $("toggleOverlay").onchange = (e) => {
    $("modalImg").src = e.target.checked
      ? `/api/jobs/${state.jobId}/annotated/${it.stem}.jpg`
      : `/api/jobs/${state.jobId}/original/${it.name}`;
  };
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

// --- wiring ------------------------------------------------------------
const drop = $("drop");
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => {
  const files = [];
  // handle folder drops via DataTransferItemList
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
$("closeModal").addEventListener("click", () => { $("modal").hidden = true; });
$("modal").addEventListener("click", e => { if (e.target.id === "modal") $("modal").hidden = true; });
