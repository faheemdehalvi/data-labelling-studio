"""FastAPI web app for apple bounding-box labeling + review.

Workflow:
    1. POST /api/jobs                           create empty job
    2. POST /api/jobs/{id}/upload  (multipart)  push images (one or many)
    3. POST /api/jobs/{id}/run                  start inference (background)
    4. GET  /api/jobs/{id}                      poll status + progress
    5. GET  /api/jobs/{id}/images               list results
    6. GET  /api/jobs/{id}/annotated/<name>     serve annotated jpg
    7. GET  /api/jobs/{id}/original/<name>      serve original
    8. GET  /api/jobs/{id}/download.csv         predictions.csv
    9. GET  /api/jobs/{id}/download.zip         labels zip

Static UI is served at /.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

REPO = Path(__file__).resolve().parent.parent
WEIGHTS = REPO / "models" / "apple_yolo11n.pt"
JOBS_ROOT = REPO / "runs" / "webapp"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_IMAGES = 3500  # slightly above the 3000 target

app = FastAPI(title="Apple Bounding-Box Labeler")
_model = None  # lazy load so `--reload` doesn't pay the cost on every reload


def get_model():
    global _model
    if _model is None:
        if not WEIGHTS.exists():
            raise RuntimeError(f"weights not found at {WEIGHTS}")
        from ultralytics import YOLO
        _model = YOLO(str(WEIGHTS))
    return _model


def job_dir(job_id: str) -> Path:
    p = JOBS_ROOT / job_id
    if not p.exists():
        raise HTTPException(404, f"job {job_id} not found")
    return p


def load_meta(job_id: str) -> dict:
    return json.loads((job_dir(job_id) / "meta.json").read_text())


def save_meta(job_id: str, meta: dict) -> None:
    (job_dir(job_id) / "meta.json").write_text(json.dumps(meta, indent=2))


class JobCreate(BaseModel):
    conf: float = 0.25
    iou: float = 0.5


class JobStatus(BaseModel):
    id: str
    status: Literal["created", "uploading", "ready", "running", "done", "error"]
    uploaded: int
    total: int
    processed: int
    detections: int
    conf: float
    iou: float
    error: str | None = None


@app.post("/api/jobs", response_model=JobStatus)
def create_job(cfg: JobCreate) -> JobStatus:
    job_id = uuid.uuid4().hex[:12]
    p = JOBS_ROOT / job_id
    (p / "images").mkdir(parents=True)
    (p / "annotated").mkdir()
    (p / "labels").mkdir()
    meta = {
        "id": job_id,
        "status": "created",
        "uploaded": 0,
        "total": 0,
        "processed": 0,
        "detections": 0,
        "conf": cfg.conf,
        "iou": cfg.iou,
        "error": None,
    }
    (p / "meta.json").write_text(json.dumps(meta, indent=2))
    return JobStatus(**meta)


@app.post("/api/jobs/{job_id}/upload", response_model=JobStatus)
async def upload(job_id: str, files: list[UploadFile] = File(...)) -> JobStatus:
    meta = load_meta(job_id)
    if meta["status"] in {"running", "done"}:
        raise HTTPException(400, f"job is {meta['status']}, cannot add more images")
    meta["status"] = "uploading"
    save_meta(job_id, meta)

    img_dir = job_dir(job_id) / "images"
    added = 0
    for f in files:
        name = Path(f.filename or "").name
        if not name:
            continue
        ext = Path(name).suffix.lower()
        if ext not in IMG_EXTS:
            continue
        if meta["uploaded"] + added >= MAX_IMAGES:
            break
        # de-dupe by stem
        stem, i = Path(name).stem, 0
        dest = img_dir / name
        while dest.exists():
            i += 1
            dest = img_dir / f"{stem}_{i}{ext}"
        with dest.open("wb") as out:
            while chunk := await f.read(1024 * 1024):
                out.write(chunk)
        added += 1

    meta["uploaded"] += added
    meta["total"] = meta["uploaded"]
    meta["status"] = "ready" if meta["uploaded"] > 0 else "created"
    save_meta(job_id, meta)
    return JobStatus(**meta)


def _run_inference(job_id: str) -> None:
    p = job_dir(job_id)
    meta = load_meta(job_id)
    try:
        model = get_model()
        images = sorted(p_ for p_ in (p / "images").iterdir() if p_.suffix.lower() in IMG_EXTS)
        meta["total"] = len(images)
        meta["processed"] = 0
        meta["detections"] = 0
        meta["status"] = "running"
        save_meta(job_id, meta)

        csv_path = p / "predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow(["image", "class", "confidence", "x1", "y1", "x2", "y2"])

            batch = 16
            for i in range(0, len(images), batch):
                chunk = [str(x) for x in images[i : i + batch]]
                results = model.predict(
                    source=chunk,
                    conf=meta["conf"],
                    iou=meta["iou"],
                    imgsz=640,
                    device=0,
                    verbose=False,
                )
                for path_str, r in zip(chunk, results):
                    pth = Path(path_str)
                    lines: list[str] = []
                    n = 0
                    if r.boxes is not None and len(r.boxes) > 0:
                        xyxy = r.boxes.xyxy.cpu().numpy()
                        confs = r.boxes.conf.cpu().numpy()
                        classes = r.boxes.cls.cpu().numpy().astype(int)
                        h, w_ = r.orig_shape
                        for (x1, y1, x2, y2), c, cls in zip(xyxy, confs, classes):
                            w.writerow([pth.name, int(cls), f"{c:.4f}", f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}"])
                            cx = (x1 + x2) / 2 / w_
                            cy = (y1 + y2) / 2 / h
                            bw = (x2 - x1) / w_
                            bh = (y2 - y1) / h
                            lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {c:.4f}")
                        n = len(xyxy)
                    (p / "labels" / f"{pth.stem}.txt").write_text("\n".join(lines))
                    r.save(filename=str(p / "annotated" / f"{pth.stem}.jpg"))
                    meta["processed"] += 1
                    meta["detections"] += n
                # persist progress every batch
                save_meta(job_id, meta)
        meta["status"] = "done"
        save_meta(job_id, meta)
    except Exception as e:  # noqa: BLE001 — surface any failure to the client
        meta["status"] = "error"
        meta["error"] = f"{type(e).__name__}: {e}"
        save_meta(job_id, meta)


@app.post("/api/jobs/{job_id}/run", response_model=JobStatus)
def run(job_id: str, bg: BackgroundTasks) -> JobStatus:
    meta = load_meta(job_id)
    if meta["status"] == "running":
        raise HTTPException(400, "already running")
    if meta["uploaded"] == 0:
        raise HTTPException(400, "upload images first")
    meta["status"] = "running"
    meta["processed"] = 0
    meta["detections"] = 0
    save_meta(job_id, meta)
    bg.add_task(_run_inference, job_id)
    return JobStatus(**meta)


@app.get("/api/jobs/{job_id}", response_model=JobStatus)
def status(job_id: str) -> JobStatus:
    return JobStatus(**load_meta(job_id))


@app.get("/api/jobs/{job_id}/images")
def list_images(job_id: str, limit: int = 500, offset: int = 0) -> dict:
    p = job_dir(job_id)
    lbl_dir = p / "labels"
    ann_dir = p / "annotated"
    items = []
    imgs = sorted(x for x in (p / "images").iterdir() if x.suffix.lower() in IMG_EXTS)
    total = len(imgs)
    for img in imgs[offset : offset + limit]:
        stem = img.stem
        n = 0
        lbl = lbl_dir / f"{stem}.txt"
        if lbl.exists():
            n = sum(1 for line in lbl.read_text().splitlines() if line.strip())
        annotated_exists = (ann_dir / f"{stem}.jpg").exists()
        items.append({
            "name": img.name,
            "stem": stem,
            "n_boxes": n,
            "annotated": annotated_exists,
        })
    return {"total": total, "offset": offset, "limit": limit, "items": items}


@app.get("/api/jobs/{job_id}/annotated/{name}")
def get_annotated(job_id: str, name: str):
    p = job_dir(job_id) / "annotated" / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/jobs/{job_id}/original/{name}")
def get_original(job_id: str, name: str):
    p = job_dir(job_id) / "images" / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/jobs/{job_id}/boxes/{stem}")
def get_boxes(job_id: str, stem: str) -> dict:
    p = job_dir(job_id) / "labels" / f"{stem}.txt"
    if not p.exists():
        return {"boxes": []}
    boxes = []
    for line in p.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls, cx, cy, bw, bh = parts[:5]
        conf = float(parts[5]) if len(parts) >= 6 else None
        boxes.append({
            "cls": int(cls),
            "cx": float(cx), "cy": float(cy),
            "w": float(bw), "h": float(bh),
            "conf": conf,
        })
    return {"boxes": boxes}


@app.get("/api/jobs/{job_id}/download.csv")
def download_csv(job_id: str):
    p = job_dir(job_id) / "predictions.csv"
    if not p.exists():
        raise HTTPException(404, "no predictions yet")
    return FileResponse(p, filename=f"{job_id}_predictions.csv", media_type="text/csv")


@app.get("/api/jobs/{job_id}/download.zip")
def download_labels(job_id: str):
    p = job_dir(job_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for lbl in (p / "labels").glob("*.txt"):
            zf.write(lbl, arcname=f"labels/{lbl.name}")
        csv_path = p / "predictions.csv"
        if csv_path.exists():
            zf.write(csv_path, arcname="predictions.csv")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{job_id}_labels.zip"'},
    )


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    p = job_dir(job_id)
    shutil.rmtree(p)
    return {"deleted": job_id}


app.mount("/", StaticFiles(directory=str(Path(__file__).parent / "static"), html=True), name="static")
