"""FastAPI web app for apple bounding-box labeling + review + finalize.

Workflow:
    1. POST /api/jobs                           create empty job
    2. POST /api/jobs/{id}/upload  (multipart)  push images (one or many)
    3. POST /api/jobs/{id}/run                  start inference (background)
    4. GET  /api/jobs/{id}                      poll status + progress
    5. GET  /api/jobs/{id}/images               list results (with review flag)
    6. Review loop:
         GET  /api/jobs/{id}/boxes/{stem}            read current boxes
         PUT  /api/jobs/{id}/boxes/{stem}            save edited boxes
         POST /api/jobs/{id}/review/{stem}           mark reviewed
         DELETE /api/jobs/{id}/review/{stem}         unmark
    7. GET  /api/jobs/{id}/annotated/<name>     serve annotated jpg
    8. GET  /api/jobs/{id}/original/<name>      serve original
    9. Export:
         GET /api/jobs/{id}/download.csv         all predictions
         GET /api/jobs/{id}/download.zip         all labels + CSV
         GET /api/jobs/{id}/final.zip            only reviewed images + labels

Static UI is served at /.
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel

REPO = Path(__file__).resolve().parent.parent
# Legacy fallbacks if the registry is empty (fresh clone with no DB yet).
SEG_WEIGHTS = REPO / "models" / "apple_yolo11n_seg.pt"
DET_WEIGHTS = REPO / "models" / "apple_yolo11n.pt"
JOBS_ROOT = REPO / "runs" / "webapp"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_IMAGES = 3500
DEFAULT_SPECIMEN = "apple"

app = FastAPI(title="Bounding-Circle Labeler")

# Initialise the registry DB on import (idempotent) and auto-backfill legacy weights.
from app.registry import backfill_existing, get as registry_get, init_db, latest as registry_latest
from app.routes_registry import router as registry_router
init_db()
backfill_existing()

_model_cache: dict[tuple[str, int | None], object] = {}


def resolve_weights(specimen: str = DEFAULT_SPECIMEN, version: int | None = None) -> Path:
    """Return the weights path for a specimen/version, resolving via registry first."""
    mv = registry_get(specimen, version) if version is not None else registry_latest(specimen)
    if mv is not None:
        p = Path(mv["weights_path"])
        if not p.is_absolute():
            p = REPO / p
        if p.exists():
            return p
    # fallback for a fresh clone with no registry rows yet
    if SEG_WEIGHTS.exists():
        return SEG_WEIGHTS
    if DET_WEIGHTS.exists():
        return DET_WEIGHTS
    raise RuntimeError(f"no weights registered for specimen {specimen!r}")


def get_model(specimen: str = DEFAULT_SPECIMEN, version: int | None = None):
    key = (specimen, version)
    if key not in _model_cache:
        from ultralytics import YOLO
        _model_cache[key] = YOLO(str(resolve_weights(specimen, version)))
    return _model_cache[key]


def job_dir(job_id: str) -> Path:
    p = JOBS_ROOT / job_id
    if not p.exists():
        raise HTTPException(404, f"job {job_id} not found")
    return p


def load_meta(job_id: str) -> dict:
    return json.loads((job_dir(job_id) / "meta.json").read_text())


def save_meta(job_id: str, meta: dict) -> None:
    (job_dir(job_id) / "meta.json").write_text(json.dumps(meta, indent=2))


def load_reviews(job_id: str) -> dict:
    p = job_dir(job_id) / "reviews.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def save_reviews(job_id: str, reviews: dict) -> None:
    (job_dir(job_id) / "reviews.json").write_text(json.dumps(reviews, indent=2))


def image_path_for_stem(p: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        cand = p / "images" / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def shapes_path(p: Path, stem: str) -> Path:
    d = p / "shapes"
    d.mkdir(exist_ok=True)
    return d / f"{stem}.json"


def load_shapes(p: Path, stem: str) -> list[dict]:
    """Return list of shapes for an image. Falls back to deriving box-shapes
    from the YOLO label file when no sidecar has been written yet."""
    sp = shapes_path(p, stem)
    if sp.exists():
        return json.loads(sp.read_text())
    lbl = p / "labels" / f"{stem}.txt"
    out: list[dict] = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, cx, cy, bw, bh = parts[:5]
            conf = float(parts[5]) if len(parts) >= 6 else None
            out.append({
                "shape": "box", "cls": int(cls),
                "cx": float(cx), "cy": float(cy),
                "w": float(bw), "h": float(bh), "conf": conf,
            })
    return out


def redraw_annotated(p: Path, stem: str) -> None:
    """Regenerate annotated jpg from the shapes sidecar (or bbox fallback)."""
    src = image_path_for_stem(p, stem)
    if src is None:
        return
    img = Image.open(src).convert("RGB")
    draw = ImageDraw.Draw(img)
    W, H = img.size
    for s in load_shapes(p, stem):
        cx, cy, w, h = s["cx"] * W, s["cy"] * H, s["w"] * W, s["h"] * H
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if s.get("shape") == "circle":
            r = min(w, h) / 2
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(227, 75, 58), width=3)
        else:
            draw.rectangle([x1, y1, x2, y2], outline=(227, 75, 58), width=3)
    img.save(p / "annotated" / f"{stem}.jpg", quality=85)


# --- models ------------------------------------------------------------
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
    reviewed: int = 0
    conf: float
    iou: float
    error: str | None = None


class Shape(BaseModel):
    shape: Literal["box", "circle"] = "box"
    cls: int = 0
    cx: float
    cy: float
    w: float
    h: float
    conf: float | None = None


class BoxesPayload(BaseModel):
    boxes: list[Shape]


# --- job lifecycle -----------------------------------------------------
@app.post("/api/jobs", response_model=JobStatus)
def create_job(cfg: JobCreate) -> JobStatus:
    job_id = uuid.uuid4().hex[:12]
    p = JOBS_ROOT / job_id
    (p / "images").mkdir(parents=True)
    (p / "annotated").mkdir()
    (p / "labels").mkdir()
    meta = {
        "id": job_id, "status": "created",
        "uploaded": 0, "total": 0, "processed": 0, "detections": 0, "reviewed": 0,
        "conf": cfg.conf, "iou": cfg.iou, "error": None,
    }
    (p / "meta.json").write_text(json.dumps(meta, indent=2))
    save_reviews(job_id, {})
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
        import cv2
        import numpy as np
        import torch
        device = 0 if torch.cuda.is_available() else "cpu"
        model = get_model()
        is_seg = getattr(model, "task", "") == "segment"
        images = sorted(x for x in (p / "images").iterdir() if x.suffix.lower() in IMG_EXTS)
        meta.update({"total": len(images), "processed": 0, "detections": 0, "status": "running"})
        save_meta(job_id, meta)

        csv_path = p / "predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            cw = csv.writer(fp)
            cw.writerow(["image", "class", "confidence", "x1", "y1", "x2", "y2", "cx", "cy", "r"])

            batch = 16
            for i in range(0, len(images), batch):
                chunk = [str(x) for x in images[i : i + batch]]
                results = model.predict(
                    source=chunk, conf=meta["conf"], iou=meta["iou"],
                    imgsz=640, device=device, verbose=False,
                )
                for path_str, r in zip(chunk, results):
                    pth = Path(path_str)
                    lines: list[str] = []
                    shapes: list[dict] = []
                    n = 0
                    if r.boxes is not None and len(r.boxes) > 0:
                        xyxy = r.boxes.xyxy.cpu().numpy()
                        confs = r.boxes.conf.cpu().numpy()
                        classes = r.boxes.cls.cpu().numpy().astype(int)
                        H, W = r.orig_shape
                        polys = r.masks.xy if (is_seg and r.masks is not None) else [None] * len(xyxy)
                        for (x1, y1, x2, y2), c, cls, poly in zip(xyxy, confs, classes, polys):
                            # derive a tight circle: from mask contour if available,
                            # otherwise inscribed in the bbox (fallback).
                            if poly is not None and len(poly) >= 3:
                                (ccx, ccy), radius = cv2.minEnclosingCircle(poly.astype(np.float32))
                                cx_px, cy_px, r_px = float(ccx), float(ccy), float(radius)
                            else:
                                cx_px = (x1 + x2) / 2
                                cy_px = (y1 + y2) / 2
                                r_px = min(x2 - x1, y2 - y1) / 2
                            cx = cx_px / W
                            cy = cy_px / H
                            # store as square bbox of side 2r so YOLO label stays trainable
                            side_w = 2 * r_px / W
                            side_h = 2 * r_px / H
                            shapes.append({
                                "shape": "circle", "cls": int(cls),
                                "cx": cx, "cy": cy, "w": side_w, "h": side_h,
                                "conf": float(c),
                            })
                            lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {side_w:.6f} {side_h:.6f} {c:.4f}")
                            cw.writerow([
                                pth.name, int(cls), f"{c:.4f}",
                                f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                                f"{cx_px:.1f}", f"{cy_px:.1f}", f"{r_px:.1f}",
                            ])
                        n = len(xyxy)
                    (p / "labels" / f"{pth.stem}.txt").write_text("\n".join(lines))
                    shapes_path(p, pth.stem).write_text(json.dumps(shapes, indent=2))
                    redraw_annotated(p, pth.stem)
                    meta["processed"] += 1
                    meta["detections"] += n
                save_meta(job_id, meta)
        meta["status"] = "done"
        save_meta(job_id, meta)
    except Exception as e:  # noqa: BLE001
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
    meta.update({"status": "running", "processed": 0, "detections": 0})
    save_meta(job_id, meta)
    bg.add_task(_run_inference, job_id)
    return JobStatus(**meta)


@app.get("/api/jobs/{job_id}", response_model=JobStatus)
def status(job_id: str) -> JobStatus:
    meta = load_meta(job_id)
    meta["reviewed"] = sum(1 for v in load_reviews(job_id).values() if v)
    return JobStatus(**meta)


# --- listing + serving -------------------------------------------------
@app.get("/api/jobs/{job_id}/images")
def list_images(job_id: str, limit: int = 3500, offset: int = 0) -> dict:
    p = job_dir(job_id)
    lbl_dir = p / "labels"
    ann_dir = p / "annotated"
    reviews = load_reviews(job_id)
    imgs = sorted(x for x in (p / "images").iterdir() if x.suffix.lower() in IMG_EXTS)
    total = len(imgs)
    items = []
    for img in imgs[offset : offset + limit]:
        stem = img.stem
        n = 0
        lbl = lbl_dir / f"{stem}.txt"
        if lbl.exists():
            n = sum(1 for line in lbl.read_text().splitlines() if line.strip())
        items.append({
            "name": img.name, "stem": stem, "n_boxes": n,
            "annotated": (ann_dir / f"{stem}.jpg").exists(),
            "reviewed": bool(reviews.get(stem, False)),
        })
    return {"total": total, "offset": offset, "limit": limit, "items": items}


@app.get("/api/jobs/{job_id}/priority")
def job_priority(job_id: str, limit: int = 50) -> dict:
    """Active-learning ranking: unreviewed images sorted by review priority."""
    from app.active_learning import rank_images
    p = job_dir(job_id)
    reviews = load_reviews(job_id)
    imgs = sorted(x for x in (p / "images").iterdir() if x.suffix.lower() in IMG_EXTS)
    items = [{"name": img.name, "stem": img.stem,
              "reviewed": bool(reviews.get(img.stem, False))} for img in imgs]
    ranked = rank_images(items, lambda stem: load_shapes(p, stem))
    return {"total": len(ranked), "items": ranked[:limit]}


@app.get("/api/jobs/{job_id}/next-image")
def job_next_image(job_id: str) -> dict:
    """Highest-priority unreviewed image (or 404 if none remain)."""
    from app.active_learning import next_image
    p = job_dir(job_id)
    reviews = load_reviews(job_id)
    imgs = sorted(x for x in (p / "images").iterdir() if x.suffix.lower() in IMG_EXTS)
    items = [{"name": img.name, "stem": img.stem,
              "reviewed": bool(reviews.get(img.stem, False))} for img in imgs]
    nxt = next_image(items, lambda stem: load_shapes(p, stem))
    if nxt is None:
        raise HTTPException(404, "all images reviewed")
    return nxt


@app.get("/api/jobs/{job_id}/annotated/{name}")
def get_annotated(job_id: str, name: str):
    p = job_dir(job_id) / "annotated" / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "no-cache"})


@app.get("/api/jobs/{job_id}/original/{name}")
def get_original(job_id: str, name: str):
    p = job_dir(job_id) / "images" / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


# --- review / edit -----------------------------------------------------
@app.get("/api/jobs/{job_id}/boxes/{stem}")
def get_boxes(job_id: str, stem: str) -> dict:
    p = job_dir(job_id)
    reviews = load_reviews(job_id)
    return {"stem": stem, "boxes": load_shapes(p, stem), "reviewed": bool(reviews.get(stem, False))}


@app.put("/api/jobs/{job_id}/boxes/{stem}")
def save_boxes(job_id: str, stem: str, payload: BoxesPayload) -> dict:
    p = job_dir(job_id)
    if image_path_for_stem(p, stem) is None:
        raise HTTPException(404, f"image {stem} not found")
    n_before = len(load_shapes(p, stem))
    shapes: list[dict] = []
    lines: list[str] = []
    for b in payload.boxes:
        cx = max(0.0, min(1.0, b.cx))
        cy = max(0.0, min(1.0, b.cy))
        w = max(0.001, min(1.0, b.w))
        h = max(0.001, min(1.0, b.h))
        # circles are square by construction, so their bbox (== w == h == 2r)
        # still represents them exactly — keeps YOLO label file trainable.
        if b.shape == "circle":
            r = min(w, h) / 2
            w = h = 2 * r
        shapes.append({
            "shape": b.shape, "cls": b.cls,
            "cx": cx, "cy": cy, "w": w, "h": h, "conf": b.conf,
        })
        if b.conf is not None:
            lines.append(f"{b.cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {b.conf:.4f}")
        else:
            lines.append(f"{b.cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    (p / "labels" / f"{stem}.txt").write_text("\n".join(lines))
    shapes_path(p, stem).write_text(json.dumps(shapes, indent=2))
    redraw_annotated(p, stem)
    from app.metrics import append_event
    append_event(p, "review", {
        "stem": stem, "n_shapes_before": n_before, "n_shapes_after": len(shapes),
        "n_circles": sum(1 for s in shapes if s["shape"] == "circle"),
    })
    return {"stem": stem, "n_boxes": len(lines), "n_circles": sum(1 for s in shapes if s["shape"] == "circle")}


@app.post("/api/jobs/{job_id}/review/{stem}")
def mark_reviewed(job_id: str, stem: str, bg: BackgroundTasks) -> dict:
    reviews = load_reviews(job_id)
    reviews[stem] = True
    save_reviews(job_id, reviews)

    # Auto-trigger an incremental fine-tune when we cross a threshold.
    meta = load_meta(job_id)
    last = meta.get("last_incremental_at", 0)
    from app.incremental_trainer import INCREMENTAL_EVERY_N, should_trigger
    reviewed_count = sum(1 for v in reviews.values() if v)
    triggered = False
    if should_trigger(reviews, last_threshold=last, every_n=INCREMENTAL_EVERY_N):
        specimen = meta.get("specimen", DEFAULT_SPECIMEN)
        meta["last_incremental_at"] = reviewed_count
        save_meta(job_id, meta)
        bg.add_task(_run_incremental, job_id, specimen)
        triggered = True
    return {"stem": stem, "reviewed": True, "reviewed_count": reviewed_count,
            "incremental_triggered": triggered}


def _run_incremental(job_id: str, specimen: str) -> None:
    from app.incremental_trainer import update_model
    p = job_dir(job_id)
    reviews = load_reviews(job_id)
    meta = load_meta(job_id)
    try:
        result = update_model(job_id, p, reviews, specimen=specimen)
        meta["last_incremental_result"] = result
        _model_cache.clear()
        from app.metrics import append_event
        if result.get("registered"):
            append_event(p, "incremental", {
                "specimen": specimen,
                "from_v": result.get("parent_version"),
                "to_v": result.get("version"),
                "box_mAP50": result.get("metrics", {}).get("box_mAP50"),
                "mask_mAP50": result.get("metrics", {}).get("mask_mAP50"),
            })
    except Exception as e:  # noqa: BLE001
        meta["last_incremental_result"] = {"registered": False, "error": str(e)}
    save_meta(job_id, meta)


@app.delete("/api/jobs/{job_id}/review/{stem}")
def unmark_reviewed(job_id: str, stem: str) -> dict:
    reviews = load_reviews(job_id)
    reviews.pop(stem, None)
    save_reviews(job_id, reviews)
    return {"stem": stem, "reviewed": False}


@app.post("/api/jobs/{job_id}/incremental")
def incremental_trigger(job_id: str, bg: BackgroundTasks) -> dict:
    """Manually kick an incremental fine-tune on the current reviewed set."""
    meta = load_meta(job_id)
    specimen = meta.get("specimen", DEFAULT_SPECIMEN)
    bg.add_task(_run_incremental, job_id, specimen)
    meta["last_incremental_result"] = {"status": "running"}
    save_meta(job_id, meta)
    return {"specimen": specimen, "status": "queued"}


@app.get("/api/jobs/{job_id}/incremental")
def incremental_status(job_id: str) -> dict:
    meta = load_meta(job_id)
    return meta.get("last_incremental_result") or {"status": "idle"}


@app.get("/api/jobs/{job_id}/similar/{stem}")
def job_similar(job_id: str, stem: str, k: int = 8) -> dict:
    """CLIP-based k-nearest images. First call per job embeds all images (slow)."""
    from app.similarity import similar
    p = job_dir(job_id)
    return {"stem": stem, "k": k, "items": similar(p, stem, k=k)}


@app.post("/api/jobs/{job_id}/propagate/{stem}")
def job_propagate(job_id: str, stem: str, k: int = 5, threshold: float = 0.92) -> dict:
    """Copy this image's shapes onto the k most similar *unreviewed* images."""
    from app.similarity import propagate
    from app.metrics import append_event
    p = job_dir(job_id)
    if image_path_for_stem(p, stem) is None:
        raise HTTPException(404, f"image {stem} not found")
    shapes = load_shapes(p, stem)
    if not shapes:
        raise HTTPException(400, "source image has no shapes to propagate")
    reviews = load_reviews(job_id)
    results = propagate(p, stem, shapes, reviews, k=k, threshold=threshold)
    for r in results:
        if r["applied"]:
            redraw_annotated(p, r["stem"])
    n_applied = sum(1 for r in results if r["applied"])
    append_event(p, "propagate", {
        "source": stem, "k": k, "threshold": threshold,
        "n_applied": n_applied, "n_shapes": len(shapes),
        "targets": [{"stem": r["stem"], "score": r["score"], "applied": r["applied"]} for r in results],
    })
    return {"source": stem, "n_applied": n_applied, "results": results}


@app.get("/api/jobs/{job_id}/metrics")
def job_metrics(job_id: str) -> dict:
    """Dashboard data: per-job labeling speed, correction rate, model history."""
    from app.metrics import read_events, summarise
    p = job_dir(job_id)
    meta = load_meta(job_id)
    reviews = load_reviews(job_id)
    reviewed = sum(1 for v in reviews.values() if v)
    events = read_events(p)
    summary = summarise(events, reviewed=reviewed, total=meta.get("total", 0))
    summary["job_id"] = job_id
    summary["specimen"] = meta.get("specimen", DEFAULT_SPECIMEN)
    return summary


# --- downloads ---------------------------------------------------------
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
        buf, media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{job_id}_labels.zip"'},
    )


@app.get("/api/jobs/{job_id}/final.zip")
def download_final(job_id: str):
    """Only the images the user has marked 'reviewed', with their curated labels.
    Ships a YOLO-ready bundle (images/ + labels/ + classes.txt)."""
    p = job_dir(job_id)
    reviews = load_reviews(job_id)
    approved = [stem for stem, ok in reviews.items() if ok]
    if not approved:
        raise HTTPException(400, "no images reviewed yet")
    buf = io.BytesIO()
    circles_csv = io.StringIO()
    circ_w = csv.writer(circles_csv)
    circ_w.writerow(["image", "class", "cx_norm", "cy_norm", "r_norm", "cx_px", "cy_px", "r_px", "img_w", "img_h"])
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("classes.txt", "apple\n")
        zf.writestr("README.txt",
                    f"Curated export from job {job_id}\n"
                    f"{len(approved)} reviewed images.\n"
                    f"- labels/   YOLO-format bounding boxes (trainable directly)\n"
                    f"- shapes/   full shape JSON per image (box | circle)\n"
                    f"- circles.csv   all circle annotations in pixel + normalized coords\n")
        for stem in approved:
            img_p = image_path_for_stem(p, stem)
            lbl = p / "labels" / f"{stem}.txt"
            if img_p is None or not lbl.exists():
                continue
            zf.write(img_p, arcname=f"images/{img_p.name}")
            cleaned = []
            for line in lbl.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cleaned.append(" ".join(parts[:5]))
            zf.writestr(f"labels/{stem}.txt", "\n".join(cleaned))
            shapes = load_shapes(p, stem)
            zf.writestr(f"shapes/{stem}.json", json.dumps(shapes, indent=2))
            # circle rows (pixel coords need image dimensions)
            if any(s.get("shape") == "circle" for s in shapes):
                with Image.open(img_p) as im:
                    W, H = im.size
                for s in shapes:
                    if s.get("shape") != "circle":
                        continue
                    r_norm = min(s["w"], s["h"]) / 2
                    circ_w.writerow([
                        img_p.name, s["cls"],
                        f"{s['cx']:.6f}", f"{s['cy']:.6f}", f"{r_norm:.6f}",
                        f"{s['cx'] * W:.1f}", f"{s['cy'] * H:.1f}",
                        f"{r_norm * min(W, H):.1f}", W, H,
                    ])
        zf.writestr("circles.csv", circles_csv.getvalue())
    buf.seek(0)
    return StreamingResponse(
        buf, media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{job_id}_final.zip"'},
    )


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    p = job_dir(job_id)
    shutil.rmtree(p)
    return {"deleted": job_id}


# --- assisted labeling (sequential + active learning) ---------------
class AssistedSubmit(BaseModel):
    stem: str
    boxes: list[Shape]


@app.post("/api/jobs/{job_id}/assisted/start")
def assisted_start(job_id: str) -> dict:
    """Initialize sequential labeling session. Returns first image."""
    meta = load_meta(job_id)
    if meta["status"] != "done":
        raise HTTPException(400, "job must be done with initial detection first")
    
    p = job_dir(job_id)
    reviews = load_reviews(job_id)
    
    # Create assisted session metadata
    session_meta = {
        "session_id": uuid.uuid4().hex[:12],
        "mode": "assisted",
        "created_at": str(Path(__file__).resolve()),
        "max_images": 100,
        "labeled_count": 0,
        "last_model_update": 0,
        "learning_threshold": 10,  # retrain every N labeled images
    }
    (p / "assisted_session.json").write_text(json.dumps(session_meta, indent=2))
    
    # Get first unlabeled image
    imgs = sorted(x for x in (p / "images").iterdir() if x.suffix.lower() in IMG_EXTS)
    unreviewed = [img for img in imgs if img.stem not in reviews or not reviews[img.stem]]
    
    if not unreviewed:
        raise HTTPException(400, "all images already labeled")
    
    first_img = unreviewed[0]
    shapes = load_shapes(p, first_img.stem)
    
    return {
        "session_id": session_meta["session_id"],
        "image": {
            "stem": first_img.stem,
            "name": first_img.name,
            "index": 1,
            "total": min(len(unreviewed), 100),
        },
        "predictions": shapes,  # initial model predictions (user confirms/edits)
        "progress": {
            "labeled": 0,
            "remaining": min(len(unreviewed) - 1, 99),
            "percent": 0,
        }
    }


@app.post("/api/jobs/{job_id}/assisted/submit")
def assisted_submit(job_id: str, payload: AssistedSubmit) -> dict:
    """User labels image → save → return next image with predictions."""
    stem = payload.stem
    boxes = payload.boxes
    
    meta = load_meta(job_id)
    p = job_dir(job_id)
    reviews = load_reviews(job_id)
    
    # Save user's labels
    boxes_payload = BoxesPayload(boxes=boxes)
    save_boxes(job_id, stem, boxes_payload)
    
    # Mark as reviewed
    reviews[stem] = True
    save_reviews(job_id, reviews)
    
    # Update session
    session_file = p / "assisted_session.json"
    if session_file.exists():
        session = json.loads(session_file.read_text())
        session["labeled_count"] += 1
        session_file.write_text(json.dumps(session, indent=2))
    
    # Get all unreviewed images
    imgs = sorted(x for x in (p / "images").iterdir() if x.suffix.lower() in IMG_EXTS)
    unreviewed = [img for img in imgs if img.stem not in reviews or not reviews[img.stem]]
    
    labeled_so_far = sum(1 for v in reviews.values() if v)
    
    # Optionally retrain model (every N images)
    if labeled_so_far % 10 == 0 and labeled_so_far > 0:
        from app.incremental_trainer import update_model
        try:
            update_model(job_id, p, reviews, specimen=meta.get("specimen", DEFAULT_SPECIMEN))
            _model_cache.clear()
        except Exception:
            pass  # training error doesn't block labeling
    
    if not unreviewed:
        return {
            "completed": True,
            "message": f"All {labeled_so_far} images labeled!",
            "progress": {
                "labeled": labeled_so_far,
                "remaining": 0,
                "percent": 100,
            }
        }
    
    # Get next image
    next_img = unreviewed[0]
    # Use fresh model if available
    model = get_model(meta.get("specimen", DEFAULT_SPECIMEN))
    
    # Predict boxes for next image
    img_path = image_path_for_stem(p, next_img.stem)
    if img_path:
        try:
            import cv2
            import torch
            device = 0 if torch.cuda.is_available() else "cpu"
            result = model.predict(source=str(img_path), conf=meta["conf"], iou=meta["iou"],
                                   imgsz=640, device=device, verbose=False)[0]
            
            is_seg = getattr(model, "task", "") == "segment"
            predictions = []
            if result.boxes is not None and len(result.boxes) > 0:
                xyxy = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                H, W = result.orig_shape
                polys = result.masks.xy if (is_seg and result.masks is not None) else [None] * len(xyxy)
                
                for (x1, y1, x2, y2), c, cls, poly in zip(xyxy, confs, classes, polys):
                    if poly is not None and len(poly) >= 3:
                        (ccx, ccy), radius = cv2.minEnclosingCircle(poly.astype(np.float32))
                        cx_px, cy_px, r_px = float(ccx), float(ccy), float(radius)
                    else:
                        cx_px = (x1 + x2) / 2
                        cy_px = (y1 + y2) / 2
                        r_px = min(x2 - x1, y2 - y1) / 2
                    
                    predictions.append({
                        "shape": "circle",
                        "cls": int(cls),
                        "cx": cx_px / W,
                        "cy": cy_px / H,
                        "w": 2 * r_px / W,
                        "h": 2 * r_px / H,
                        "conf": float(c),
                    })
        except Exception:
            predictions = []  # fallback to empty
    else:
        predictions = []
    
    return {
        "completed": False,
        "image": {
            "stem": next_img.stem,
            "name": next_img.name,
            "index": labeled_so_far + 1,
            "total": min(len(imgs), 100),
        },
        "predictions": predictions,
        "progress": {
            "labeled": labeled_so_far,
            "remaining": len(unreviewed) - 1,
            "percent": min(100, int(100 * labeled_so_far / 100)),
        }
    }


@app.get("/api/jobs/{job_id}/assisted/status")
def assisted_status(job_id: str) -> dict:
    """Get current session status."""
    p = job_dir(job_id)
    session_file = p / "assisted_session.json"
    
    if not session_file.exists():
        raise HTTPException(404, "no assisted session")
    
    session = json.loads(session_file.read_text())
    reviews = load_reviews(job_id)
    imgs = sorted(x for x in (p / "images").iterdir() if x.suffix.lower() in IMG_EXTS)
    
    labeled = sum(1 for v in reviews.values() if v)
    unreviewed = [img for img in imgs if img.stem not in reviews or not reviews[img.stem]]
    
    return {
        "session_id": session["session_id"],
        "labeled": labeled,
        "remaining": len(unreviewed),
        "total_images": len(imgs),
        "percent": int(100 * labeled / min(len(imgs), 100)),
    }


app.include_router(registry_router)

app.mount("/", StaticFiles(directory=str(Path(__file__).parent / "static"), html=True), name="static")
