"""Registry API — register/lookup versioned model weights per specimen."""
from __future__ import annotations

import hashlib
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import select

from app.registry.db import Base, REPO, engine, session_scope
from app.registry.models import ModelVersion, Specimen, TrainingRun

MODELS_ROOT = REPO / "models"


def init_db() -> None:
    """Create tables if they don't exist yet."""
    Base.metadata.create_all(engine)


def _get_or_create_specimen(s, name: str) -> Specimen:
    spec = s.scalar(select(Specimen).where(Specimen.name == name))
    if spec is None:
        spec = Specimen(name=name)
        s.add(spec)
        s.flush()
    return spec


def _next_version(s, specimen_id: int) -> int:
    latest = s.scalar(
        select(ModelVersion.version)
        .where(ModelVersion.specimen_id == specimen_id)
        .order_by(ModelVersion.version.desc())
    )
    return (latest or 0) + 1


def dataset_fingerprint(dataset_path: Path) -> str:
    """Cheap fingerprint: sha256 over sorted (relpath, size) pairs of image+label files.
    Stable across runs; changes when content is added/removed/renamed."""
    root = Path(dataset_path)
    h = hashlib.sha256()
    if not root.exists():
        return ""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".txt"}
    entries = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                entries.append(f"{p.relative_to(root).as_posix()}|{p.stat().st_size}")
            except OSError:
                continue
    for e in entries:
        h.update(e.encode())
    return h.hexdigest()[:16]


def register_model(
    specimen: str,
    weights_path: Path | str,
    task: str,
    base_model: str,
    config: dict,
    metrics: dict,
    dataset_fingerprint: str = "",
    notes: str = "",
    *,
    copy: bool = True,
) -> dict:
    """Register a new model version for a specimen.

    If `copy` is True (default), the weights file is copied into
    `models/<specimen>/v{N}.pt` and the registry stores that relative path.
    Returns a dict snapshot of the created ModelVersion row (ORM objects
    don't cross session boundaries cleanly).
    """
    weights_path = Path(weights_path)
    assert weights_path.exists(), f"weights not found: {weights_path}"
    assert task in {"detect", "segment"}, f"bad task: {task}"

    with session_scope() as s:
        spec = _get_or_create_specimen(s, specimen)
        version = _next_version(s, spec.id)

        if copy:
            target_dir = MODELS_ROOT / specimen
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / f"v{version}.pt"
            shutil.copy2(weights_path, target)
            stored_path = target.relative_to(REPO).as_posix()
        else:
            stored_path = weights_path.as_posix()

        mv = ModelVersion(
            specimen_id=spec.id,
            version=version,
            weights_path=stored_path,
            task=task,
            base_model=base_model,
            config=dict(config),
            metrics=dict(metrics),
            dataset_fingerprint=dataset_fingerprint,
            notes=notes,
        )
        s.add(mv)
        s.flush()
        return _snapshot(mv, spec.name)


def _snapshot(mv: ModelVersion, specimen_name: str) -> dict:
    return {
        "id": mv.id,
        "specimen": specimen_name,
        "version": mv.version,
        "weights_path": mv.weights_path,
        "abs_weights_path": str((REPO / mv.weights_path).resolve())
        if not Path(mv.weights_path).is_absolute() else mv.weights_path,
        "task": mv.task,
        "base_model": mv.base_model,
        "config": mv.config,
        "metrics": mv.metrics,
        "dataset_fingerprint": mv.dataset_fingerprint,
        "notes": mv.notes,
        "created_at": mv.created_at.isoformat() if mv.created_at else None,
    }


def latest(specimen: str) -> Optional[dict]:
    with session_scope() as s:
        spec = s.scalar(select(Specimen).where(Specimen.name == specimen))
        if spec is None:
            return None
        mv = s.scalar(
            select(ModelVersion)
            .where(ModelVersion.specimen_id == spec.id)
            .order_by(ModelVersion.version.desc())
        )
        return _snapshot(mv, spec.name) if mv else None


def get(specimen: str, version: int | None = None) -> Optional[dict]:
    with session_scope() as s:
        spec = s.scalar(select(Specimen).where(Specimen.name == specimen))
        if spec is None:
            return None
        q = select(ModelVersion).where(ModelVersion.specimen_id == spec.id)
        if version is not None:
            q = q.where(ModelVersion.version == version)
        else:
            q = q.order_by(ModelVersion.version.desc())
        mv = s.scalar(q)
        return _snapshot(mv, spec.name) if mv else None


def list_versions(specimen: str) -> list[dict]:
    with session_scope() as s:
        spec = s.scalar(select(Specimen).where(Specimen.name == specimen))
        if spec is None:
            return []
        rows = s.scalars(
            select(ModelVersion)
            .where(ModelVersion.specimen_id == spec.id)
            .order_by(ModelVersion.version.asc())
        ).all()
        return [_snapshot(mv, spec.name) for mv in rows]


def list_specimens() -> list[dict]:
    with session_scope() as s:
        specs = s.scalars(select(Specimen).order_by(Specimen.name.asc())).all()
        out = []
        for spec in specs:
            latest_mv = s.scalar(
                select(ModelVersion)
                .where(ModelVersion.specimen_id == spec.id)
                .order_by(ModelVersion.version.desc())
            )
            out.append({
                "name": spec.name,
                "latest_version": latest_mv.version if latest_mv else None,
                "n_versions": len(spec.versions),
                "task": latest_mv.task if latest_mv else None,
            })
        return out


def find_existing(specimen: str, config: dict, dataset_fingerprint: str) -> Optional[dict]:
    """Rerun guard: return a matching version if (config, dataset) is already trained."""
    with session_scope() as s:
        spec = s.scalar(select(Specimen).where(Specimen.name == specimen))
        if spec is None:
            return None
        candidates = s.scalars(
            select(ModelVersion)
            .where(ModelVersion.specimen_id == spec.id)
            .where(ModelVersion.dataset_fingerprint == dataset_fingerprint)
        ).all()
        for mv in candidates:
            if mv.config == config:
                return _snapshot(mv, spec.name)
        return None


def record_training_run(
    specimen_name: str,
    config: dict,
    dataset_path: str = "",
    n_train: int = 0,
    n_val: int = 0,
    log_path: str = "",
) -> int:
    with session_scope() as s:
        run = TrainingRun(
            specimen_name=specimen_name,
            dataset_path=dataset_path,
            n_train=n_train,
            n_val=n_val,
            epochs=config.get("epochs", 0),
            batch=config.get("batch", 0),
            imgsz=config.get("imgsz", 0),
            device=str(config.get("device", "")),
            config=dict(config),
            status="running",
            started_at=datetime.utcnow(),
            log_path=log_path,
        )
        s.add(run)
        s.flush()
        return run.id


def finish_training_run(run_id: int, status: str, metrics: dict | None = None,
                        model_version_id: int | None = None, error: str = "") -> None:
    with session_scope() as s:
        run = s.get(TrainingRun, run_id)
        if run is None:
            return
        run.status = status
        run.finished_at = datetime.utcnow()
        if metrics:
            run.metrics = dict(metrics)
        if model_version_id:
            run.model_version_id = model_version_id
        if error:
            run.error = error[:1024]


def backfill_existing() -> list[dict]:
    """One-shot: register already-shipped apple weights as apple@v1 if absent."""
    init_db()
    out = []
    existing = {(s["name"]) for s in list_specimens()}
    legacy = [
        ("apple", REPO / "models" / "apple_yolo11n_seg.pt", "segment", "yolo11n-seg.pt",
         {"epochs": 15, "batch": 2, "imgsz": 512, "device": "0", "val_frac": 0.15,
          "base_model": "yolo11n-seg.pt", "backfilled": True},
         {"box_mAP50": 0.694, "mask_mAP50": 0.520, "backfilled": True},
         "Backfilled from initial MinneApple seg fine-tune."),
        ("apple_detect", REPO / "models" / "apple_yolo11n.pt", "detect", "yolo11n.pt",
         {"epochs": 10, "batch": 8, "imgsz": 640, "device": "0", "val_frac": 0.15,
          "base_model": "yolo11n.pt", "backfilled": True},
         {"box_mAP50": 0.77, "backfilled": True},
         "Backfilled from initial MinneApple bbox fine-tune."),
    ]
    for name, path, task, base, config, metrics, notes in legacy:
        if not path.exists():
            continue
        if name in existing and latest(name):
            continue
        out.append(register_model(
            specimen=name, weights_path=path, task=task, base_model=base,
            config=config, metrics=metrics, dataset_fingerprint="legacy",
            notes=notes, copy=True,
        ))
    return out
