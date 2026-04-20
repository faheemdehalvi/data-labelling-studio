"""Incremental fine-tuning: every N corrected images, bump the specimen model.

Triggered from the web app when reviewed count crosses a threshold (default
25 since the last incremental). Runs a short, frozen-backbone fine-tune over
the job's reviewed images and registers the new version *conditionally* —
only if it doesn't regress beyond `--drop-tolerance` vs. the parent.
"""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.registry import get as registry_get, latest as registry_latest, register_model
from app.registry.registry import (
    REPO,
    dataset_fingerprint,
    finish_training_run,
    record_training_run,
)

INCREMENTAL_EVERY_N = 25
DEFAULT_EPOCHS = 3
DEFAULT_LR0 = 1e-4
DEFAULT_FREEZE = 10          # freeze the first 10 backbone layers
METRIC_TOLERANCE = 0.05      # new model may be up to 5% worse than parent


def _reviewed_stems(job_dir: Path, reviews: dict) -> list[str]:
    return [stem for stem, ok in reviews.items() if ok]


def _build_mini_dataset(job_dir: Path, stems: list[str], out: Path, val_frac: float = 0.15) -> Path:
    """Lay out reviewed images + their labels as a YOLO dataset under `out`."""
    import random

    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    random.seed(42)
    shuffled = list(stems)
    random.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_frac))
    val_stems = set(shuffled[:n_val])

    src_img = job_dir / "images"
    src_lbl = job_dir / "labels"
    kept = {"train": 0, "val": 0}
    for stem in stems:
        lbl = src_lbl / f"{stem}.txt"
        if not lbl.exists():
            continue
        # find image extension
        img = next((p for p in src_img.glob(f"{stem}.*") if p.is_file()), None)
        if img is None:
            continue
        split = "val" if stem in val_stems else "train"
        shutil.copy2(img, out / "images" / split / img.name)
        # strip confidence column — train data shouldn't carry predicted conf
        cleaned = []
        for line in lbl.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                cleaned.append(" ".join(parts[:5]))
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(cleaned))
        kept[split] += 1

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n  0: {Path(out).parent.name}\n"
    )
    return out


def _score(metrics: dict, task: str) -> float:
    if task == "segment":
        return metrics.get("mask_mAP50") or metrics.get("box_mAP50") or 0.0
    return metrics.get("box_mAP50") or 0.0


def update_model(
    job_id: str,
    job_dir: Path,
    reviews: dict,
    specimen: str = "apple",
    *,
    epochs: int = DEFAULT_EPOCHS,
    lr0: float = DEFAULT_LR0,
    freeze: int = DEFAULT_FREEZE,
    batch: int = 4,
    imgsz: int = 512,
    device: str = "0",
    drop_tolerance: float = METRIC_TOLERANCE,
) -> dict:
    """Run an incremental fine-tune from the current latest specimen weights.
    Returns a dict with {'registered': bool, 'version': int | None, 'metrics': dict}.
    """
    from ultralytics import YOLO

    parent = registry_latest(specimen)
    if parent is None:
        raise RuntimeError(f"no base model registered for specimen {specimen!r}")

    stems = _reviewed_stems(job_dir, reviews)
    if len(stems) < 5:
        return {"registered": False, "reason": "not_enough_reviewed", "n": len(stems)}

    work = REPO / "runs" / "incremental" / f"{specimen}_{job_id}_{datetime.utcnow():%Y%m%d%H%M%S}"
    ds_dir = work / "dataset"
    _build_mini_dataset(job_dir, stems, ds_dir)
    data_yaml = ds_dir / "data.yaml"

    parent_path = Path(parent["weights_path"])
    if not parent_path.is_absolute():
        parent_path = REPO / parent_path

    config = {
        "kind": "incremental",
        "parent_version": parent["version"],
        "epochs": epochs, "lr0": lr0, "freeze": freeze,
        "batch": batch, "imgsz": imgsz, "device": device,
        "base_model": parent["weights_path"],
        "task": parent["task"],
        "n_reviewed": len(stems),
        "job_id": job_id,
    }
    fp = dataset_fingerprint(ds_dir)
    log_path = work / "train.log"
    run_id = record_training_run(
        specimen_name=specimen, config=config,
        dataset_path=str(ds_dir), n_train=0, n_val=0,
        log_path=str(log_path),
    )

    try:
        model = YOLO(str(parent_path))
        results = model.train(
            data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
            device=device, project=str(work), name="run", patience=5,
            freeze=freeze, lr0=lr0, cache=False, workers=2, exist_ok=True,
        )
        best = Path(model.trainer.best)
        if not best.exists():
            best = work / "run" / "weights" / "best.pt"
        from scripts.train_new_specimen import _extract_metrics
        new_metrics = _extract_metrics(results)

        parent_score = _score(parent["metrics"], parent["task"])
        new_score = _score(new_metrics, parent["task"])
        if parent_score and new_score < parent_score - drop_tolerance:
            finish_training_run(run_id, "failed", metrics=new_metrics,
                                error=f"regression: {new_score:.3f} < {parent_score:.3f} - {drop_tolerance}")
            return {"registered": False, "reason": "regression",
                    "new_score": new_score, "parent_score": parent_score,
                    "metrics": new_metrics}

        mv = register_model(
            specimen=specimen, weights_path=best, task=parent["task"],
            base_model=parent["weights_path"], config=config, metrics=new_metrics,
            dataset_fingerprint=fp,
            notes=f"Incremental update from {specimen}@v{parent['version']} "
                  f"on {len(stems)} reviewed images (job {job_id}).",
        )
        finish_training_run(run_id, "succeeded", metrics=new_metrics,
                            model_version_id=mv["id"])
        return {"registered": True, "version": mv["version"],
                "metrics": new_metrics, "parent_version": parent["version"]}
    except Exception as e:  # noqa: BLE001
        finish_training_run(run_id, "failed", error=str(e))
        raise


def should_trigger(reviews: dict, last_threshold: Optional[int] = None,
                   every_n: int = INCREMENTAL_EVERY_N) -> bool:
    """True iff reviewed count has crossed the next multiple of `every_n`
    since `last_threshold` (pass the threshold that last triggered)."""
    reviewed = sum(1 for v in reviews.values() if v)
    if reviewed < every_n:
        return False
    if last_threshold is None:
        return reviewed % every_n == 0 or reviewed >= every_n
    return reviewed >= last_threshold + every_n
