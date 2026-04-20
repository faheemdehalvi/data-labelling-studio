"""Train a YOLO model for a brand-new specimen (e.g. caterpillars) and
register the result in the model registry.

Supports two input layouts:

  (a) YOLO-ready:
        <dataset>/data.yaml
        <dataset>/images/{train,val}/*.jpg
        <dataset>/labels/{train,val}/*.txt

  (b) MinneApple-style raw instance masks (auto-converted):
        <dataset>/images/*.png
        <dataset>/masks/*.png

CLI:
    python scripts/train_new_specimen.py --specimen caterpillar \
        --dataset E:/datasets/caterpillars --task segment --epochs 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.registry import register_model
from app.registry.registry import (
    dataset_fingerprint,
    finish_training_run,
    find_existing,
    record_training_run,
)


def _detect_layout(root: Path) -> Literal["yolo", "masks", "unknown"]:
    if (root / "data.yaml").exists() and (root / "images").exists():
        return "yolo"
    if (root / "images").exists() and (root / "masks").exists():
        return "masks"
    return "unknown"


def _auto_convert_masks(src: Path, task: str, val_frac: float, seed: int) -> Path:
    """Run the MinneApple-style converter to produce a YOLO dataset under
    <src>/.yolo_auto (detection or segmentation depending on task)."""
    dst = src / (".yolo_auto_seg" if task == "segment" else ".yolo_auto_det")
    if dst.exists() and (dst / "data.yaml").exists():
        return dst
    if task == "segment":
        from scripts.convert_minneapple_seg import main as _noop  # noqa: F401  # for import side
        from scripts.convert_minneapple_seg import mask_to_seg_lines as _conv_line  # noqa: F401
        import runpy
        sys.argv = [
            "convert_minneapple_seg.py",
            "--src", str(src),
            "--dst", str(dst),
            "--val-frac", str(val_frac),
            "--seed", str(seed),
        ]
        runpy.run_path(str(Path(__file__).parent / "convert_minneapple_seg.py"), run_name="__main__")
    else:
        import runpy
        sys.argv = [
            "convert_minneapple.py",
            "--src", str(src),
            "--dst", str(dst),
            "--val-frac", str(val_frac),
            "--seed", str(seed),
        ]
        runpy.run_path(str(Path(__file__).parent / "convert_minneapple.py"), run_name="__main__")
    return dst


def _extract_metrics(results) -> dict:
    """Pull a compact metrics dict out of ultralytics train-results."""
    out: dict = {}
    rd = getattr(results, "results_dict", None) or {}
    keymap = {
        "metrics/mAP50(B)": "box_mAP50",
        "metrics/mAP50-95(B)": "box_mAP50_95",
        "metrics/mAP50(M)": "mask_mAP50",
        "metrics/mAP50-95(M)": "mask_mAP50_95",
        "metrics/precision(B)": "box_precision",
        "metrics/recall(B)": "box_recall",
    }
    for k, v in rd.items():
        if k in keymap:
            try:
                out[keymap[k]] = float(v)
            except (TypeError, ValueError):
                continue
    return out


def train_specimen(
    specimen_name: str,
    dataset_path: str | Path,
    task: Literal["detect", "segment"] = "segment",
    base_model: str | None = None,
    epochs: int = 15,
    batch: int = 4,
    imgsz: int = 640,
    val_frac: float = 0.15,
    device: str = "0",
    seed: int = 42,
    lr0: float | None = None,
    notes: str = "",
    force: bool = False,
) -> dict:
    """End-to-end: validate → convert (if needed) → train → evaluate → register."""
    from ultralytics import YOLO

    dataset_path = Path(dataset_path)
    assert dataset_path.exists(), f"dataset not found: {dataset_path}"

    if base_model is None:
        base_model = "yolo11n-seg.pt" if task == "segment" else "yolo11n.pt"

    layout = _detect_layout(dataset_path)
    if layout == "yolo":
        data_yaml = dataset_path / "data.yaml"
    elif layout == "masks":
        prepared = _auto_convert_masks(dataset_path, task, val_frac, seed)
        data_yaml = prepared / "data.yaml"
    else:
        raise RuntimeError(
            f"unrecognised dataset layout at {dataset_path}. "
            "Need either data.yaml + images/labels dirs, or images/ + masks/."
        )

    config = {
        "epochs": epochs, "batch": batch, "imgsz": imgsz, "device": device,
        "val_frac": val_frac, "seed": seed, "lr0": lr0,
        "task": task, "base_model": base_model,
        "data_yaml": str(data_yaml),
    }

    fp = dataset_fingerprint(dataset_path)
    if not force:
        existing = find_existing(specimen_name, config, fp)
        if existing:
            print(f"[skip] {specimen_name}@v{existing['version']} already trained "
                  f"with this config + dataset. Pass --force to retrain.")
            return existing

    n_train = sum(1 for _ in (data_yaml.parent / "images" / "train").glob("*")) \
        if (data_yaml.parent / "images" / "train").exists() else 0
    n_val = sum(1 for _ in (data_yaml.parent / "images" / "val").glob("*")) \
        if (data_yaml.parent / "images" / "val").exists() else 0

    run_dir = Path("runs") / specimen_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"train_{fp[:8]}.log"
    run_id = record_training_run(
        specimen_name=specimen_name, config=config,
        dataset_path=str(dataset_path), n_train=n_train, n_val=n_val,
        log_path=str(log_path),
    )

    try:
        model = YOLO(base_model)
        train_kwargs = dict(
            data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
            device=device, project=str(run_dir), name=f"v_{fp[:8]}",
            patience=10, cache=False, workers=2, exist_ok=True, seed=seed,
        )
        if lr0:
            train_kwargs["lr0"] = lr0
        results = model.train(**train_kwargs)

        # best.pt path (ultralytics convention)
        weights_path = Path(model.trainer.best)
        if not weights_path.exists():
            weights_path = run_dir / f"v_{fp[:8]}" / "weights" / "best.pt"
        metrics = _extract_metrics(results)

        mv = register_model(
            specimen=specimen_name,
            weights_path=weights_path,
            task=task,
            base_model=base_model,
            config=config,
            metrics=metrics,
            dataset_fingerprint=fp,
            notes=notes,
        )
        finish_training_run(run_id, "succeeded", metrics=metrics, model_version_id=mv["id"])
        metric_bit = f"box_mAP50 {metrics.get('box_mAP50', 0):.3f}" if metrics else "(no metrics)"
        print(f"[ok] {specimen_name}@v{mv['version']} registered at {mv['weights_path']} — {metric_bit}")
        return mv
    except Exception as e:  # noqa: BLE001
        finish_training_run(run_id, "failed", error=str(e))
        raise


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimen", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", choices=["detect", "segment"], default="segment")
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--notes", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    train_specimen(
        specimen_name=args.specimen,
        dataset_path=args.dataset,
        task=args.task,
        base_model=args.base_model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        val_frac=args.val_frac,
        device=args.device,
        seed=args.seed,
        lr0=args.lr0,
        notes=args.notes,
        force=args.force,
    )


if __name__ == "__main__":
    _cli()
