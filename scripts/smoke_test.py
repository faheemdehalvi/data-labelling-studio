"""Quick smoke test: load best.pt and run it on 5 validation images with boxes drawn.

Usage:
    python scripts/smoke_test.py
"""
from __future__ import annotations

import random
from pathlib import Path

from ultralytics import YOLO

WEIGHTS = Path("models/apple_yolo11n.pt")
VAL_IMAGES = Path("E:/datasets/minneapple/yolo/images/val")
OUT = Path("runs/smoke")


def main() -> None:
    assert WEIGHTS.exists(), f"missing {WEIGHTS} — train first"
    OUT.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(WEIGHTS))
    imgs = list(VAL_IMAGES.glob("*.png"))
    random.seed(0)
    sample = random.sample(imgs, min(5, len(imgs)))
    print(f"running on {len(sample)} sample val images")

    results = model.predict(source=[str(p) for p in sample], conf=0.25, device=0, verbose=False)
    for p, r in zip(sample, results):
        n = 0 if r.boxes is None else len(r.boxes)
        out = OUT / p.name
        r.save(filename=str(out))
        print(f"{p.name}: {n} apples detected -> {out}")


if __name__ == "__main__":
    main()
