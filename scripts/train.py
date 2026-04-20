"""Fine-tune YOLO11 on the converted MinneApple apple-detection dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0", help="'0' for first GPU, 'cpu' for cpu")
    ap.add_argument("--project", default="runs/apple")
    ap.add_argument("--name", default="yolo11n_minneapple")
    args = ap.parse_args()

    assert Path(args.data).exists(), f"missing {args.data} — run convert_minneapple.py first"

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=10,
        cache=False,
        workers=2,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
