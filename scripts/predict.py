"""Batch inference: run a trained YOLO11 model over a folder of images.

With a segmentation model the output is **circles** fit via
`cv2.minEnclosingCircle` over each predicted mask — tight, shape-aware, and
more precise than an inscribed bbox. With a detection-only model it falls
back to inscribing a circle inside the predicted bbox.

Writes:
    <out>/annotated/*.jpg       — images with drawn circles (+ boxes)
    <out>/labels/*.txt          — YOLO-format square bboxes (trainable)
    <out>/circles.csv           — cx, cy, radius per detection (pixels + norm)
    <out>/predictions.csv       — flat CSV of every detection
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def iter_images(root: Path):
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            yield p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to best.pt")
    ap.add_argument("--source", required=True, help="folder with images (recursive)")
    ap.add_argument("--out", default="runs/predict")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--save-images", action="store_true", help="save annotated jpgs")
    args = ap.parse_args()

    src = Path(args.source)
    out = Path(args.out)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    if args.save_images:
        (out / "annotated").mkdir(parents=True, exist_ok=True)

    images = list(iter_images(src))
    print(f"found {len(images)} images under {src}")
    if not images:
        return

    model = YOLO(args.weights)
    is_seg = getattr(model, "task", "") == "segment"

    csv_path = out / "predictions.csv"
    circles_path = out / "circles.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp, \
         circles_path.open("w", newline="", encoding="utf-8") as cfp:
        writer = csv.writer(fp)
        writer.writerow(["image", "class", "confidence", "x1", "y1", "x2", "y2"])
        circ = csv.writer(cfp)
        circ.writerow(["image", "class", "confidence", "cx_px", "cy_px", "r_px", "img_w", "img_h"])

        # stream in batches to keep memory low for 3–4k images
        for i in range(0, len(images), args.batch):
            batch = [str(p) for p in images[i : i + args.batch]]
            results = model.predict(
                source=batch,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
                stream=False,
            )
            for path_str, r in zip(batch, results):
                p = Path(path_str)
                stem = p.stem
                lines: list[str] = []
                if r.boxes is not None and len(r.boxes) > 0:
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    classes = r.boxes.cls.cpu().numpy().astype(int)
                    H, W = r.orig_shape
                    polys = r.masks.xy if (is_seg and r.masks is not None) else [None] * len(xyxy)
                    for (x1, y1, x2, y2), c, cls, poly in zip(xyxy, confs, classes, polys):
                        if poly is not None and len(poly) >= 3:
                            (ccx, ccy), radius = cv2.minEnclosingCircle(poly.astype(np.float32))
                            cx_px, cy_px, r_px = float(ccx), float(ccy), float(radius)
                        else:
                            cx_px = (x1 + x2) / 2
                            cy_px = (y1 + y2) / 2
                            r_px = min(x2 - x1, y2 - y1) / 2
                        writer.writerow([p.name, int(cls), f"{c:.4f}",
                                         f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}"])
                        circ.writerow([p.name, int(cls), f"{c:.4f}",
                                       f"{cx_px:.1f}", f"{cy_px:.1f}", f"{r_px:.1f}", W, H])
                        # square bbox of side 2r — keeps YOLO label trainable
                        cx_n = cx_px / W
                        cy_n = cy_px / H
                        side_w = 2 * r_px / W
                        side_h = 2 * r_px / H
                        lines.append(f"{int(cls)} {cx_n:.6f} {cy_n:.6f} {side_w:.6f} {side_h:.6f} {c:.4f}")
                (out / "labels" / f"{stem}.txt").write_text("\n".join(lines))
                if args.save_images:
                    r.save(filename=str(out / "annotated" / f"{stem}.jpg"))
            print(f"processed {min(i + args.batch, len(images))}/{len(images)}")

    print(f"done. CSV: {csv_path} · circles: {circles_path}")


if __name__ == "__main__":
    main()
