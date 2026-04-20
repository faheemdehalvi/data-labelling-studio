"""Convert MinneApple instance masks to YOLO segmentation (polygon) format.

Each instance ID in the mask PNG becomes one polygon line:
    <class> x1 y1 x2 y2 ... xn yn   (all normalized 0..1)

Output layout (same structure as the bbox converter, different label contents):
    yolo_seg/images/{train,val}/*.png
    yolo_seg/labels/{train,val}/*.txt
    yolo_seg/data.yaml
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def mask_to_seg_lines(mask_path: Path, min_area: int = 8, approx_eps: float = 1.5) -> list[str]:
    m = np.array(Image.open(mask_path))
    if m.ndim == 3:
        m = m[..., 0]
    h, w = m.shape
    ids = [i for i in np.unique(m) if i != 0]
    lines: list[str] = []
    for inst in ids:
        binary = (m == inst).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        # largest contour only (instance masks should be connected anyway)
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < min_area:
            continue
        poly = cv2.approxPolyDP(c, approx_eps, True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        coords = []
        for x, y in poly:
            coords.append(f"{x / w:.6f}")
            coords.append(f"{y / h:.6f}")
        lines.append("0 " + " ".join(coords))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="path to detection/train")
    ap.add_argument("--dst", required=True, help="output yolo seg dir")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    img_dir = src / "images"
    mask_dir = src / "masks"
    assert img_dir.is_dir() and mask_dir.is_dir(), f"missing {img_dir} or {mask_dir}"

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    random.seed(args.seed)
    random.shuffle(images)
    n_val = max(1, int(len(images) * args.val_frac))
    splits = {"val": images[:n_val], "train": images[n_val:]}

    for split, paths in splits.items():
        out_img = dst / "images" / split
        out_lbl = dst / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        kept = 0
        for p in paths:
            mask_path = mask_dir / p.name
            if not mask_path.exists():
                alt = mask_dir / (p.stem + ".png")
                if alt.exists():
                    mask_path = alt
                else:
                    continue
            lines = mask_to_seg_lines(mask_path)
            if not lines:
                continue
            shutil.copy2(p, out_img / p.name)
            (out_lbl / (p.stem + ".txt")).write_text("\n".join(lines))
            kept += 1
        print(f"[{split}] wrote {kept} / {len(paths)} images")

    data_yaml = dst / "data.yaml"
    data_yaml.write_text(
        "path: {}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: apple\n".format(dst.resolve().as_posix())
    )
    print(f"wrote {data_yaml}")


if __name__ == "__main__":
    main()
