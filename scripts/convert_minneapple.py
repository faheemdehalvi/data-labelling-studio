"""Convert MinneApple detection dataset (instance masks) to YOLO bbox format.

MinneApple layout:
    detection/train/images/*.png
    detection/train/masks/*.png   # pixel values encode instance IDs, 0 = background

YOLO layout (output):
    yolo/images/{train,val}/*.png
    yolo/labels/{train,val}/*.txt   # <class> <cx> <cy> <w> <h> normalized
    yolo/data.yaml
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def mask_to_yolo_lines(mask_path: Path) -> list[str]:
    m = np.array(Image.open(mask_path))
    if m.ndim == 3:
        m = m[..., 0]
    h, w = m.shape
    ids = [i for i in np.unique(m) if i != 0]
    lines: list[str] = []
    for inst in ids:
        ys, xs = np.where(m == inst)
        if xs.size == 0:
            continue
        xmin, xmax = xs.min(), xs.max()
        ymin, ymax = ys.min(), ys.max()
        if xmax <= xmin or ymax <= ymin:
            continue
        cx = (xmin + xmax) / 2 / w
        cy = (ymin + ymax) / 2 / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="path to detection/train")
    ap.add_argument("--dst", required=True, help="output yolo dir")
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
                # masks may use .png even when image is .jpg (or vice versa)
                alt = mask_dir / (p.stem + ".png")
                if alt.exists():
                    mask_path = alt
                else:
                    continue
            lines = mask_to_yolo_lines(mask_path)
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
