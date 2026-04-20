# Apple Bounding Box Predictor (YOLO11 + MinneApple)

Fine-tunes **YOLO11n** on the [MinneApple](https://conservancy.umn.edu/handle/11299/206575)
detection dataset so it can draw bounding boxes around apples in
orchard / apple-tree imagery, then runs batch inference over thousands of
unlabeled images.

Based on the dataset published with
[nicolaihaeni/MinneApple](https://github.com/nicolaihaeni/MinneApple) — this
repo is a self-contained YOLO training + inference pipeline, not a fork.

## Layout

```
scripts/
  convert_minneapple.py   # instance-mask PNGs  ->  YOLO bbox txt
  train.py                # fine-tune YOLO11n
  predict.py              # batch inference over a folder (3–4k images)
data/
  detection/              # raw MinneApple (downloaded)
  yolo/                   # converted YOLO-format dataset
runs/                     # training + prediction outputs
```

## Setup

Windows + NVIDIA GPU (tested on GTX 1650, CUDA 12):

```bash
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
```

## 1. Get the dataset (~1.7 GB)

```bash
curl -L -o data/detection.tar.gz \
  "https://conservancy.umn.edu/bitstreams/3ef26f04-6467-469b-9857-f443ffa1bb61/download"
tar -xzf data/detection.tar.gz -C data/
```

Expected layout after extract: `data/detection/train/images/*.png` and
`data/detection/train/masks/*.png`.

## 2. Convert to YOLO format

Masks encode instance IDs per pixel; we derive tight bboxes from each ID.

```bash
python scripts/convert_minneapple.py \
    --src data/detection/train \
    --dst data/yolo \
    --val-frac 0.15
```

## 3. Fine-tune YOLO11n

```bash
python scripts/train.py --data data/yolo/data.yaml --epochs 30 --batch 8 --device 0
```

Best weights land at `runs/detect/runs/apple/yolo11n_minneapple/weights/best.pt`.
A ready-to-use checkpoint is already shipped at `models/apple_yolo11n.pt`
(10 epochs, val mAP50 ≈ 0.77 on MinneApple).

## 4. Batch inference on your own images

Point it at a folder (recursive) of 3 000–4 000 apple-tree images:

```bash
python scripts/predict.py \
    --weights models/apple_yolo11n.pt \
    --source  path/to/your/images \
    --out     runs/predict \
    --save-images
```

Outputs:

- `runs/predict/predictions.csv` — one row per detected box
  `(image, class, confidence, x1, y1, x2, y2)`
- `runs/predict/labels/<stem>.txt` — YOLO-format boxes per image
- `runs/predict/annotated/<stem>.jpg` — drawn boxes (only with `--save-images`)

## Notes

- MinneApple is single-class (`apple`). To add varieties (ripe/unripe,
  Honeycrisp, etc.) you'd need to re-label or combine with another dataset.
- YOLO11n is the nano model — fastest, good enough as a first pass. Swap to
  `yolo11s.pt` or `yolo11m.pt` in `train.py --model` for more accuracy if
  your GPU has the memory.
