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

## 5. Web app (upload → label → review)

A FastAPI + vanilla-JS app lets you drag-drop images or an entire folder
(up to 3500), watch live progress, review detections in an interactive
canvas editor (add / move / resize / delete boxes), approve images one by
one, and export the curated dataset as a YOLO-ready zip.

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
# or on Windows: run_app.bat
```

Open http://127.0.0.1:8765. Flow:

1. **Upload** — drag-drop files / a folder, or use the pickers. Files stream
   up 50 at a time with a running counter.
2. **Run detection** — inference runs in a background task; the progress bar
   updates live.
3. **Gallery** — thumbnails of every annotated image, box counts, filter by
   with/without/reviewed, sort by box count.
4. **Review** — click any thumbnail (or hit *Start review*) to open the full
   editor:
   - Toggle **Box** / **Circle** mode in the toolbar (or press `B` / `C`)
   - Drag on empty area to draw — box uses diagonal, circle uses center→edge
   - Click a shape to select; drag body to **move**, drag corner/cardinal
     handle to **resize**
   - `T` toggles the selected shape between box and circle
   - `Delete` / `Backspace` removes the selected shape
   - `S` save · `A` approve (saves then marks reviewed and advances) ·
     `N` / `→` next · `P` / `←` prev · `Esc` deselect

   Circles are stored **both** as their true (cx, cy, radius) in a shape
   sidecar *and* as a square bbox in the YOLO label file — so the same
   dataset stays trainable with standard YOLO while preserving the exact
   radius for size analysis.
5. **Export** — three downloads from the gallery header:
   - *CSV* — all raw detections
   - *Labels .zip* — every image's YOLO-format labels + CSV
   - *Final reviewed .zip* — only images you approved, including
     `labels/` (YOLO bboxes), `shapes/<stem>.json` (full shape types),
     `circles.csv` (cx, cy, r in both normalized and pixel coords),
     `classes.txt`, and a README

Endpoints:

| method | path | purpose |
|---|---|---|
| POST | `/api/jobs` | create job (conf, iou) |
| POST | `/api/jobs/{id}/upload` | multipart file upload |
| POST | `/api/jobs/{id}/run` | kick off inference (background) |
| GET  | `/api/jobs/{id}` | poll status + progress + reviewed count |
| GET  | `/api/jobs/{id}/images` | list results with box counts + review flag |
| GET  | `/api/jobs/{id}/annotated/{name}.jpg` | serve annotated (auto-regen after edits) |
| GET  | `/api/jobs/{id}/original/{name}` | serve original |
| GET  | `/api/jobs/{id}/boxes/{stem}` | read current YOLO-format boxes |
| PUT  | `/api/jobs/{id}/boxes/{stem}` | save edited boxes (JSON) |
| POST | `/api/jobs/{id}/review/{stem}` | mark image reviewed |
| DELETE | `/api/jobs/{id}/review/{stem}` | unmark |
| GET  | `/api/jobs/{id}/download.csv` | all predictions as CSV |
| GET  | `/api/jobs/{id}/download.zip` | zip of all YOLO labels + CSV |
| GET  | `/api/jobs/{id}/final.zip` | curated export: only reviewed images + labels + classes.txt |
| DELETE | `/api/jobs/{id}` | remove a job and its files |

All job data is stored under `runs/webapp/<job_id>/`.

## Notes

- MinneApple is single-class (`apple`). To add varieties (ripe/unripe,
  Honeycrisp, etc.) you'd need to re-label or combine with another dataset.
- YOLO11n is the nano model — fastest, good enough as a first pass. Swap to
  `yolo11s.pt` or `yolo11m.pt` in `train.py --model` for more accuracy if
  your GPU has the memory.
