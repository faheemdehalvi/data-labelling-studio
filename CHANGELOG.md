# Changelog

## Unreleased — AI-assisted labeling platform

Turns the single-model apple labeler into a multi-specimen platform.

### Added
- **Model registry** (`app/registry/`) — SQLAlchemy-backed (SQLite default via `REGISTRY_DB_URL`) with three tables: `specimens`, `model_versions`, `training_runs`. Every fine-tune persists its full config + metrics. API: `GET /api/models`, `GET /api/models/{specimen}/latest`, `GET /api/models/{specimen}/versions`, `GET /api/models/{specimen}/{version}`.
- **New-specimen pipeline** ([scripts/train_new_specimen.py](scripts/train_new_specimen.py)) — validates input layout (YOLO-ready or raw `images/masks`), auto-converts MinneApple-style masks, trains, extracts metrics, and registers the resulting weights. Rerun guard skips identical `(config, dataset_fingerprint)`.
- **Confidence UI** — shapes color-coded in review canvas (green ≥ 0.70, yellow 0.40–0.70, red < 0.40, blue = selected). Legend + H/M/L counts in review toolbar.
- **Active learning** (`app/active_learning.py`) — scores each image by `(1-mean_conf)`, conf variance, detection count anomaly, low-conf fraction. `GET /api/jobs/{id}/next-image` and `GET /api/jobs/{id}/priority`; "Start review" button now pulls the highest-priority unreviewed image first.
- **Incremental training** (`app/incremental_trainer.py`) — every 25 reviewed images triggers a short frozen-backbone fine-tune from the current registered weights; a metric-regression gate (≤5% drop) blocks bad updates. Manual kick via `POST /api/jobs/{id}/incremental`; status via `GET /api/jobs/{id}/incremental`.
- **Metrics dashboard** (`app/metrics.py` + `/dashboard.html`) — per-job progress, mean seconds/review, correction rate, accepted-as-is count, model history table.
- **Backfill script** ([scripts/backfill_registry.py](scripts/backfill_registry.py)) — registers already-shipped `apple` (seg) and `apple_detect` (bbox) weights as `@v1` so existing deployments keep working.

### Changed
- `get_model()` now accepts `(specimen, version)` and resolves through the registry (fallback to legacy paths). Inference callers pass the job's specimen.
- `POST /api/jobs/{id}/review/{stem}` now returns `{reviewed_count, incremental_triggered}` and may queue a background fine-tune.
- `PUT /api/jobs/{id}/boxes/{stem}` logs a `review` event to `events.jsonl`.

- **CLIP similarity + label propagation** (`app/similarity.py`) — lazy-loads OpenCLIP ViT-B-32, embeds all job images on first call, caches to `embeddings.npz`. `GET /api/jobs/{id}/similar/{stem}?k=8` returns k-NN by cosine. `POST /api/jobs/{id}/propagate/{stem}?k=5&threshold=0.92` copies a reviewed image's shapes onto near-duplicate unreviewed targets (useful for bursts / image sequences). "Propagate" button added to review toolbar. FAISS skipped — numpy dot-product is trivial at ≤3.5k images.

### Deferred
- WebSocket live-training stream — not needed; polling via `GET /api/jobs/{id}/incremental` is enough at current scale.
