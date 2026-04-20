"""Active learning: rank unreviewed images by how much a human review would help.

Heuristic score ∈ [0, 1] (higher = review sooner):

    score = 0.50 · (1 - mean_confidence)      # lots of unsure shapes
          + 0.25 · confidence_variance * 4    # mixed confidence hint
          + 0.15 · anomaly                    # count outlier vs. job median
          + 0.10 · low_fraction                # many low-conf shapes

Empty-prediction images get a moderate score (0.45) — they're suspicious
if most images have detections, but we don't overrank them.
"""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Iterable


def _shape_confidences(shapes: list[dict]) -> list[float]:
    return [s["conf"] for s in shapes if s.get("conf") is not None]


def _single_image_score(shapes: list[dict], job_median_count: float) -> tuple[float, str]:
    confs = _shape_confidences(shapes)
    if not confs:
        reason = "no_detections" if job_median_count > 2 else "sparse_image"
        return (0.45 if job_median_count > 2 else 0.25, reason)

    mean_c = sum(confs) / len(confs)
    var_c = statistics.pvariance(confs) if len(confs) > 1 else 0.0
    low_frac = sum(1 for c in confs if c < 0.4) / len(confs)

    anomaly = 0.0
    if job_median_count > 0:
        anomaly = min(1.0, abs(len(shapes) - job_median_count) / max(1.0, job_median_count))

    score = (0.50 * (1 - mean_c)
             + 0.25 * min(1.0, var_c * 4)
             + 0.15 * anomaly
             + 0.10 * low_frac)
    score = max(0.0, min(1.0, score))

    if mean_c < 0.4:         reason = "low_confidence"
    elif var_c > 0.05:       reason = "high_variance"
    elif anomaly > 0.6:      reason = "count_anomaly"
    elif low_frac > 0.3:     reason = "many_low_conf"
    else:                    reason = "routine"
    return score, reason


def rank_images(items: Iterable[dict], load_shapes_fn) -> list[dict]:
    """items: iterable of {'stem': str, 'reviewed': bool, ...}
    load_shapes_fn(stem) -> list[dict] of shapes (with optional 'conf').
    Returns unreviewed items only, sorted by priority desc.
    """
    items = list(items)
    shape_cache: dict[str, list[dict]] = {
        it["stem"]: load_shapes_fn(it["stem"]) for it in items
    }
    counts = [len(shape_cache[it["stem"]]) for it in items]
    median = statistics.median(counts) if counts else 0.0

    ranked = []
    for it in items:
        if it.get("reviewed"):
            continue
        shapes = shape_cache[it["stem"]]
        score, reason = _single_image_score(shapes, median)
        ranked.append({
            "image_id": it.get("name", it["stem"]),
            "stem": it["stem"],
            "priority_score": round(score, 4),
            "reason": reason,
            "n_shapes": len(shapes),
        })
    ranked.sort(key=lambda r: r["priority_score"], reverse=True)
    return ranked


def next_image(items: Iterable[dict], load_shapes_fn) -> dict | None:
    ranked = rank_images(items, load_shapes_fn)
    return ranked[0] if ranked else None
