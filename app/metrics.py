"""Tiny metrics tracker — per-job event log + dashboard summary.

Writes one JSON line per event to `runs/webapp/<job_id>/events.jsonl` (so we
don't need yet another DB table for this) and aggregates on read.

Events:
    - 'review'        {stem, n_shapes_before, n_shapes_after, seconds_since_open}
    - 'incremental'   {specimen, from_v, to_v, box_mAP50, mask_mAP50}
    - 'upload'        {n, total}
    - 'run'           {n_images, detections}
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def append_event(job_dir: Path, kind: str, payload: dict | None = None) -> None:
    p = job_dir / "events.jsonl"
    row = {"kind": kind, "at": datetime.utcnow().isoformat(), **(payload or {})}
    with p.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(row) + "\n")


def read_events(job_dir: Path) -> list[dict]:
    p = job_dir / "events.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def summarise(events: list[dict], reviewed: int, total: int) -> dict:
    reviews = [e for e in events if e["kind"] == "review"]
    incrementals = [e for e in events if e["kind"] == "incremental"]
    secs = [e.get("seconds_since_open", 0) for e in reviews if e.get("seconds_since_open")]
    mean_s = round(sum(secs) / len(secs), 2) if secs else 0.0

    edits = sum(1 for e in reviews if e.get("n_shapes_before") != e.get("n_shapes_after"))
    correction_rate = round(edits / len(reviews), 3) if reviews else 0.0

    # "effort saved": each predicted shape the user accepted without editing counts as saved.
    accepted_shapes = 0
    for e in reviews:
        if e.get("n_shapes_before") == e.get("n_shapes_after"):
            accepted_shapes += e.get("n_shapes_after", 0)

    model_history = []
    for e in incrementals:
        model_history.append({
            "at": e["at"],
            "from_v": e.get("from_v"),
            "to_v": e.get("to_v"),
            "box_mAP50": e.get("box_mAP50"),
            "mask_mAP50": e.get("mask_mAP50"),
        })

    return {
        "reviewed": reviewed,
        "total": total,
        "progress_pct": round(100 * reviewed / max(1, total), 1),
        "mean_seconds_per_review": mean_s,
        "correction_rate": correction_rate,
        "accepted_shapes": accepted_shapes,
        "n_incrementals": len(incrementals),
        "model_history": model_history,
    }
