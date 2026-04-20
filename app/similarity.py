"""CLIP-based image similarity + label propagation.

Lazy: the ViT-B-32 model + its ~600 MB weights are only loaded when the first
similarity call arrives. Per-job embeddings are cached to `embeddings.npz` so
subsequent calls are a pure numpy dot product.

Propagation copies a source image's shapes onto k near-duplicate unreviewed
targets (cosine ≥ threshold). Only useful for image sequences / bursts where
normalized coords transfer meaningfully; the threshold is deliberately high.
"""
from __future__ import annotations

import json
from pathlib import Path
from threading import Lock

import numpy as np

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

_clip_lock = Lock()
_clip_state: dict = {"model": None, "preprocess": None, "device": None}


def _load_clip():
    if _clip_state["model"] is not None:
        return _clip_state
    with _clip_lock:
        if _clip_state["model"] is not None:
            return _clip_state
        import open_clip
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        model.eval().to(device)
        _clip_state.update({"model": model, "preprocess": preprocess, "device": device})
    return _clip_state


def _list_images(job_dir: Path) -> list[Path]:
    return sorted(
        x for x in (job_dir / "images").iterdir()
        if x.suffix.lower() in _IMG_EXTS
    )


def _embed_batch(paths: list[Path]) -> np.ndarray:
    from PIL import Image
    import torch
    st = _load_clip()
    model, preprocess, device = st["model"], st["preprocess"], st["device"]
    tensors = []
    for p in paths:
        with Image.open(p) as im:
            tensors.append(preprocess(im.convert("RGB")))
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype(np.float32)


def ensure_embeddings(job_dir: Path, batch_size: int = 32) -> tuple[list[str], np.ndarray]:
    """Return (stems, embeddings) for the job, computing+caching on first call."""
    cache = job_dir / "embeddings.npz"
    index = job_dir / "embeddings.json"
    images = _list_images(job_dir)
    stems = [p.stem for p in images]

    if cache.exists() and index.exists():
        meta = json.loads(index.read_text())
        if meta.get("stems") == stems:
            data = np.load(cache)
            return stems, data["emb"].astype(np.float32)

    vecs: list[np.ndarray] = []
    for i in range(0, len(images), batch_size):
        vecs.append(_embed_batch(images[i : i + batch_size]))
    emb = np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 512), dtype=np.float32)
    np.savez_compressed(cache, emb=emb)
    index.write_text(json.dumps({"stems": stems, "dim": int(emb.shape[1] if emb.size else 512)}, indent=2))
    return stems, emb


def similar(job_dir: Path, stem: str, k: int = 8) -> list[dict]:
    """Top-k most similar images to `stem` by cosine similarity (excludes self)."""
    stems, emb = ensure_embeddings(job_dir)
    if stem not in stems:
        return []
    i = stems.index(stem)
    if emb.shape[0] <= 1:
        return []
    scores = (emb @ emb[i]).astype(float)
    order = np.argsort(-scores)
    out = []
    for j in order:
        if int(j) == i:
            continue
        out.append({"stem": stems[int(j)], "score": float(scores[int(j)])})
        if len(out) >= k:
            break
    return out


def propagate(
    job_dir: Path,
    source_stem: str,
    source_shapes: list[dict],
    reviewed: dict[str, bool],
    *,
    k: int = 5,
    threshold: float = 0.92,
) -> list[dict]:
    """Copy source shapes onto up to k near-duplicate *unreviewed* targets.

    Returns one dict per target: {stem, score, applied, reason}. A target is
    skipped if it's already reviewed or below the similarity threshold.
    """
    candidates = similar(job_dir, source_stem, k=max(k, 1) * 4)
    applied: list[dict] = []
    shapes_dir = job_dir / "shapes"
    labels_dir = job_dir / "labels"
    shapes_dir.mkdir(exist_ok=True)
    labels_dir.mkdir(exist_ok=True)

    lines: list[str] = []
    for s in source_shapes:
        if s.get("conf") is not None:
            lines.append(f"{s['cls']} {s['cx']:.6f} {s['cy']:.6f} {s['w']:.6f} {s['h']:.6f} {s['conf']:.4f}")
        else:
            lines.append(f"{s['cls']} {s['cx']:.6f} {s['cy']:.6f} {s['w']:.6f} {s['h']:.6f}")
    label_text = "\n".join(lines)
    shapes_text = json.dumps(source_shapes, indent=2)

    for c in candidates:
        if len(applied) >= k:
            break
        tgt = c["stem"]
        if c["score"] < threshold:
            applied.append({**c, "applied": False, "reason": "below_threshold"})
            continue
        if reviewed.get(tgt, False):
            applied.append({**c, "applied": False, "reason": "already_reviewed"})
            continue
        (shapes_dir / f"{tgt}.json").write_text(shapes_text)
        (labels_dir / f"{tgt}.txt").write_text(label_text)
        applied.append({**c, "applied": True, "reason": "propagated"})
    return applied
