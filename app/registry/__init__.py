"""Model registry — per-specimen versioned weights + training-run history.

The registry is the source of truth for *which* weights the app uses for a
given specimen (apple, caterpillar, etc.) and *how* they were trained.
Every fine-tune writes a ModelVersion row with the full config + metrics so
a teammate can reproduce it or load the exact weights later.
"""
from app.registry.registry import (
    backfill_existing,
    get,
    init_db,
    latest,
    list_specimens,
    list_versions,
    register_model,
)

__all__ = [
    "backfill_existing",
    "get",
    "init_db",
    "latest",
    "list_specimens",
    "list_versions",
    "register_model",
]
