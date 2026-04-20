"""FastAPI routes for the model registry."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.registry import get, latest, list_specimens, list_versions

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
def models_index() -> list[dict]:
    return list_specimens()


@router.get("/{specimen}/latest")
def specimen_latest(specimen: str) -> dict:
    mv = latest(specimen)
    if mv is None:
        raise HTTPException(404, f"no registered model for {specimen!r}")
    return mv


@router.get("/{specimen}/versions")
def specimen_versions(specimen: str) -> list[dict]:
    versions = list_versions(specimen)
    if not versions:
        raise HTTPException(404, f"no registered model for {specimen!r}")
    return versions


@router.get("/{specimen}/{version}")
def specimen_version(specimen: str, version: int) -> dict:
    mv = get(specimen, version)
    if mv is None:
        raise HTTPException(404, f"{specimen}@v{version} not found")
    return mv
