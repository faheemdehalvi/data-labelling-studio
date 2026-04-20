"""ORM tables: Specimen, ModelVersion, TrainingRun."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.registry.db import Base


class Specimen(Base):
    __tablename__ = "specimens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    versions: Mapped[list["ModelVersion"]] = relationship(
        back_populates="specimen", cascade="all, delete-orphan"
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("specimen_id", "version", name="uq_specimen_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    specimen_id: Mapped[int] = mapped_column(ForeignKey("specimens.id"), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)

    weights_path: Mapped[str] = mapped_column(String(512), nullable=False)
    task: Mapped[str] = mapped_column(String(16), nullable=False)  # detect | segment
    base_model: Mapped[str] = mapped_column(String(64), nullable=False)

    config: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    dataset_fingerprint: Mapped[str] = mapped_column(String(64), default="")
    notes: Mapped[str] = mapped_column(String(1024), default="")

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    specimen: Mapped[Specimen] = relationship(back_populates="versions")
    runs: Mapped[list["TrainingRun"]] = relationship(
        back_populates="model_version", cascade="all, delete-orphan"
    )


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[Optional[int]] = mapped_column(ForeignKey("model_versions.id"))

    specimen_name: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_path: Mapped[str] = mapped_column(String(512), default="")
    n_train: Mapped[int] = mapped_column(Integer, default=0)
    n_val: Mapped[int] = mapped_column(Integer, default=0)
    epochs: Mapped[int] = mapped_column(Integer, default=0)
    batch: Mapped[int] = mapped_column(Integer, default=0)
    imgsz: Mapped[int] = mapped_column(Integer, default=0)
    device: Mapped[str] = mapped_column(String(16), default="")

    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    config: Mapped[dict] = mapped_column(JSON, default=dict)

    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|succeeded|failed
    error: Mapped[str] = mapped_column(String(1024), default="")
    log_path: Mapped[str] = mapped_column(String(512), default="")

    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    model_version: Mapped[Optional[ModelVersion]] = relationship(back_populates="runs")
