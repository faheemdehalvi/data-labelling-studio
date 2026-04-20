"""SQLAlchemy engine + session factory for the model registry."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

REPO = Path(__file__).resolve().parent.parent.parent
DEFAULT_URL = f"sqlite:///{(REPO / 'registry.sqlite3').as_posix()}"
REGISTRY_DB_URL = os.environ.get("REGISTRY_DB_URL", DEFAULT_URL)

_connect_args = {"check_same_thread": False} if REGISTRY_DB_URL.startswith("sqlite") else {}
engine = create_engine(REGISTRY_DB_URL, future=True, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, class_=Session)


class Base(DeclarativeBase):
    pass


@contextmanager
def session_scope():
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()
