"""One-shot: initialise the registry DB and register already-shipped weights.

Safe to re-run — register_model is idempotent via version bumping, and
backfill_existing() skips specimens that already have a latest version.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.registry import backfill_existing, init_db, list_specimens


if __name__ == "__main__":
    init_db()
    registered = backfill_existing()
    if registered:
        for mv in registered:
            print(f"registered {mv['specimen']}@v{mv['version']} -> {mv['weights_path']}")
    else:
        print("nothing to backfill")
    print("\nregistry contents:")
    for s in list_specimens():
        print(f"  {s['name']:24s}  latest v{s['latest_version']}  ({s['task']}, {s['n_versions']} version(s))")
