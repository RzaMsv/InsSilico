"""Content-addressed structure cache.

Across iterations the designer will regenerate the same sequence many
times, especially once the matrix sharpens. Co-folding it twice is pure
waste, so everything is keyed on the sequence hash plus the seed count.
"""

from __future__ import annotations

import pickle
import sqlite3
from pathlib import Path

from ..core.design import Structure


class StructureCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS structures ("
            "design_id TEXT, n_seeds INTEGER, blob BLOB, "
            "PRIMARY KEY (design_id, n_seeds))"
        )
        self._db.commit()
        self.hits = 0
        self.misses = 0

    def get(self, design_id: str, n_seeds: int) -> Structure | None:
        row = self._db.execute(
            "SELECT blob FROM structures WHERE design_id=? AND n_seeds>=? "
            "ORDER BY n_seeds LIMIT 1",
            (design_id, n_seeds),
        ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return pickle.loads(row[0])

    def put(self, design_id: str, n_seeds: int, structure: Structure) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO structures VALUES (?,?,?)",
            (design_id, n_seeds, pickle.dumps(structure)),
        )
        self._db.commit()

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def close(self) -> None:
        self._db.close()
