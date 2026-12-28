"""Brute-force cosine search over unit-length song embeddings.

The same add and search methods can later be backed by FAISS. Nothing here
installs FAISS.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from aidj.config import settings

logger = logging.getLogger(__name__)


class VectorIndex:
    """In-memory cosine index stored as one ``.npy`` matrix and a JSON id list."""

    def __init__(self, directory: Path | None = None) -> None:
        """Create an empty index. Files are read only when ``load`` is called."""
        self.directory = directory or (settings.data_dir / "embeddings")
        self.ids: list[str] = []
        self.vectors: NDArray[np.float64] | None = None

    def add(self, song_id: str, vector: np.ndarray) -> None:
        """Insert or replace one unit-length vector."""
        row = _unit(vector)
        if (
            self.vectors is not None
            and self.vectors.size != 0
            and row.size != self.vectors.shape[1]
        ):
            raise ValueError(
                f"embedding length {row.size} does not match index width {self.vectors.shape[1]}"
            )
        if song_id in self.ids:
            self.vectors[self.ids.index(song_id)] = row
            return
        self.ids.append(song_id)
        stacked = row.reshape(1, -1)
        if self.vectors is None or self.vectors.size == 0:
            self.vectors = stacked
            return
        self.vectors = np.vstack([self.vectors, stacked])

    def remove(self, song_id: str) -> bool:
        """Drop one song id. Return True when that id was in the index."""
        if song_id not in self.ids:
            return False
        index = self.ids.index(song_id)
        self.ids.pop(index)
        if self.vectors is None or self.vectors.size == 0:
            self.vectors = None
            return True
        kept = np.delete(self.vectors, index, axis=0)
        self.vectors = None if kept.size == 0 else kept
        return True

    def search(
        self,
        vector: np.ndarray,
        k: int = 5,
        exclude_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(song_id, similarity)`` pairs, closest first."""
        if k < 1 or self.vectors is None or self.vectors.size == 0 or not self.ids:
            return []
        query = _unit(vector)
        if query.size != self.vectors.shape[1]:
            raise ValueError(
                f"query length {query.size} does not match index width {self.vectors.shape[1]}"
            )
        scores = self.vectors @ query
        excluded = set(exclude_ids or ())
        hits: list[tuple[str, float]] = []
        for index in np.argsort(scores)[::-1]:
            song_id = self.ids[int(index)]
            if song_id in excluded:
                continue
            hits.append((song_id, float(scores[int(index)])))
            if len(hits) >= k:
                break
        return hits

    def save(self) -> None:
        """Write the matrix and the id list under ``directory``."""
        self.directory.mkdir(parents=True, exist_ok=True)
        matrix = self.vectors if self.vectors is not None else np.zeros((0, 0), dtype=np.float64)
        np.save(self.directory / "vectors.npy", np.asarray(matrix, dtype=np.float64))
        payload = json.dumps(self.ids)
        (self.directory / "ids.json").write_text(payload, encoding="utf-8")
        logger.info("saved %s embeddings to %s", len(self.ids), self.directory)

    def load(self) -> VectorIndex:
        """Replace this index with the files in ``directory``. Missing files leave it empty."""
        ids_path = self.directory / "ids.json"
        vectors_path = self.directory / "vectors.npy"
        if not ids_path.is_file() or not vectors_path.is_file():
            return self
        self.ids = list(json.loads(ids_path.read_text(encoding="utf-8")))
        loaded = np.load(vectors_path)
        self.vectors = None if loaded.size == 0 else np.asarray(loaded, dtype=np.float64)
        return self


def mean_center_rows(vectors: np.ndarray) -> NDArray[np.float64]:
    """Subtract the library mean from each row and make every row unit length.

    This does not change vectors stored in the index. Cosine search stays raw
    unless a caller asks for these centered rows.
    """
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        return matrix
    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    safe = np.maximum(norms, 1e-12)
    return centered / safe


def score_span(vectors: np.ndarray) -> tuple[float, float]:
    """Return the lowest and highest off-diagonal cosine similarity."""
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        return float("nan"), float("nan")
    scores = matrix @ matrix.T
    off_diagonal = scores[~np.eye(scores.shape[0], dtype=bool)]
    return float(np.min(off_diagonal)), float(np.max(off_diagonal))


def _unit(values: np.ndarray) -> NDArray[np.float64]:
    """Return ``values`` divided by its length. A zero vector is returned unchanged."""
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return vector
    return vector / norm
