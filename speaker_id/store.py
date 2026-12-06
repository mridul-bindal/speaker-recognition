"""Local speaker database: a single versioned JSON file.

JSON was chosen over pickle/npz so the identical file can be parsed by the
Android app (Kotlin/org.json) without a custom binary reader; 192 floats per
embedding keeps it small. Writes are atomic (temp file + ``os.replace``) so a
crash never leaves a half-written database.

Every database records the fingerprint of the model that produced its
embeddings. Opening it with a different model raises :class:`StoreError`,
because embeddings from different models are not comparable.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config
from .profiles import compute_centroid, l2_normalize, profile_stats

log = logging.getLogger(__name__)


class StoreError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Speaker:
    id: str              # stable machine id, e.g. "speaker_1"
    label: str           # display label, e.g. "Speaker 1"
    name: str | None     # optional human-readable name
    embeddings: np.ndarray  # (n, dim) L2-normalised samples
    sources: list[str]
    created_at: str
    updated_at: str
    centroid: np.ndarray = field(init=False)
    stats: dict = field(init=False)

    def __post_init__(self):
        self.embeddings = l2_normalize(np.atleast_2d(np.asarray(self.embeddings, dtype=np.float32)))
        if len(self.sources) != len(self.embeddings):
            raise StoreError(f"{self.id}: {len(self.sources)} sources for {len(self.embeddings)} embeddings")
        self.refresh()

    def refresh(self) -> list[str]:
        self.centroid = compute_centroid(self.embeddings)
        st = profile_stats(self.embeddings)
        self.stats = st.to_dict()
        return st.warnings

    @property
    def display(self) -> str:
        return f"{self.label} ({self.name})" if self.name else self.label

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "name": self.name,
            "centroid": [float(v) for v in self.centroid],
            "embeddings": [[float(v) for v in e] for e in self.embeddings],
            "sources": self.sources,
            "stats": self.stats,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_json(cls, d: dict) -> "Speaker":
        try:
            return cls(id=d["id"], label=d["label"], name=d.get("name"),
                       embeddings=np.asarray(d["embeddings"], dtype=np.float32),
                       sources=list(d["sources"]), created_at=d["created_at"], updated_at=d["updated_at"])
        except KeyError as exc:
            raise StoreError(f"Speaker record missing field {exc}") from exc


class SpeakerStore:
    def __init__(self, path: str | Path, model_info: dict):
        self.path = Path(path)
        self.model_info = dict(model_info)
        self.dim = int(model_info["embedding_dim"])
        self.speakers: dict[str, Speaker] = {}
        self.settings: dict = {}
        self._next_index = 1
        if self.path.exists():
            self._load()
        else:
            log.info("No speaker database at %s; starting empty", self.path)

    # -- persistence --------------------------------------------------------
    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StoreError(f"Cannot read speaker database {self.path}: {exc}") from exc
        if data.get("schema_version") != config.DB_SCHEMA_VERSION:
            raise StoreError(f"Unsupported database schema {data.get('schema_version')!r} "
                             f"(expected {config.DB_SCHEMA_VERSION})")
        stored = data.get("model", {})
        for key in ("embedding_dim", "sample_rate", "checkpoint_sha256"):
            if stored.get(key) != self.model_info.get(key):
                raise StoreError(
                    f"Database {self.path} was created with a different model "
                    f"({key}: stored={stored.get(key)!r}, current={self.model_info.get(key)!r}). "
                    "Re-enroll speakers with the current model.")
        self.settings = dict(data.get("settings", {}))
        self._next_index = int(data.get("next_index", 1))
        for rec in data.get("speakers", []):
            spk = Speaker.from_json(rec)
            if spk.embeddings.shape[1] != self.dim:
                raise StoreError(f"{spk.id}: embedding dim {spk.embeddings.shape[1]} != {self.dim}")
            self.speakers[spk.id] = spk
        log.info("Loaded %d speaker(s) from %s", len(self.speakers), self.path)

    def save(self) -> None:
        payload = {
            "schema_version": config.DB_SCHEMA_VERSION,
            "model": self.model_info,
            "settings": self.settings,
            "next_index": self._next_index,
            "speakers": [s.to_json() for s in self.speakers.values()],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".speakers-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=1)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        log.info("Saved %d speaker(s) to %s", len(self.speakers), self.path)

    # -- mutation -----------------------------------------------------------
    def _check(self, embeddings: np.ndarray, sources: list[str]) -> np.ndarray:
        emb = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        if emb.shape[0] == 0:
            raise StoreError("No embeddings supplied")
        if emb.shape[1] != self.dim:
            raise StoreError(f"Embedding dim {emb.shape[1]} != database dim {self.dim}")
        if not np.all(np.isfinite(emb)):
            raise StoreError("Embeddings contain NaN/Inf")
        if len(sources) != emb.shape[0]:
            raise StoreError("sources and embeddings length mismatch")
        return emb

    def add_speaker(self, embeddings: np.ndarray, sources: list[str], name: str | None = None) -> tuple[Speaker, list[str]]:
        emb = self._check(embeddings, sources)
        if name and any(s.name == name for s in self.speakers.values()):
            raise StoreError(f"A speaker named {name!r} already exists; use add-samples to extend it")
        idx = self._next_index
        now = _now()
        spk = Speaker(id=f"speaker_{idx}", label=f"Speaker {idx}", name=name,
                      embeddings=emb, sources=list(sources), created_at=now, updated_at=now)
        self.speakers[spk.id] = spk
        self._next_index = idx + 1  # labels are never reused after deletion
        return spk, profile_stats(spk.embeddings).warnings

    def add_samples(self, speaker_id: str, embeddings: np.ndarray, sources: list[str]) -> tuple[Speaker, list[str]]:
        spk = self.get(speaker_id)
        emb = self._check(embeddings, sources)
        spk.embeddings = np.vstack([spk.embeddings, l2_normalize(emb)])
        spk.sources.extend(sources)
        spk.updated_at = _now()
        return spk, spk.refresh()

    def remove(self, speaker_id: str) -> Speaker:
        return self.speakers.pop(self.get(speaker_id).id)

    # -- queries ------------------------------------------------------------
    def get(self, key: str) -> Speaker:
        """Look up by id ("speaker_1"), label ("Speaker 1"), bare index ("1") or name."""
        if key in self.speakers:
            return self.speakers[key]
        k = key.strip().lower()
        for s in self.speakers.values():
            if k in (s.label.lower(), s.id.split("_")[-1]) or (s.name and k == s.name.lower()):
                return s
        raise StoreError(f"Unknown speaker {key!r}")

    def centroid_matrix(self) -> tuple[list[str], np.ndarray]:
        ids = list(self.speakers)
        if not ids:
            return [], np.zeros((0, self.dim), dtype=np.float32)
        return ids, np.stack([self.speakers[i].centroid for i in ids])

    def __len__(self) -> int:
        return len(self.speakers)
