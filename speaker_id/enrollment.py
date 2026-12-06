"""Turn enrollment recordings into embeddings (with quality gating)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .audio import AudioError, check_quality, noise_floor_dbfs, segment

log = logging.getLogger(__name__)


@dataclass
class EnrollmentBatch:
    embeddings: list[np.ndarray] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)   # "source: reason"
    warnings: list[str] = field(default_factory=list)


def collect_embeddings(embedder, files: list[str | Path], segment_sec: float | None = None) -> EnrollmentBatch:
    """Embed each file (or each ``segment_sec`` window of each file).

    Unusable audio is skipped with a reason rather than aborting the batch, so
    one bad take does not discard the good ones; the caller decides whether
    what remains is enough.
    """
    batch = EnrollmentBatch()
    sr = embedder.sample_rate
    for f in files:
        f = Path(f)
        try:
            wav = embedder.load_file(f)
        except AudioError as exc:
            batch.skipped.append(f"{f}: {exc}")
            continue
        floor = noise_floor_dbfs(wav, sr)
        file_q = check_quality(wav, sr)
        if file_q.speech_level_dbfs - floor < config.MIN_DYNAMIC_RANGE_DB:
            batch.warnings.append(f"{f}: low dynamic range ({file_q.speech_level_dbfs - floor:.1f} dB); "
                                  "recording may be noisy or contain no pauses")
        pieces = segment(wav, sr, segment_sec) if segment_sec else [wav]
        if not pieces:
            batch.skipped.append(f"{f}: shorter than one usable segment")
        hop = int(round((segment_sec or 0) * sr))
        for i, piece in enumerate(pieces):
            if segment_sec:
                start = i * hop / sr
                src = f"{f.as_posix()}[{start:.1f}-{start + len(piece) / sr:.1f}s]"
            else:
                src = f.as_posix()
            q = check_quality(piece, sr, noise_floor=floor)
            if not q.ok:
                batch.skipped.append(f"{src}: {'; '.join(q.errors)}")
                continue
            batch.warnings.extend(f"{src}: {w}" for w in q.warnings)
            try:
                batch.embeddings.append(embedder.embed(piece))
                batch.sources.append(src)
            except AudioError as exc:
                batch.skipped.append(f"{src}: {exc}")
    for s in batch.skipped:
        log.warning("Skipped %s", s)
    return batch
