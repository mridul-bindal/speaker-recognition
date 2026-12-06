"""Open-set speaker identification: who is speaking, or "Unknown Speaker".

Decision rule
-------------
1. Score the query embedding against every enrolled speaker (cosine).
2. Take the best-scoring speaker.
3. Accept it only if ``score >= threshold`` (and, optionally, it beats the
   runner-up by ``min_margin``); otherwise return Unknown Speaker.

Scoring methods
---------------
* ``centroid`` – cosine to the speaker's mean profile vector (one dot product
  per speaker; cheapest, the planned on-device default).
* ``max``      – best cosine over the speaker's individual enrollment
  embeddings (more tolerant of varied enrollment conditions, but also of a
  bad enrollment sample).
Which one is used is decided by calibration data, not assumed.

The threshold is NOT hard-coded: it is produced by :mod:`calibration` and
stored in the speaker database. Without one, the SpeechBrain VoxCeleb default
is used and results are flagged ``calibrated=False``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from . import config
from .profiles import l2_normalize

log = logging.getLogger(__name__)

UNKNOWN_LABEL = "Unknown Speaker"
SCORING_METHODS = ("centroid", "max")


@dataclass(frozen=True)
class Match:
    speaker_id: str
    label: str
    display: str
    score: float


@dataclass
class IdentificationResult:
    label: str                    # "Speaker N" or "Unknown Speaker"
    speaker_id: str | None        # None when unknown
    display: str
    score: float                  # best score (even when rejected)
    margin: float | None          # best - runner-up (None with one speaker)
    accepted: bool
    threshold: float
    calibrated: bool
    ranking: list[Match] = field(default_factory=list)
    reason: str = ""

    def __str__(self) -> str:
        s = f"{self.display}  score={self.score:.3f} thr={self.threshold:.3f}"
        if self.margin is not None:
            s += f" margin={self.margin:.3f}"
        if not self.accepted:
            s += f"  ({self.reason})"
        if not self.calibrated:
            s += "  [UNCALIBRATED threshold]"
        return s


class Identifier:
    def __init__(self, speakers: Iterable, threshold: float | None = None,
                 scoring: str = "centroid", min_margin: float = 0.0):
        if scoring not in SCORING_METHODS:
            raise ValueError(f"scoring must be one of {SCORING_METHODS}, got {scoring!r}")
        self.speakers = list(speakers)
        self.calibrated = threshold is not None
        self.threshold = float(threshold if threshold is not None else config.UNCALIBRATED_THRESHOLD)
        if not -1.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [-1, 1], got {self.threshold}")
        self.scoring = scoring
        self.min_margin = float(min_margin)

        if self.speakers:
            self._centroids = np.stack([s.centroid for s in self.speakers]).astype(np.float32)
            # For "max": all samples stacked, plus owner index per row.
            self._samples = np.vstack([s.embeddings for s in self.speakers]).astype(np.float32)
            self._owner = np.concatenate([np.full(len(s.embeddings), i) for i, s in enumerate(self.speakers)])
            self.dim = self._centroids.shape[1]
        if not self.calibrated:
            log.warning("No calibrated threshold; using uncalibrated default %.2f", self.threshold)

    @classmethod
    def from_store(cls, store, **overrides) -> "Identifier":
        cal = store.settings.get("calibration", {})
        kw = {"threshold": cal.get("threshold"), "scoring": cal.get("scoring", "centroid"),
              "min_margin": cal.get("min_margin", 0.0)}
        kw.update({k: v for k, v in overrides.items() if v is not None})
        return cls(store.speakers.values(), **kw)

    def score(self, embedding: np.ndarray) -> np.ndarray:
        """Score vector, one entry per enrolled speaker (same order as ``self.speakers``)."""
        if not self.speakers:
            return np.zeros(0, dtype=np.float32)
        q = l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
        if q.shape[0] != self.dim:
            raise ValueError(f"embedding dim {q.shape[0]} != enrolled dim {self.dim}")
        if self.scoring == "centroid":
            return self._centroids @ q
        sims = self._samples @ q
        out = np.full(len(self.speakers), -np.inf, dtype=np.float32)
        np.maximum.at(out, self._owner, sims)
        return out

    def identify(self, embedding: np.ndarray) -> IdentificationResult:
        scores = self.score(embedding)
        base = dict(threshold=self.threshold, calibrated=self.calibrated)
        if len(scores) == 0:
            return IdentificationResult(UNKNOWN_LABEL, None, UNKNOWN_LABEL, float("nan"), None, False,
                                        reason="no speakers enrolled", **base)
        order = np.argsort(-scores)
        ranking = [Match(self.speakers[i].id, self.speakers[i].label, self.speakers[i].display, float(scores[i]))
                   for i in order]
        best = ranking[0]
        margin = best.score - ranking[1].score if len(ranking) > 1 else None

        if best.score < self.threshold:
            reason = f"best match {best.label} below threshold"
        elif margin is not None and margin < self.min_margin:
            reason = f"ambiguous: {best.label} vs {ranking[1].label} margin {margin:.3f} < {self.min_margin:.3f}"
        else:
            return IdentificationResult(best.label, best.speaker_id, best.display, best.score, margin, True,
                                        ranking=ranking, **base)
        return IdentificationResult(UNKNOWN_LABEL, None, UNKNOWN_LABEL, best.score, margin, False,
                                    ranking=ranking, reason=reason, **base)
