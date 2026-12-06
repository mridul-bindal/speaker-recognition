"""Speaker profile construction from multiple embeddings (pure numpy).

A profile's representative vector is the re-normalised mean of the
L2-normalised sample embeddings. Normalising first matters: raw ECAPA
embeddings have norms in the hundreds and vary per utterance, so an
unnormalised mean would be dominated by whichever sample has the largest norm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


@dataclass
class ProfileStats:
    num_samples: int
    mean_pairwise_similarity: float | None
    min_pairwise_similarity: float | None
    # Similarity of each sample to the centroid of the *other* samples
    # (leave-one-out); None when there is only one sample.
    loo_similarities: list[float] | None
    outlier_indices: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "num_samples": self.num_samples,
            "mean_pairwise_similarity": self.mean_pairwise_similarity,
            "min_pairwise_similarity": self.min_pairwise_similarity,
            "loo_similarities": self.loo_similarities,
            "outlier_indices": self.outlier_indices,
        }


def compute_centroid(embeddings: np.ndarray) -> np.ndarray:
    emb = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
    if emb.shape[0] == 0:
        raise ValueError("Cannot build a profile from zero embeddings")
    return l2_normalize(l2_normalize(emb).mean(axis=0))


def profile_stats(embeddings: np.ndarray, outlier_similarity: float = config.OUTLIER_SIMILARITY) -> ProfileStats:
    emb = l2_normalize(np.atleast_2d(np.asarray(embeddings, dtype=np.float32)))
    n = emb.shape[0]
    stats = ProfileStats(n, None, None, None)
    if n < config.RECOMMENDED_MIN_SAMPLES:
        stats.warnings.append(
            f"only {n} sample(s); {config.RECOMMENDED_MIN_SAMPLES}+ recommended for a robust profile")
    if n < 2:
        return stats

    sim = emb @ emb.T
    iu = np.triu_indices(n, k=1)
    stats.mean_pairwise_similarity = float(sim[iu].mean())
    stats.min_pairwise_similarity = float(sim[iu].min())

    total = emb.sum(axis=0)
    loo = []
    for i in range(n):
        loo.append(float(np.dot(emb[i], l2_normalize(total - emb[i]))))
    stats.loo_similarities = loo
    stats.outlier_indices = [i for i, s in enumerate(loo) if s < outlier_similarity]
    if stats.outlier_indices:
        stats.warnings.append(
            f"samples {stats.outlier_indices} look inconsistent with the rest "
            f"(leave-one-out similarity < {outlier_similarity}); check for noise, silence or a different speaker")
    return stats
