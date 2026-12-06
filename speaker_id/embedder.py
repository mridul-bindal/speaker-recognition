"""Offline ECAPA-TDNN embedding extractor (wraps the existing SpeechBrain model).

Design notes
------------
* The model is loaded from the *local* checkpoint directory only. Hugging Face
  offline mode is forced before SpeechBrain is imported, so a missing file is a
  hard error instead of a silent download.
* Sample rate and embedding dimension are read from / probed on the loaded
  model and checked against :mod:`speaker_id.config`; a mismatch aborts.
* Embeddings are returned *raw* (exactly what SpeechBrain's ``verify_batch``
  compares). Callers L2-normalise before averaging; cosine similarity is scale
  invariant so this matches SpeechBrain's scores.
* Files and live audio share :meth:`prepare` (downmix + resample through the
  model's own ``AudioNormalizer``) so preprocessing cannot drift between them.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from . import config
from .audio import AudioError, read_audio

log = logging.getLogger(__name__)


class ModelError(RuntimeError):
    """Raised when the local model is missing or does not match expectations."""


def _force_offline() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def checkpoint_fingerprint(model_dir: str | Path) -> str:
    """SHA-256 of the embedding checkpoint; ties stored embeddings to a model."""
    h = hashlib.sha256()
    with open(Path(model_dir) / "embedding_model.ckpt", "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class ECAPAEmbedder:
    def __init__(self, model_dir: str | Path = config.DEFAULT_MODEL_DIR, device: str = "cpu"):
        self.model_dir = Path(model_dir).resolve()
        missing = [f for f in config.REQUIRED_MODEL_FILES if not (self.model_dir / f).is_file()]
        if missing:
            raise ModelError(f"Model directory {self.model_dir} is missing: {', '.join(missing)}")

        _force_offline()
        import torch  # imported lazily so pure-numpy modules stay light
        from speechbrain.inference.speaker import SpeakerRecognition
        from speechbrain.utils.fetching import LocalStrategy

        self._torch = torch
        log.info("Loading ECAPA-TDNN from %s (offline)", self.model_dir)
        try:
            self._model = SpeakerRecognition.from_hparams(
                source=str(self.model_dir),
                savedir=str(self.model_dir),
                local_strategy=LocalStrategy.NO_LINK,
                run_opts={"device": device},
            )
        except Exception as exc:
            raise ModelError(f"Failed to load model from {self.model_dir}: {exc}") from exc
        self._model.eval()

        self.sample_rate = int(self._model.audio_normalizer.sample_rate)
        if self.sample_rate != config.EXPECTED_SAMPLE_RATE:
            raise ModelError(f"Model sample rate {self.sample_rate} != expected {config.EXPECTED_SAMPLE_RATE}")

        probe = self._embed_tensor(torch.zeros(self.sample_rate))  # 1 s of silence
        self.embedding_dim = int(probe.shape[-1])
        if self.embedding_dim != config.EXPECTED_EMBEDDING_DIM:
            raise ModelError(f"Embedding dim {self.embedding_dim} != expected {config.EXPECTED_EMBEDDING_DIM}")

        self._fingerprint: str | None = None
        log.info("Model ready: sample_rate=%d embedding_dim=%d", self.sample_rate, self.embedding_dim)

    # -- metadata ---------------------------------------------------------
    @property
    def fingerprint(self) -> str:
        if self._fingerprint is None:
            self._fingerprint = checkpoint_fingerprint(self.model_dir)
        return self._fingerprint

    def model_info(self) -> dict:
        return {
            "name": config.MODEL_NAME,
            "embedding_dim": self.embedding_dim,
            "sample_rate": self.sample_rate,
            "checkpoint_sha256": self.fingerprint,
        }

    # -- preprocessing ----------------------------------------------------
    def prepare(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        """Convert ``[time]`` or ``[time, channels]`` audio to model format (mono, model SR)."""
        signal = np.asarray(signal, dtype=np.float32)
        if signal.ndim not in (1, 2) or signal.size == 0:
            raise AudioError(f"Expected non-empty [time] or [time, channels] audio, got shape {signal.shape}")
        t = self._torch.from_numpy(np.ascontiguousarray(signal))
        out = self._model.audio_normalizer(t, int(sample_rate))
        return out.numpy().astype(np.float32, copy=False)

    def load_file(self, path: str | Path) -> np.ndarray:
        data, sr = read_audio(path)
        return self.prepare(data, sr)

    # -- inference --------------------------------------------------------
    def _embed_tensor(self, wav):
        with self._torch.inference_mode():
            emb = self._model.encode_batch(wav.unsqueeze(0).float(), normalize=False)
        return emb.reshape(-1)

    def embed(self, waveform: np.ndarray) -> np.ndarray:
        """Embed a mono waveform already at ``self.sample_rate``. Returns ``(dim,)`` float32."""
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim != 1:
            raise AudioError(f"embed() expects mono 1-D audio, got shape {waveform.shape}")
        if len(waveform) < int(config.MIN_AUDIO_SEC * self.sample_rate):
            raise AudioError(f"Audio too short for embedding: {len(waveform) / self.sample_rate:.2f}s")
        emb = self._embed_tensor(self._torch.from_numpy(np.ascontiguousarray(waveform))).numpy()
        if not np.all(np.isfinite(emb)):
            raise ModelError("Model produced non-finite embedding")
        return emb.astype(np.float32, copy=False)

    def embed_file(self, path: str | Path) -> np.ndarray:
        return self.embed(self.load_file(path))
