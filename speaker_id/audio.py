"""Audio helpers: loading, quality checks and segmentation.

All functions work on 1-D float32 numpy arrays. Conversion to the model's
format (mono, model sample rate) is done by :class:`ECAPAEmbedder.prepare`
so that files and live microphone audio share one code path.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config

log = logging.getLogger(__name__)


class AudioError(ValueError):
    """Raised when audio is unusable (missing, empty, too short, silent)."""


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an audio file as float32 ``[time, channels]`` plus its sample rate."""
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"Audio file not found: {path}")
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:  # soundfile raises several error types
        raise AudioError(f"Cannot decode audio file {path}: {exc}") from exc
    if data.size == 0:
        raise AudioError(f"Audio file is empty: {path}")
    return data, int(sr)


def frame_levels_dbfs(signal: np.ndarray, sample_rate: int, frame_ms: float = 20.0) -> np.ndarray:
    """RMS level in dBFS of consecutive non-overlapping frames."""
    frame = max(1, int(sample_rate * frame_ms / 1000))
    n = len(signal) // frame
    if n == 0:
        return np.array([20 * np.log10(np.sqrt(np.mean(signal**2)) + 1e-10)])
    frames = signal[: n * frame].reshape(n, frame)
    return 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-10)


@dataclass
class QualityReport:
    duration_sec: float
    peak: float
    speech_level_dbfs: float  # 90th percentile frame level
    noise_floor_dbfs: float   # 10th percentile frame level (or supplied)
    speech_ratio: float       # fraction of frames judged active
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def noise_floor_dbfs(signal: np.ndarray, sample_rate: int) -> float:
    """Estimate of the background level: 10th-percentile 20 ms frame level."""
    return float(np.percentile(frame_levels_dbfs(signal, sample_rate), 10))


def check_quality(signal: np.ndarray, sample_rate: int, noise_floor: float | None = None) -> QualityReport:
    """Assess a mono signal; ``errors`` make it unusable, ``warnings`` do not.

    ``noise_floor`` lets a caller pass the floor of the whole recording when
    checking a short segment of it (a segment of solid speech has no silence
    from which to estimate the floor itself).
    """
    duration = len(signal) / sample_rate
    peak = float(np.max(np.abs(signal))) if len(signal) else 0.0
    levels = frame_levels_dbfs(signal, sample_rate) if len(signal) else np.array([-200.0])
    level = float(np.percentile(levels, 90))
    floor = float(np.percentile(levels, 10)) if noise_floor is None else float(noise_floor)
    active_thr = min(floor + config.SPEECH_MARGIN_DB, level - config.SPEECH_HEADROOM_DB)
    ratio = float(np.mean(levels > active_thr))
    rep = QualityReport(duration_sec=duration, peak=peak, speech_level_dbfs=level,
                        noise_floor_dbfs=floor, speech_ratio=ratio)

    if duration < config.MIN_AUDIO_SEC:
        rep.errors.append(f"too short ({duration:.2f}s < {config.MIN_AUDIO_SEC}s)")
    elif duration < config.RECOMMENDED_MIN_AUDIO_SEC:
        rep.warnings.append(f"short audio ({duration:.2f}s); embeddings may be less reliable")
    if level < config.NO_SIGNAL_DBFS:
        rep.errors.append(f"no speech detected (level {level:.1f} dBFS < {config.NO_SIGNAL_DBFS} dBFS)")
    elif noise_floor is not None and level - floor < config.MIN_DYNAMIC_RANGE_DB:
        rep.errors.append(f"no speech detected (only {level - floor:.1f} dB above the recording's noise floor)")
    elif ratio < config.MIN_SPEECH_RATIO:
        rep.warnings.append(f"mostly silence ({ratio:.0%} active); embedding may be less reliable")
    if peak >= config.CLIP_LEVEL:
        rep.warnings.append(f"possible clipping (peak {peak:.3f})")
    if not np.all(np.isfinite(signal)):
        rep.errors.append("signal contains NaN/Inf")
    return rep


def segment(signal: np.ndarray, sample_rate: int, segment_sec: float,
            hop_sec: float | None = None, min_sec: float | None = None) -> list[np.ndarray]:
    """Split a signal into fixed-length windows.

    The trailing remainder is kept only if it is at least ``min_sec`` long
    (default: half a segment, but never below ``config.MIN_AUDIO_SEC``).
    """
    if segment_sec <= 0:
        raise ValueError("segment_sec must be positive")
    hop_sec = segment_sec if hop_sec is None else hop_sec
    if hop_sec <= 0:
        raise ValueError("hop_sec must be positive")
    if min_sec is None:
        min_sec = max(config.MIN_AUDIO_SEC, segment_sec / 2)
    win, hop, min_len = (int(round(s * sample_rate)) for s in (segment_sec, hop_sec, min_sec))

    if len(signal) <= win:
        return [signal] if len(signal) >= min_len else []
    out = []
    start = 0
    while start < len(signal):
        chunk = signal[start:start + win]
        if len(chunk) >= min_len:
            out.append(chunk)
        if start + win >= len(signal):
            break
        start += hop
    return out
