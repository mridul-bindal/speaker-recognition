"""Threshold calibration and open-set evaluation from a labelled audio folder.

Data layout: ``<data_dir>/<speaker>/*.wav`` (one sub-folder per person).

Protocol (no train/test leakage)
--------------------------------
Each speaker's audio is split into *units*: one unit per recording, or, for a
speaker with a single recording, its two time-halves (flagged as a
within-file split, which gives optimistic scores).

* Genuine trials (closed set, leave-one-unit-out): the speaker is enrolled
  from their *other* units, every other speaker from all units; each
  ``segment_sec`` window of the held-out unit is identified.
* Unknown trials (open set, leave-one-speaker-out): the speaker is removed
  from the enrolled set entirely and each of their windows is identified;
  any acceptance is a false acceptance of an unknown person.

From these, per scoring method:
  FAR(t)  = unknown windows accepted as somebody         (score >= t)
  FRR(t)  = genuine windows not attributed to the right speaker
            (rejected, or a wrong speaker scored higher)
  EER     = point where FAR(t) == FRR(t)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config
from .audio import AudioError, check_quality, noise_floor_dbfs, segment
from .identify import SCORING_METHODS, Identifier
from .store import Speaker

log = logging.getLogger(__name__)

AUDIO_EXTS = {".wav", ".flac", ".ogg"}


class CalibrationError(RuntimeError):
    pass


@dataclass
class Unit:
    speaker: str
    source: str
    enroll_emb: np.ndarray
    test_embs: list[np.ndarray]
    test_srcs: list[str]
    within_file: bool


def discover(data_dir: str | Path) -> dict[str, list[Path]]:
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise CalibrationError(f"Data directory not found: {data_dir}")
    out = {}
    for d in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        files = sorted(f for f in d.iterdir() if f.suffix.lower() in AUDIO_EXTS)
        if files:
            out[d.name] = files
    if len(out) < 2:
        raise CalibrationError(f"Need at least 2 speaker folders with audio in {data_dir}, found {len(out)}")
    return out


def build_units(embedder, data: dict[str, list[Path]], segment_sec: float | None,
                min_speech_ratio: float | None = config.MIN_SPEECH_RATIO,
                excluded: list[str] | None = None) -> dict[str, list[Unit]]:
    """Embed enrollment units and their test windows once (reused by all folds).

    Test windows whose speech ratio is below ``min_speech_ratio`` are excluded,
    mirroring the speech gate the live pipeline applies before identifying a
    window (pass ``None`` to keep every window). Excluded windows are appended
    to ``excluded`` (if given) for reporting.
    """
    sr = embedder.sample_rate
    units: dict[str, list[Unit]] = {}
    excluded = [] if excluded is None else excluded
    for spk, files in data.items():
        raw = []  # (source, wav, floor, within_file)
        for f in files:
            try:
                wav = embedder.load_file(f)
            except AudioError as exc:
                log.warning("Skipping %s: %s", f, exc)
                continue
            raw.append((f.as_posix(), wav, noise_floor_dbfs(wav, sr)))
        if len(raw) == 1:
            src, wav, floor = raw[0]
            half = len(wav) // 2
            pieces = [(f"{src}[1st half]", wav[:half], floor, True), (f"{src}[2nd half]", wav[half:], floor, True)]
        else:
            pieces = [(s, w, fl, False) for s, w, fl in raw]

        spk_units = []
        for src, wav, floor, within in pieces:
            if not check_quality(wav, sr, noise_floor=floor).ok:
                log.warning("Skipping unit %s: failed quality check", src)
                continue
            wins = segment(wav, sr, segment_sec) if segment_sec else [wav]
            t_embs, t_srcs = [], []
            for i, w in enumerate(wins):
                q = check_quality(w, sr, noise_floor=floor)
                if not q.ok or (min_speech_ratio is not None and q.speech_ratio < min_speech_ratio):
                    excluded.append(f"{src}#{i} (speech {q.speech_ratio:.0%})")
                    continue
                t_embs.append(embedder.embed(w))
                t_srcs.append(f"{src}#{i}")
            spk_units.append(Unit(spk, src, embedder.embed(wav), t_embs, t_srcs, within))
        if len(spk_units) < 2:
            log.warning("Speaker %s has <2 usable units; used only as an unknown/impostor", spk)
        units[spk] = spk_units
    return units


def _profile(spk: str, embs: list[np.ndarray]) -> Speaker:
    return Speaker(id=spk, label=spk, name=None, embeddings=np.stack(embs),
                   sources=[spk] * len(embs), created_at="", updated_at="")


@dataclass
class TrialScores:
    genuine_own: np.ndarray        # score of the true speaker
    genuine_best_other: np.ndarray # best score among the other enrolled speakers
    genuine_within_file: np.ndarray  # bool: trial comes from a within-file split
    unknown_best: np.ndarray       # best score when the true speaker is NOT enrolled

    def far(self, t: float) -> float:
        return float(np.mean(self.unknown_best >= t)) if len(self.unknown_best) else float("nan")

    def frr(self, t: float) -> float:
        ok = (self.genuine_own >= t) & (self.genuine_own > self.genuine_best_other)
        return float(1 - np.mean(ok)) if len(ok) else float("nan")

    def misid(self, t: float) -> float:
        """Genuine windows confidently attributed to the WRONG enrolled speaker."""
        bad = (self.genuine_best_other >= t) & (self.genuine_best_other > self.genuine_own)
        return float(np.mean(bad)) if len(bad) else float("nan")

    def rank1_accuracy(self) -> float:
        return float(np.mean(self.genuine_own > self.genuine_best_other))

    def eer(self) -> tuple[float, float]:
        """(EER, threshold). Thresholds swept over all observed scores."""
        cands = np.unique(np.concatenate([self.genuine_own, self.unknown_best, [1.0]]))
        rows = [(round(abs(self.far(t) - self.frr(t)), 9), round((self.far(t) + self.frr(t)) / 2, 9), t)
                for t in cands]
        best = min(r[:2] for r in rows)
        ties = [t for d, e, t in rows if (d, e) == best]
        # Several thresholds can tie (e.g. a zero-error gap); report the middle one.
        return float(best[1]), float(np.median(ties))

    def threshold_for_far(self, target: float) -> float:
        """Threshold meeting FAR <= target on the unknown trials.

        At most ``floor(target * N)`` unknown trials may be accepted, so the
        threshold must lie above the next-highest unknown score ``u``. Every
        threshold in ``(u, next observed score]`` behaves identically on this
        data; the midpoint of that interval is returned so the operating point
        has margin on both sides instead of sitting on a measured score.
        """
        unk = np.sort(self.unknown_best)[::-1]
        n_fa = int(np.floor(target * len(unk) + 1e-9))
        if n_fa >= len(unk):
            return float(min(self.genuine_own.min(), unk.min()))
        u = float(unk[n_fa])
        everything = np.concatenate([self.unknown_best, self.genuine_own])
        above = everything[everything > u]
        if len(above) == 0:
            return 1.0  # no genuine trial could ever be accepted
        return (u + float(above.min())) / 2


def collect_trials(units: dict[str, list[Unit]], scoring: str) -> TrialScores:
    own, other, within, unknown = [], [], [], []
    enrollable = {s: u for s, u in units.items() if len(u) >= 2}

    # Genuine: leave-one-unit-out.
    for spk, spk_units in enrollable.items():
        for k, held in enumerate(spk_units):
            profiles = [_profile(spk, [u.enroll_emb for j, u in enumerate(spk_units) if j != k])]
            profiles += [_profile(s, [u.enroll_emb for u in us]) for s, us in units.items() if s != spk and us]
            ident = Identifier(profiles, threshold=0.0, scoring=scoring)
            for e in held.test_embs:
                sc = ident.score(e)
                own.append(sc[0])
                other.append(sc[1:].max() if len(sc) > 1 else -1.0)
                within.append(held.within_file)

    # Unknown: leave-one-speaker-out.
    for spk, spk_units in units.items():
        profiles = [_profile(s, [u.enroll_emb for u in us]) for s, us in units.items() if s != spk and us]
        ident = Identifier(profiles, threshold=0.0, scoring=scoring)
        for u in spk_units:
            for e in u.test_embs:
                unknown.append(ident.score(e).max())

    if not own or not unknown:
        raise CalibrationError("Not enough data for genuine and unknown trials")
    return TrialScores(np.array(own), np.array(other), np.array(within, bool), np.array(unknown))


@dataclass
class CalibrationResult:
    threshold: float
    scoring: str
    policy: str
    segment_sec: float | None
    metrics: dict
    per_method: dict
    min_speech_ratio: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_settings(self) -> dict:
        return {
            "threshold": round(self.threshold, 4),
            "scoring": self.scoring,
            "min_margin": 0.0,
            "min_speech_ratio": self.min_speech_ratio,
            "policy": self.policy,
            "segment_sec": self.segment_sec,
            "metrics": self.metrics,
            "calibrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }


def calibrate(units: dict[str, list[Unit]], segment_sec: float | None,
              policy: str = "far", target_far: float = 0.01,
              min_speech_ratio: float | None = config.MIN_SPEECH_RATIO) -> CalibrationResult:
    """Pick scoring method (lowest EER, ties -> centroid) and threshold by ``policy``.

    policy="far": lowest threshold with FAR <= target_far on unknown trials.
    policy="eer": threshold at the equal error rate.
    """
    if policy not in ("far", "eer"):
        raise ValueError("policy must be 'far' or 'eer'")
    per_method, trials = {}, {}
    for m in SCORING_METHODS:
        tr = collect_trials(units, m)
        eer, eer_t = tr.eer()
        trials[m] = tr
        per_method[m] = {"eer": eer, "eer_threshold": eer_t, "rank1_accuracy": tr.rank1_accuracy()}
    best = min(SCORING_METHODS, key=lambda m: (round(per_method[m]["eer"], 4), m != "centroid"))
    tr = trials[best]
    thr = per_method[best]["eer_threshold"] if policy == "eer" else tr.threshold_for_far(target_far)

    metrics = {
        "n_speakers": len(units),
        "n_genuine_trials": int(len(tr.genuine_own)),
        "n_unknown_trials": int(len(tr.unknown_best)),
        "eer": per_method[best]["eer"],
        "far": tr.far(thr), "frr": tr.frr(thr), "misid": tr.misid(thr),
        "rank1_accuracy": tr.rank1_accuracy(),
        "genuine_min": float(tr.genuine_own.min()), "genuine_median": float(np.median(tr.genuine_own)),
        "unknown_max": float(tr.unknown_best.max()), "unknown_median": float(np.median(tr.unknown_best)),
    }
    warnings = []
    if len(units) < 5:
        warnings.append(f"only {len(units)} speakers: FAR is estimated from very few distinct voices "
                        "and is likely optimistic; add more speakers (incl. non-enrolled ones)")
    if tr.genuine_within_file.any():
        warnings.append(f"{int(tr.genuine_within_file.sum())} genuine trials come from within-file splits "
                        "(same session) and are optimistic")
    if len(tr.unknown_best) and 1 / len(tr.unknown_best) > target_far and policy == "far":
        warnings.append(f"{len(tr.unknown_best)} unknown trials cannot resolve FAR={target_far:.1%}; "
                        f"resolution is {1 / len(tr.unknown_best):.1%}")
    if thr >= 1.0:
        warnings.append("no threshold reaches the FAR target; every query would be rejected")
    return CalibrationResult(thr, best, policy if policy == "eer" else f"far<={target_far}",
                             segment_sec, metrics, per_method, min_speech_ratio, warnings)
