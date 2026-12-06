"""Export ECAPA-TDNN to ONNX, validate it against SpeechBrain, write Android assets.

    python export/export_onnx.py [--out export/build] [--audio audio] [--db speakers/speakers.json]

Outputs (in --out):
  ecapa_embedding.onnx   waveform [1, N] float32 16 kHz -> embedding [1, 192]
  ecapa_embedding.json   I/O contract, fingerprints, parity + latency results
  golden/*.wav, golden.json
                         16-bit PCM test clips + expected embeddings, so the
                         Android app can verify it reproduces these numbers
  calibration.json       threshold / window / speech gate from the speaker DB
                         (the app's starting operating point)

The script exits non-zero if any parity check fails, so a broken model is
never handed to the app.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("SB_LOG_LEVEL", "WARNING")

from speaker_id import config  # noqa: E402
from speaker_id.profiles import cosine  # noqa: E402

log = logging.getLogger("export")

OPSET = 17
MIN_COSINE = 0.9999        # required ONNX-vs-SpeechBrain agreement per embedding
GOLDEN_SECONDS = (1.0, 3.0, 5.0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export(embedder, out_path: Path) -> None:
    import torch
    from ecapa_onnx import WaveformToEmbedding

    model = WaveformToEmbedding(embedder._model).eval()
    dummy = torch.zeros(1, 3 * embedder.sample_rate)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tracer chatter; correctness is validated below
        torch.onnx.export(model, (dummy,), str(out_path), input_names=["waveform"], output_names=["embedding"],
                          dynamic_axes={"waveform": {1: "num_samples"}}, opset_version=OPSET, dynamo=False)
    import onnx
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    ops = sorted({n.op_type for n in m.graph.node})
    log.info("Exported %s (%.1f MB), ops: %s", out_path.name, out_path.stat().st_size / 2**20, ", ".join(ops))


def make_session(path: Path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def onnx_embed(sess, wav: np.ndarray) -> np.ndarray:
    return sess.run(None, {"waveform": wav[None].astype(np.float32)})[0][0]


def collect_test_waveforms(embedder, audio_dir: Path, seed: int = 0) -> list[tuple[str, np.ndarray]]:
    """Whole files, every 3 s window, and random-length crops (1-10 s)."""
    from speaker_id.audio import segment
    sr = embedder.sample_rate
    rng = np.random.default_rng(seed)
    out = []
    for f in sorted(audio_dir.glob("*/*.wav")):
        wav = embedder.load_file(f)
        name = f"{f.parent.name}/{f.name}"
        out.append((name, wav))
        out += [(f"{name}#{i}", w) for i, w in enumerate(segment(wav, sr, config.DEFAULT_TEST_SEGMENT_SEC))]
        for _ in range(2):
            n = int(rng.uniform(1.0, min(10.0, len(wav) / sr)) * sr)
            start = int(rng.integers(0, len(wav) - n + 1))
            out.append((f"{name}[rand {n / sr:.2f}s]", wav[start:start + n]))
    return out


def validate(embedder, sess, waves, db_path: Path | None) -> dict:
    cosines, worst = [], ("", 1.0)
    torch_embs, onnx_embs = [], []
    for name, w in waves:
        a, b = embedder.embed(w), onnx_embed(sess, w)
        c = cosine(a, b)
        cosines.append(c)
        torch_embs.append(a)
        onnx_embs.append(b)
        if c < worst[1]:
            worst = (name, c)
    res = {"n_waveforms": len(waves), "min_cosine": float(min(cosines)),
           "mean_cosine": float(np.mean(cosines)), "worst": worst[0]}

    if db_path and db_path.exists():
        from speaker_id.identify import Identifier
        from speaker_id.store import SpeakerStore
        store = SpeakerStore(db_path, embedder.model_info())
        if len(store):
            ident = Identifier.from_store(store)
            pairs = [(ident.identify(a), ident.identify(b)) for a, b in zip(torch_embs, onnx_embs)]
            diffs = [n for (n, _), (x, y) in zip(waves, pairs) if x.label != y.label]
            res["identification_agreement"] = 1 - len(diffs) / len(pairs)
            res["identification_mismatches"] = diffs
            res["max_score_diff"] = float(max(abs(x.score - y.score) for x, y in pairs))
    return res


def latency(embedder, sess, sr: int, seconds=(1.0, 3.0), reps: int = 10) -> dict:
    rng = np.random.default_rng(1)
    out = {}
    for s in seconds:
        w = (0.05 * rng.normal(size=int(s * sr))).astype(np.float32)
        for name, fn in (("onnxruntime", lambda: onnx_embed(sess, w)), ("pytorch", lambda: embedder.embed(w))):
            fn()  # warm-up
            t = []
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                t.append((time.perf_counter() - t0) * 1000)
            out[f"{name}_{s:g}s_ms"] = round(float(np.median(t)), 1)
    return out


def write_golden(embedder, sess, audio_dir: Path, out_dir: Path, db_path: Path | None = None) -> list[dict]:
    """Golden clips are stored as 16-bit PCM (what Android's AudioRecord gives),
    and expected embeddings are computed from the *quantised* samples so the
    app can reproduce them exactly.

    Each clip also carries the Python quality-gate numbers and, when a speaker
    DB exists, the Python identification decision plus a copy of that DB, so
    the Kotlin port can be checked against Python end to end."""
    import soundfile as sf
    from speaker_id.audio import check_quality
    ident, reference_db = None, None
    if db_path and db_path.exists():
        from speaker_id.identify import Identifier
        from speaker_id.store import SpeakerStore
        store = SpeakerStore(db_path, embedder.model_info())
        if len(store):
            ident = Identifier.from_store(store)
            reference_db = json.loads(db_path.read_text(encoding="utf-8"))
    gdir = out_dir / "golden"
    gdir.mkdir(parents=True, exist_ok=True)
    sr = embedder.sample_rate
    entries = []
    for spk_dir in sorted(p for p in audio_dir.iterdir() if p.is_dir()):
        # longest recording, so the 5 s clip is really 5 s
        wav = max((embedder.load_file(f) for f in sorted(spk_dir.glob("*.wav"))), key=len)
        for sec in GOLDEN_SECONDS:
            n = min(len(wav), int(sec * sr))
            pcm = np.clip(np.round(wav[:n] * 32768), -32768, 32767).astype(np.int16)
            name = f"{spk_dir.name}_{sec:g}s.wav"
            sf.write(str(gdir / name), pcm, sr, subtype="PCM_16")
            x = pcm.astype(np.float32) / 32768.0
            e_onnx = onnx_embed(sess, x)
            q = check_quality(x, sr)
            entry = {"file": f"golden/{name}", "num_samples": int(n), "speaker_folder": spk_dir.name,
                     "embedding": [float(v) for v in e_onnx],
                     "embedding_pytorch": [float(v) for v in embedder.embed(x)],
                     "quality": {"speech_ratio": q.speech_ratio, "noise_floor_dbfs": q.noise_floor_dbfs,
                                 "speech_level_dbfs": q.speech_level_dbfs, "peak": q.peak,
                                 "ok": q.ok}}
            if ident is not None:
                r = ident.identify(e_onnx)
                entry["expected"] = {"label": r.label, "score": r.score, "accepted": r.accepted}
            entries.append(entry)
    (out_dir / "golden.json").write_text(json.dumps(
        {"pcm_to_float": "sample_int16 / 32768.0", "sample_rate": sr,
         "tolerance_min_cosine": MIN_COSINE, "clips": entries,
         "reference_db": reference_db}, indent=1), encoding="utf-8")
    return entries


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "export" / "build"))
    p.add_argument("--audio", default=str(ROOT / "audio"))
    p.add_argument("--db", default=str(config.DEFAULT_DB_PATH), help="speaker DB for decision-agreement check")
    p.add_argument("--skip-latency", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from speaker_id.embedder import ECAPAEmbedder
    emb = ECAPAEmbedder()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "ecapa_embedding.onnx"

    export(emb, onnx_path)
    sess = make_session(onnx_path)

    waves = collect_test_waveforms(emb, Path(args.audio))
    val = validate(emb, sess, waves, Path(args.db))
    log.info("Parity on %d waveforms: min cosine %.7f (worst: %s), mean %.7f",
             val["n_waveforms"], val["min_cosine"], val["worst"], val["mean_cosine"])
    if "identification_agreement" in val:
        log.info("Identification agreement: %.1f%% (max score diff %.2e)",
                 100 * val["identification_agreement"], val["max_score_diff"])

    ok = val["min_cosine"] >= MIN_COSINE and val.get("identification_agreement", 1.0) == 1.0
    lat = {} if args.skip_latency else latency(emb, sess, emb.sample_rate)
    if lat:
        log.info("Latency (median, this PC): %s", lat)

    golden = write_golden(emb, sess, Path(args.audio), out, Path(args.db))
    gmin = min(cosine(g["embedding"], g["embedding_pytorch"]) for g in golden)
    ok = ok and gmin >= MIN_COSINE

    meta = {
        "model": config.MODEL_NAME,
        "file": onnx_path.name,
        "onnx_sha256": sha256(onnx_path),
        "checkpoint_sha256": emb.fingerprint,
        "opset": OPSET,
        "input": {"name": "waveform", "dtype": "float32", "shape": [1, "num_samples"],
                  "sample_rate": emb.sample_rate, "channels": 1, "range": "[-1, 1] (int16 / 32768)",
                  "min_samples": int(config.MIN_AUDIO_SEC * emb.sample_rate)},
        "output": {"name": "embedding", "dtype": "float32", "shape": [1, emb.embedding_dim],
                   "note": "raw embedding; L2-normalise and compare with cosine similarity"},
        "includes": "fbank (80 mel, 25ms/10ms, top_db 80) + sentence mean norm + ECAPA-TDNN",
        "parity": val, "parity_golden_min_cosine": gmin, "latency_ms": lat,
    }
    (out / "ecapa_embedding.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    cal = None
    if Path(args.db).exists():
        from speaker_id.store import SpeakerStore
        cal = SpeakerStore(Path(args.db), emb.model_info()).settings.get("calibration")
    if cal:
        (out / "calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
        log.info("Wrote calibration.json (threshold %.3f, window %ss)", cal["threshold"], cal.get("segment_sec"))
    else:
        log.warning("No calibration in %s; the app will fall back to its built-in default", args.db)
    log.info("Wrote %s, metadata and %d golden clips to %s", onnx_path.name, len(golden), out)

    if not ok:
        log.error("PARITY CHECK FAILED - do not ship this model")
        return 1
    log.info("All parity checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
