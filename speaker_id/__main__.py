"""Command-line interface.

    python -m speaker_id enroll   --files a.wav b.wav [--name Alice] [--segment-sec 3]
    python -m speaker_id add-samples SPEAKER --files c.wav [--segment-sec 3]
    python -m speaker_id list
    python -m speaker_id remove SPEAKER
    python -m speaker_id calibrate --data audio [--segment-sec 3] [--policy far --target-far 0.01] [--apply]
    python -m speaker_id identify --files x.wav [--segment-sec 3] [--threshold T]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from . import config


def _open(args):
    from .embedder import ECAPAEmbedder
    from .store import SpeakerStore
    emb = ECAPAEmbedder(args.model_dir)
    return emb, SpeakerStore(args.db, emb.model_info())


def _report(batch) -> None:
    for w in batch.warnings:
        print(f"  warning: {w}")
    for s in batch.skipped:
        print(f"  skipped: {s}")


def _print_profile(spk, warnings) -> None:
    st = spk.stats
    print(f"{spk.display}: {st['num_samples']} sample(s)", end="")
    if st["mean_pairwise_similarity"] is not None:
        print(f", consistency mean={st['mean_pairwise_similarity']:.3f} min={st['min_pairwise_similarity']:.3f}", end="")
    print()
    for w in warnings:
        print(f"  warning: {w}")


def cmd_enroll(args) -> int:
    from .enrollment import collect_embeddings
    emb, store = _open(args)
    batch = collect_embeddings(emb, args.files, args.segment_sec)
    _report(batch)
    if not batch.embeddings:
        print("error: no usable audio; speaker not enrolled", file=sys.stderr)
        return 2
    spk, warnings = store.add_speaker(batch.embeddings, batch.sources, name=args.name)
    store.save()
    print("Enrolled ", end="")
    _print_profile(spk, warnings)
    return 0


def cmd_add_samples(args) -> int:
    from .enrollment import collect_embeddings
    emb, store = _open(args)
    spk = store.get(args.speaker)
    batch = collect_embeddings(emb, args.files, args.segment_sec)
    _report(batch)
    if not batch.embeddings:
        print("error: no usable audio; nothing added", file=sys.stderr)
        return 2
    spk, warnings = store.add_samples(spk.id, batch.embeddings, batch.sources)
    store.save()
    print("Updated ", end="")
    _print_profile(spk, warnings)
    return 0


def cmd_list(args) -> int:
    _, store = _open(args)
    if not len(store):
        print(f"No speakers enrolled ({args.db})")
        return 0
    for spk in store.speakers.values():
        _print_profile(spk, [])
    cal = store.settings.get("calibration")
    if cal:
        m = cal.get("metrics", {})
        print(f"Calibration: threshold={cal['threshold']:.3f} scoring={cal['scoring']} "
              f"window={cal.get('segment_sec')}s EER={m.get('eer', float('nan')):.1%} "
              f"({m.get('n_speakers')} speakers, {cal.get('calibrated_at')})")
    else:
        print(f"Calibration: none (uncalibrated default {config.UNCALIBRATED_THRESHOLD} would be used)")
    return 0


def cmd_remove(args) -> int:
    _, store = _open(args)
    spk = store.remove(args.speaker)
    store.save()
    print(f"Removed {spk.display}")
    return 0


def cmd_calibrate(args) -> int:
    from .calibration import build_units, calibrate, discover
    emb, store = _open(args)
    data = discover(args.data)
    print("Data: " + ", ".join(f"{k} ({len(v)} file{'s' if len(v) != 1 else ''})" for k, v in data.items()))
    gate = None if args.no_speech_gate else config.MIN_SPEECH_RATIO
    excluded: list[str] = []
    seg = args.segment_sec or None  # 0 -> whole recordings
    units = build_units(emb, data, seg, min_speech_ratio=gate, excluded=excluded)
    res = calibrate(units, seg, policy=args.policy, target_far=args.target_far, min_speech_ratio=gate)
    m = res.metrics
    win = f"{seg}s windows" if seg else "whole recordings"
    print(f"\nTrials ({win}): {m['n_genuine_trials']} genuine, {m['n_unknown_trials']} unknown-speaker")
    if excluded:
        print(f"Excluded by speech gate (<{gate:.0%} active): {', '.join(excluded)}")
    for meth, pm in res.per_method.items():
        print(f"  scoring={meth:8s} EER={pm['eer']:.1%} (thr {pm['eer_threshold']:.3f})  rank-1 acc={pm['rank1_accuracy']:.1%}")
    print(f"\nSelected: scoring={res.scoring}  threshold={res.threshold:.3f}  policy={res.policy}")
    print(f"  FAR (unknown accepted)       = {m['far']:.1%}")
    print(f"  FRR (genuine not identified) = {m['frr']:.1%}")
    print(f"  Misidentification            = {m['misid']:.1%}")
    print(f"  genuine scores  min={m['genuine_min']:.3f} median={m['genuine_median']:.3f}")
    print(f"  unknown scores  median={m['unknown_median']:.3f} max={m['unknown_max']:.3f}")
    for w in res.warnings:
        print(f"  warning: {w}")
    if args.apply:
        store.settings["calibration"] = res.to_settings()
        store.save()
        print(f"\nSaved calibration to {store.path}")
    else:
        print("\n(dry run; pass --apply to store this calibration in the speaker database)")
    return 0


def cmd_identify(args) -> int:
    from .audio import check_quality, noise_floor_dbfs, segment
    from .identify import Identifier
    emb, store = _open(args)
    if not len(store):
        print("error: no speakers enrolled", file=sys.stderr)
        return 2
    ident = Identifier.from_store(store, threshold=args.threshold)
    gate = store.settings.get("calibration", {}).get("min_speech_ratio", config.MIN_SPEECH_RATIO)
    if args.segment_sec is None:  # default: the window the threshold was calibrated for
        seg = store.settings.get("calibration", {}).get("segment_sec")
    else:
        seg = args.segment_sec or None  # 0 -> whole file
    print(f"threshold={ident.threshold:.3f} ({'calibrated' if ident.calibrated else 'UNCALIBRATED default'}), "
          f"scoring={ident.scoring}, windows={f'{seg}s' if seg else 'whole file'}")
    sr = emb.sample_rate
    for f in args.files:
        wav = emb.load_file(f)
        floor = noise_floor_dbfs(wav, sr)
        pieces = segment(wav, sr, seg) if seg else [wav]
        for i, w in enumerate(pieces):
            tag = f"{f}#{i} [{i * seg:.1f}s]" if seg else f
            q = check_quality(w, sr, noise_floor=floor)
            if not q.ok or (gate is not None and q.speech_ratio < gate):
                print(f"{tag}: (skipped: {'; '.join(q.errors) or f'only {q.speech_ratio:.0%} speech'})")
                continue
            r = ident.identify(emb.embed(w))
            print(f"{tag}: {r}")
            if args.verbose:
                print("    " + ", ".join(f"{mt.label}={mt.score:.3f}" for mt in r.ranking))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="speaker_id", description="Offline speaker identification")
    p.add_argument("--db", default=str(config.DEFAULT_DB_PATH), help="speaker database JSON")
    p.add_argument("--model-dir", default=str(config.DEFAULT_MODEL_DIR))
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("enroll", help="register a new speaker")
    e.add_argument("--files", nargs="+", required=True)
    e.add_argument("--name", help="optional human-readable name")
    e.add_argument("--segment-sec", type=float, default=None,
                   help="split recordings into windows of this length (one embedding each)")
    e.set_defaults(func=cmd_enroll)

    a = sub.add_parser("add-samples", help="add recordings to an existing speaker")
    a.add_argument("speaker", help='id, label, index or name (e.g. "1", "Speaker 1")')
    a.add_argument("--files", nargs="+", required=True)
    a.add_argument("--segment-sec", type=float, default=None)
    a.set_defaults(func=cmd_add_samples)

    sub.add_parser("list", help="list enrolled speakers").set_defaults(func=cmd_list)

    c = sub.add_parser("calibrate", help="measure FAR/FRR on labelled data and choose threshold")
    c.add_argument("--data", required=True, help="folder with one sub-folder of recordings per speaker")
    c.add_argument("--segment-sec", type=float, default=config.DEFAULT_TEST_SEGMENT_SEC,
                   help="test window length; should match the live window (0 = whole recordings)")
    c.add_argument("--policy", choices=["far", "eer"], default="far")
    c.add_argument("--target-far", type=float, default=0.01)
    c.add_argument("--no-speech-gate", action="store_true", help="also score mostly-silent windows")
    c.add_argument("--apply", action="store_true", help="store the result in the speaker database")
    c.set_defaults(func=cmd_calibrate)

    i = sub.add_parser("identify", help="identify the speaker in audio files")
    i.add_argument("--files", nargs="+", required=True)
    i.add_argument("--segment-sec", type=float, default=None,
                   help="identify each window separately; 0 = whole file (default: calibrated window)")
    i.add_argument("--threshold", type=float, default=None, help="override the calibrated threshold")
    i.set_defaults(func=cmd_identify)

    r = sub.add_parser("remove", help="delete a speaker")
    r.add_argument("speaker")
    r.set_defaults(func=cmd_remove)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    # SpeechBrain sets its own logger levels from SB_LOG_LEVEL at import time.
    os.environ.setdefault("SB_LOG_LEVEL", "INFO" if args.verbose else "WARNING")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    from .audio import AudioError
    from .embedder import ModelError
    from .calibration import CalibrationError
    from .store import StoreError
    try:
        return args.func(args)
    except (AudioError, ModelError, StoreError, CalibrationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
