"""Phase 2 unit tests: identification decisions and calibration math (no model)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from speaker_id import config
from speaker_id.calibration import TrialScores, Unit, calibrate, collect_trials
from speaker_id.identify import UNKNOWN_LABEL, Identifier
from speaker_id.profiles import l2_normalize
from speaker_id.store import SpeakerStore

DIM = 192
MODEL_INFO = {"name": "test", "embedding_dim": DIM, "sample_rate": 16000, "checkpoint_sha256": "abc"}


def make_store(tmp, rng, n_spk=3, n_samples=4, noise=0.3):
    store = SpeakerStore(Path(tmp) / "db.json", MODEL_INFO)
    centers = l2_normalize(rng.normal(size=(n_spk, DIM)))
    for c in centers:
        samples = c + noise * rng.normal(size=(n_samples, DIM)) / np.sqrt(DIM)
        store.add_speaker(samples * 250, [f"s{i}" for i in range(n_samples)])
    return store, centers


class IdentifierTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rng = np.random.default_rng(0)
        self.store, self.centers = make_store(self.tmp.name, self.rng)

    def tearDown(self):
        self.tmp.cleanup()

    def test_identifies_each_speaker(self):
        ident = Identifier(self.store.speakers.values(), threshold=0.5)
        for k, c in enumerate(self.centers):
            r = ident.identify(c * 123)  # scale must not matter
            self.assertTrue(r.accepted)
            self.assertEqual(r.label, f"Speaker {k + 1}")
            self.assertEqual(r.speaker_id, f"speaker_{k + 1}")
            self.assertGreater(r.margin, 0)
            self.assertEqual([m.label for m in r.ranking][0], r.label)

    def test_unknown_below_threshold(self):
        ident = Identifier(self.store.speakers.values(), threshold=0.5)
        r = ident.identify(self.rng.normal(size=DIM))  # random voice: ~0 similarity
        self.assertFalse(r.accepted)
        self.assertEqual(r.label, UNKNOWN_LABEL)
        self.assertIsNone(r.speaker_id)
        self.assertIn("below threshold", r.reason)
        self.assertEqual(len(r.ranking), 3)  # ranking still reported for diagnostics

    def test_threshold_boundary_is_inclusive(self):
        c = self.store.get("1").embeddings[0]  # a sample, so its score is < 1
        exact = float(Identifier(self.store.speakers.values(), threshold=0.0).score(c)[0])
        self.assertTrue(Identifier(self.store.speakers.values(), threshold=exact).identify(c).accepted)
        self.assertFalse(Identifier(self.store.speakers.values(), threshold=exact + 1e-4).identify(c).accepted)

    def test_ambiguous_margin_rejected(self):
        mix = self.store.get("1").centroid + self.store.get("2").centroid
        ident = Identifier(self.store.speakers.values(), threshold=0.1, min_margin=0.2)
        r = ident.identify(mix)
        self.assertFalse(r.accepted)
        self.assertIn("ambiguous", r.reason)

    def test_max_scoring_matches_manual(self):
        ident = Identifier(self.store.speakers.values(), threshold=0.0, scoring="max")
        q = self.rng.normal(size=DIM)
        qn = l2_normalize(q)
        expected = [max(e @ qn for e in s.embeddings) for s in self.store.speakers.values()]
        np.testing.assert_allclose(ident.score(q), expected, atol=1e-5)

    def test_no_speakers(self):
        r = Identifier([], threshold=0.3).identify(np.ones(DIM))
        self.assertEqual(r.label, UNKNOWN_LABEL)
        self.assertIn("no speakers", r.reason)

    def test_single_speaker_has_no_margin(self):
        s = next(iter(self.store.speakers.values()))
        r = Identifier([s], threshold=0.3).identify(s.centroid)
        self.assertTrue(r.accepted)
        self.assertIsNone(r.margin)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Identifier(self.store.speakers.values(), scoring="bogus")
        with self.assertRaises(ValueError):
            Identifier(self.store.speakers.values(), threshold=2.0)
        with self.assertRaises(ValueError):
            Identifier(self.store.speakers.values(), threshold=0.3).identify(np.ones(10))

    def test_uncalibrated_flag_and_from_store(self):
        ident = Identifier.from_store(self.store)
        self.assertFalse(ident.calibrated)
        self.assertEqual(ident.threshold, config.UNCALIBRATED_THRESHOLD)
        self.store.settings["calibration"] = {"threshold": 0.42, "scoring": "max"}
        self.store.save()
        reloaded = SpeakerStore(self.store.path, MODEL_INFO)
        ident = Identifier.from_store(reloaded)
        self.assertTrue(ident.calibrated)
        self.assertEqual((ident.threshold, ident.scoring), (0.42, "max"))
        self.assertEqual(Identifier.from_store(reloaded, threshold=0.6).threshold, 0.6)


class TrialMathTests(unittest.TestCase):
    def test_far_frr_misid(self):
        tr = TrialScores(genuine_own=np.array([0.8, 0.6, 0.3, 0.5]),
                         genuine_best_other=np.array([0.1, 0.7, 0.1, 0.2]),
                         genuine_within_file=np.zeros(4, bool),
                         unknown_best=np.array([0.1, 0.2, 0.45]))
        self.assertAlmostEqual(tr.far(0.4), 1 / 3)
        # 0.6 loses to 0.7 (misid); 0.3 below threshold -> 2/4 not correctly identified
        self.assertAlmostEqual(tr.frr(0.4), 0.5)
        self.assertAlmostEqual(tr.misid(0.4), 0.25)
        self.assertAlmostEqual(tr.rank1_accuracy(), 0.75)

    def test_threshold_for_far_takes_gap_midpoint(self):
        tr = TrialScores(np.array([0.5, 0.7]), np.array([0.0, 0.0]), np.zeros(2, bool), np.array([0.1, 0.3]))
        self.assertAlmostEqual(tr.threshold_for_far(0.0), 0.4)   # between 0.3 and 0.5
        self.assertEqual(tr.far(tr.threshold_for_far(0.0)), 0.0)
        # allowing 50% FAR lets the 0.3 impostor through -> midpoint of 0.1 and 0.3
        self.assertAlmostEqual(tr.threshold_for_far(0.5), 0.2)

    def test_eer_separable_is_zero(self):
        tr = TrialScores(np.array([0.5, 0.7]), np.array([0.0, 0.0]), np.zeros(2, bool), np.array([0.1, 0.3]))
        eer, t = tr.eer()
        self.assertEqual(eer, 0.0)
        self.assertEqual((tr.far(t), tr.frr(t)), (0.0, 0.0))

    def test_eer_overlapping(self):
        rng = np.random.default_rng(0)
        g, u = rng.normal(0.6, 0.1, 2000), rng.normal(0.3, 0.1, 2000)
        tr = TrialScores(g, np.full_like(g, -1), np.zeros(len(g), bool), u)
        eer, t = tr.eer()
        # Two unit-variance-0.1 Gaussians 0.3 apart: EER = Phi(-1.5) ~ 6.7%, at t ~ 0.45
        self.assertAlmostEqual(eer, 0.067, delta=0.015)
        self.assertAlmostEqual(t, 0.45, delta=0.02)


class CalibrationProtocolTests(unittest.TestCase):
    def _units(self, rng, n_spk, files_per_spk, noise):
        centers = l2_normalize(rng.normal(size=(n_spk, DIM)))
        units = {}
        for s, c in enumerate(centers):
            us = []
            for f in range(files_per_spk):
                v = lambda: c + noise * rng.normal(size=DIM) / np.sqrt(DIM)
                us.append(Unit(f"p{s}", f"p{s}/f{f}", v(), [v(), v()], ["a", "b"], False))
            units[f"p{s}"] = us
        return units

    def test_trial_counts_and_leakage_free(self):
        rng = np.random.default_rng(1)
        units = self._units(rng, n_spk=3, files_per_spk=3, noise=0.5)
        tr = collect_trials(units, "centroid")
        # genuine: every window of every unit once; unknown: every window once
        self.assertEqual(len(tr.genuine_own), 3 * 3 * 2)
        self.assertEqual(len(tr.unknown_best), 3 * 3 * 2)

    def test_well_separated_speakers_calibrate_cleanly(self):
        rng = np.random.default_rng(2)
        units = self._units(rng, n_spk=5, files_per_spk=3, noise=0.5)
        res = calibrate(units, 3.0)
        self.assertEqual(res.metrics["far"], 0.0)
        self.assertEqual(res.metrics["frr"], 0.0)
        self.assertGreater(res.threshold, res.metrics["unknown_max"])
        self.assertLess(res.threshold, res.metrics["genuine_min"])
        s = res.to_settings()
        self.assertEqual(set(s) >= {"threshold", "scoring", "segment_sec", "min_speech_ratio"}, True)

    def test_few_speakers_warned(self):
        rng = np.random.default_rng(3)
        res = calibrate(self._units(rng, n_spk=3, files_per_spk=2, noise=0.5), 3.0)
        self.assertTrue(any("speakers" in w for w in res.warnings))

    def test_single_unit_speaker_used_only_as_unknown(self):
        rng = np.random.default_rng(4)
        units = self._units(rng, n_spk=3, files_per_spk=2, noise=0.5)
        units["p2"] = units["p2"][:1]
        tr = collect_trials(units, "centroid")
        self.assertEqual(len(tr.genuine_own), 2 * 2 * 2)          # p0, p1 only
        self.assertEqual(len(tr.unknown_best), (2 + 2 + 1) * 2)   # all speakers


if __name__ == "__main__":
    unittest.main()
