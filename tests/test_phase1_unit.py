"""Fast unit tests (no model needed): audio helpers, profile math, store."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from speaker_id import config
from speaker_id.audio import check_quality, segment
from speaker_id.profiles import compute_centroid, cosine, l2_normalize, profile_stats
from speaker_id.store import SpeakerStore, StoreError

SR = 16_000
DIM = 192
MODEL_INFO = {"name": "test", "embedding_dim": DIM, "sample_rate": SR, "checkpoint_sha256": "abc"}


def tone(sec, amp=0.1, sr=SR):
    t = np.arange(int(sec * sr)) / sr
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class AudioTests(unittest.TestCase):
    def test_segment_lengths_and_remainder(self):
        segs = segment(np.zeros(int(7.5 * SR), np.float32), SR, 3.0)
        self.assertEqual([len(s) for s in segs], [3 * SR, 3 * SR, int(1.5 * SR)])

    def test_segment_drops_short_remainder(self):
        segs = segment(np.zeros(int(6.5 * SR), np.float32), SR, 3.0)
        self.assertEqual(len(segs), 2)

    def test_segment_short_signal(self):
        self.assertEqual(len(segment(np.zeros(int(2.0 * SR), np.float32), SR, 3.0)), 1)
        self.assertEqual(segment(np.zeros(int(0.5 * SR), np.float32), SR, 3.0), [])

    def test_segment_overlap(self):
        segs = segment(np.zeros(5 * SR, np.float32), SR, 2.0, hop_sec=1.0)
        self.assertEqual(len(segs), 4)

    def test_quality_silence_rejected(self):
        rep = check_quality(np.full(3 * SR, 1e-4, np.float32), SR)
        self.assertFalse(rep.ok)
        self.assertIn("no speech", rep.errors[0])

    def test_quality_short_rejected_and_warned(self):
        self.assertFalse(check_quality(tone(0.5), SR).ok)
        rep = check_quality(tone(1.5), SR)
        self.assertTrue(rep.ok)
        self.assertTrue(any("short" in w for w in rep.warnings))

    def test_quality_clipping_warned(self):
        rep = check_quality(np.clip(tone(3, amp=2.0), -1, 1), SR)
        self.assertTrue(rep.ok)
        self.assertTrue(any("clipping" in w for w in rep.warnings))

    def test_quality_mostly_silence_warned(self):
        x = np.concatenate([tone(0.8), np.zeros(int(2.2 * SR), np.float32)])
        rep = check_quality(x, SR)
        self.assertTrue(rep.ok)
        self.assertLess(rep.speech_ratio, config.MIN_SPEECH_RATIO)
        self.assertTrue(any("mostly silence" in w for w in rep.warnings))
        self.assertGreater(check_quality(tone(3), SR).speech_ratio, 0.95)

    def test_quality_is_gain_invariant(self):
        """A quiet mic (-40 dB) must be judged like a loud one: same ratio, no error."""
        rng = np.random.default_rng(0)
        x = np.concatenate([tone(1.5), np.zeros(int(1.5 * SR), np.float32)])
        x = x + 1e-3 * rng.normal(size=len(x)).astype(np.float32)
        loud, quiet = check_quality(x, SR), check_quality(x * 0.01, SR)
        self.assertTrue(loud.ok and quiet.ok)
        self.assertAlmostEqual(loud.speech_ratio, quiet.speech_ratio, places=6)

    def test_noise_only_segment_rejected_with_file_floor(self):
        rng = np.random.default_rng(0)
        noise = (1e-3 * rng.normal(size=3 * SR)).astype(np.float32)
        rep = check_quality(noise, SR, noise_floor=-62.0)
        self.assertFalse(rep.ok)

    def test_quality_nan_rejected(self):
        x = tone(3)
        x[100] = np.nan
        self.assertFalse(check_quality(x, SR).ok)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_centroid_is_unit_and_scale_invariant(self):
        base = self.rng.normal(size=DIM)
        # Same direction, wildly different norms: centroid must equal the direction.
        c = compute_centroid(np.stack([base * 1, base * 500, base * 0.01]))
        self.assertAlmostEqual(float(np.linalg.norm(c)), 1.0, places=5)
        self.assertAlmostEqual(cosine(c, base), 1.0, places=5)

    def test_norm_not_dominating(self):
        a, b = l2_normalize(self.rng.normal(size=(2, DIM)))
        c = compute_centroid(np.stack([a * 1000, b]))
        self.assertAlmostEqual(cosine(c, a), cosine(c, b), places=5)

    def test_outlier_flagged(self):
        spk = self.rng.normal(size=DIM)
        samples = [spk + 0.3 * self.rng.normal(size=DIM) for _ in range(4)]
        samples.append(self.rng.normal(size=DIM))  # unrelated vector
        st = profile_stats(np.stack(samples))
        self.assertEqual(st.outlier_indices, [4])
        self.assertTrue(st.warnings)

    def test_single_sample_stats(self):
        st = profile_stats(self.rng.normal(size=(1, DIM)))
        self.assertIsNone(st.mean_pairwise_similarity)
        self.assertTrue(any("recommended" in w for w in st.warnings))

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            compute_centroid(np.zeros((0, DIM)))


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "db" / "speakers.json"
        self.rng = np.random.default_rng(1)

    def tearDown(self):
        self.tmp.cleanup()

    def emb(self, n=3):
        return self.rng.normal(size=(n, DIM)).astype(np.float32) * 300

    def test_roundtrip(self):
        s = SpeakerStore(self.path, MODEL_INFO)
        spk, _ = s.add_speaker(self.emb(3), ["a", "b", "c"], name="Alice")
        s.save()
        s2 = SpeakerStore(self.path, MODEL_INFO)
        r = s2.get("Speaker 1")
        self.assertEqual((r.id, r.name, r.sources), ("speaker_1", "Alice", ["a", "b", "c"]))
        np.testing.assert_allclose(r.centroid, spk.centroid, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(r.embeddings, axis=1), 1.0, atol=1e-5)

    def test_labels_sequential_and_not_reused(self):
        s = SpeakerStore(self.path, MODEL_INFO)
        s.add_speaker(self.emb(), list("abc"))
        s.add_speaker(self.emb(), list("abc"))
        s.remove("speaker_2")
        s.save()
        s = SpeakerStore(self.path, MODEL_INFO)
        spk, _ = s.add_speaker(self.emb(), list("abc"))
        self.assertEqual(spk.label, "Speaker 3")

    def test_lookup_variants(self):
        s = SpeakerStore(self.path, MODEL_INFO)
        s.add_speaker(self.emb(), list("abc"), name="Bob")
        for key in ("speaker_1", "Speaker 1", "speaker 1", "1", "bob"):
            self.assertEqual(s.get(key).id, "speaker_1")
        with self.assertRaises(StoreError):
            s.get("2")

    def test_add_samples_updates_centroid(self):
        s = SpeakerStore(self.path, MODEL_INFO)
        spk, _ = s.add_speaker(self.emb(2), ["a", "b"])
        before = spk.centroid.copy()
        spk, _ = s.add_samples("1", self.emb(2), ["c", "d"])
        self.assertEqual(spk.stats["num_samples"], 4)
        self.assertFalse(np.allclose(before, spk.centroid))

    def test_duplicate_name_rejected(self):
        s = SpeakerStore(self.path, MODEL_INFO)
        s.add_speaker(self.emb(), list("abc"), name="Alice")
        with self.assertRaises(StoreError):
            s.add_speaker(self.emb(), list("abc"), name="Alice")

    def test_bad_inputs_rejected(self):
        s = SpeakerStore(self.path, MODEL_INFO)
        with self.assertRaises(StoreError):
            s.add_speaker(np.zeros((2, 10)), ["a", "b"])           # wrong dim
        with self.assertRaises(StoreError):
            s.add_speaker(self.emb(2), ["a"])                       # length mismatch
        bad = self.emb(1)
        bad[0, 0] = np.nan
        with self.assertRaises(StoreError):
            s.add_speaker(bad, ["a"])

    def test_model_mismatch_rejected(self):
        s = SpeakerStore(self.path, MODEL_INFO)
        s.add_speaker(self.emb(), list("abc"))
        s.save()
        with self.assertRaises(StoreError):
            SpeakerStore(self.path, {**MODEL_INFO, "checkpoint_sha256": "other"})

    def test_corrupt_and_schema_rejected(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{not json")
        with self.assertRaises(StoreError):
            SpeakerStore(self.path, MODEL_INFO)
        self.path.write_text(json.dumps({"schema_version": 999}))
        with self.assertRaises(StoreError):
            SpeakerStore(self.path, MODEL_INFO)

    def test_save_leaves_no_temp_files(self):
        s = SpeakerStore(self.path, MODEL_INFO)
        s.add_speaker(self.emb(), list("abc"))
        s.save()
        s.save()
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["speakers.json"])

    def test_json_is_plain_for_android(self):
        s = SpeakerStore(self.path, MODEL_INFO)
        s.add_speaker(self.emb(), list("abc"))
        s.save()
        d = json.loads(self.path.read_text())
        self.assertEqual(d["schema_version"], config.DB_SCHEMA_VERSION)
        self.assertEqual(len(d["speakers"][0]["centroid"]), DIM)
        self.assertIsInstance(d["speakers"][0]["centroid"][0], float)


if __name__ == "__main__":
    unittest.main()
