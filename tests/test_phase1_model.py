"""Integration tests against the real local ECAPA-TDNN model.

Network access is blocked for the whole module so any attempt to reach the
internet fails the tests. Skipped if the model or audio is absent.
"""

import socket
import tempfile
import unittest
from pathlib import Path

import numpy as np

from speaker_id import config
from speaker_id.profiles import cosine

AUDIO = config.PROJECT_ROOT / "audio"
P1A, P1B = AUDIO / "person1" / "testfile1.wav", AUDIO / "person1" / "testfile2.wav"
P2 = AUDIO / "person2" / "testfile3.wav"
HAVE_ASSETS = config.DEFAULT_MODEL_DIR.is_dir() and all(p.is_file() for p in (P1A, P1B, P2))

_orig = {}


def _sb_load(emb, path):
    """SpeechBrain's own Pretrained.load_audio minus its path fetching, which
    mangles absolute Windows paths ("C:" is parsed as a source prefix)."""
    from speechbrain.dataio import audio_io
    sig, sr = audio_io.load(str(path), channels_first=False)
    return emb._model.audio_normalizer(sig, sr)


def _blocked(*a, **k):
    raise AssertionError("Network access attempted during offline test")


def setUpModule():
    _orig["connect"], _orig["cc"] = socket.socket.connect, socket.create_connection
    socket.socket.connect = _blocked
    socket.create_connection = _blocked


def tearDownModule():
    socket.socket.connect, socket.create_connection = _orig["connect"], _orig["cc"]


@unittest.skipUnless(HAVE_ASSETS, "model or reference audio missing")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from speaker_id.embedder import ECAPAEmbedder
        cls.emb = ECAPAEmbedder()

    def test_model_contract(self):
        self.assertEqual(self.emb.sample_rate, 16_000)
        self.assertEqual(self.emb.embedding_dim, 192)
        self.assertEqual(len(self.emb.fingerprint), 64)

    def test_prepare_matches_speechbrain_loader(self):
        """Our file/live preprocessing path must equal SpeechBrain's own load_audio."""
        ours = self.emb.load_file(P1A)
        theirs = _sb_load(self.emb, P1A).numpy()
        self.assertEqual(ours.shape, theirs.shape)
        np.testing.assert_allclose(ours, theirs, atol=1e-6)

    def test_scores_match_speechbrain_verify(self):
        """Cosine on our embeddings must reproduce SpeechBrain's verify_files score."""
        for a, b in ((P1A, P1B), (P1A, P2)):
            m = self.emb._model
            ref, _ = m.verify_batch(_sb_load(self.emb, a).unsqueeze(0), _sb_load(self.emb, b).unsqueeze(0))
            self.assertAlmostEqual(cosine(self.emb.embed_file(a), self.emb.embed_file(b)), float(ref), places=4)

    def test_embedding_deterministic(self):
        w = self.emb.load_file(P1A)
        np.testing.assert_array_equal(self.emb.embed(w), self.emb.embed(w))

    def test_rejects_bad_input(self):
        from speaker_id.audio import AudioError
        with self.assertRaises(AudioError):
            self.emb.embed(np.zeros(1000, np.float32))
        with self.assertRaises(AudioError):
            self.emb.embed(np.zeros((16000, 2), np.float32))
        with self.assertRaises(AudioError):
            self.emb.embed_file(AUDIO / "does_not_exist.wav")

    def test_enrollment_end_to_end(self):
        """Enroll both speakers, persist, reload; profiles must separate speakers.

        Held-out check: person1 is enrolled from testfile2 only and testfile1 is
        scored against both profiles; person2 is enrolled from the first 4 s of
        testfile3 and the remainder is held out.
        """
        from speaker_id.enrollment import collect_embeddings
        from speaker_id.store import SpeakerStore

        sr = self.emb.sample_rate
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "speakers.json"
            store = SpeakerStore(db, self.emb.model_info())

            b1 = collect_embeddings(self.emb, [P1B], segment_sec=2.5)
            self.assertGreaterEqual(len(b1.embeddings), 2)
            s1, _ = store.add_speaker(b1.embeddings, b1.sources)

            w2 = self.emb.load_file(P2)
            enroll2, held2 = w2[: 4 * sr], w2[4 * sr:]
            e2 = [self.emb.embed(enroll2[: 2 * sr]), self.emb.embed(enroll2[2 * sr:])]
            s2, _ = store.add_speaker(np.stack(e2), ["p2[0-2s]", "p2[2-4s]"])
            store.save()

            store = SpeakerStore(db, self.emb.model_info())
            c1, c2 = store.get("Speaker 1").centroid, store.get("Speaker 2").centroid
            self.assertEqual((store.get("1").label, store.get("2").label), ("Speaker 1", "Speaker 2"))

            t1 = self.emb.embed_file(P1A)
            t2 = self.emb.embed(held2)
            self.assertGreater(cosine(t1, c1), cosine(t1, c2))
            self.assertGreater(cosine(t2, c2), cosine(t2, c1))
            # Intra-speaker profile consistency should exceed cross-speaker similarity.
            self.assertGreater(store.get("1").stats["mean_pairwise_similarity"], cosine(c1, c2))


if __name__ == "__main__":
    unittest.main()
