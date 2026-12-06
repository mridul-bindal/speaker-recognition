"""Phase 5: the ONNX export path reproduces SpeechBrain exactly.

* Rebuilt feature front-end (conv-DFT fbank) == SpeechBrain Fbank + mean norm.
* Exported model (export/build) == SpeechBrain embeddings on several lengths.
* golden.json is reproducible from the 16-bit golden WAVs (what Android checks).
"""

import json
import socket
import sys
import unittest

import numpy as np

from speaker_id import config
from speaker_id.profiles import cosine

EXPORT_DIR = config.PROJECT_ROOT / "export"
BUILD = EXPORT_DIR / "build"
ONNX = BUILD / "ecapa_embedding.onnx"
WAV = config.PROJECT_ROOT / "audio" / "person2" / "testfile3.wav"
sys.path.insert(0, str(EXPORT_DIR))

try:
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False

_orig = {}


def _blocked(*a, **k):
    raise AssertionError("Network access attempted during offline test")


def setUpModule():
    _orig["c"], _orig["cc"] = socket.socket.connect, socket.create_connection
    socket.socket.connect = socket.create_connection = _blocked


def tearDownModule():
    socket.socket.connect, socket.create_connection = _orig["c"], _orig["cc"]


@unittest.skipUnless(config.DEFAULT_MODEL_DIR.is_dir() and WAV.is_file(), "model/audio missing")
class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from speaker_id.embedder import ECAPAEmbedder
        cls.emb = ECAPAEmbedder()
        cls.wav = cls.emb.load_file(WAV)

    def test_rebuilt_features_match_speechbrain(self):
        import torch
        from ecapa_onnx import WaveformToEmbedding, reference_features
        m = WaveformToEmbedding(self.emb._model).eval()
        for sec in (1.0, 2.37, 5.0):
            x = torch.from_numpy(self.wav[: int(sec * 16000)]).unsqueeze(0)
            with torch.no_grad():
                ours, ref = m.features(x), reference_features(self.emb._model, x)
                self.assertEqual(ours.shape, ref.shape)
                self.assertLess(float((ours - ref).abs().max()), 1e-2)  # dB
                self.assertGreater(cosine(m(x)[0].numpy(), self.emb.embed(x[0].numpy())), 0.99999)

    @unittest.skipUnless(HAVE_ORT and ONNX.is_file(), "run export/export_onnx.py first")
    def test_onnx_matches_speechbrain(self):
        from export_onnx import make_session, onnx_embed
        sess = make_session(ONNX)
        for sec in (1.0, 1.5, 3.0, 4.21, 7.7):
            w = self.wav[: int(sec * 16000)]
            self.assertGreater(cosine(onnx_embed(sess, w), self.emb.embed(w)), 0.9999, f"{sec}s")

    @unittest.skipUnless(HAVE_ORT and (BUILD / "golden.json").is_file(), "run export/export_onnx.py first")
    def test_golden_vectors_reproducible(self):
        import soundfile as sf
        from export_onnx import make_session, onnx_embed
        sess = make_session(ONNX)
        g = json.loads((BUILD / "golden.json").read_text(encoding="utf-8"))
        self.assertTrue(g["clips"])
        for clip in g["clips"]:
            pcm, sr = sf.read(str(BUILD / clip["file"]), dtype="int16")
            self.assertEqual((sr, len(pcm)), (16000, clip["num_samples"]))
            got = onnx_embed(sess, pcm.astype(np.float32) / 32768.0)
            self.assertGreater(cosine(got, clip["embedding"]), 0.99999, clip["file"])

    @unittest.skipUnless(ONNX.is_file() and (BUILD / "ecapa_embedding.json").is_file(), "no export")
    def test_metadata_contract(self):
        meta = json.loads((BUILD / "ecapa_embedding.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["input"]["sample_rate"], self.emb.sample_rate)
        self.assertEqual(meta["output"]["shape"], [1, self.emb.embedding_dim])
        self.assertEqual(meta["checkpoint_sha256"], self.emb.fingerprint)
        self.assertGreaterEqual(meta["parity"]["min_cosine"], 0.9999)


if __name__ == "__main__":
    unittest.main()
