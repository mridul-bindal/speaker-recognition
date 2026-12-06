"""Phase 2 integration: calibration + identification on the real recordings."""

import socket
import unittest

from speaker_id import config
from speaker_id.identify import UNKNOWN_LABEL, Identifier

AUDIO = config.PROJECT_ROOT / "audio"
HAVE_ASSETS = config.DEFAULT_MODEL_DIR.is_dir() and AUDIO.is_dir() and \
    sum(1 for d in AUDIO.iterdir() if d.is_dir()) >= 3

_orig = {}


def _blocked(*a, **k):
    raise AssertionError("Network access attempted during offline test")


def setUpModule():
    _orig["c"], _orig["cc"] = socket.socket.connect, socket.create_connection
    socket.socket.connect = socket.create_connection = _blocked


def tearDownModule():
    socket.socket.connect, socket.create_connection = _orig["c"], _orig["cc"]


@unittest.skipUnless(HAVE_ASSETS, "model or >=3 speaker folders missing")
class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from speaker_id.calibration import build_units, discover
        from speaker_id.embedder import ECAPAEmbedder
        cls.emb = ECAPAEmbedder()
        cls.units = build_units(cls.emb, discover(AUDIO), 3.0)

    def test_calibration_quality(self):
        from speaker_id.calibration import calibrate
        res = calibrate(self.units, 3.0)
        m = res.metrics
        self.assertTrue(0.0 < res.threshold < 1.0)
        self.assertGreaterEqual(m["rank1_accuracy"], 0.9)
        self.assertLessEqual(m["eer"], 0.10)
        self.assertEqual(m["far"], 0.0)

    def test_open_set_rejects_non_enrolled_speaker(self):
        """Enroll every speaker except one; that speaker must come out Unknown."""
        from speaker_id.calibration import _profile, calibrate
        thr = calibrate(self.units, 3.0).threshold
        names = list(self.units)
        for outsider in names:
            profiles = [_profile(s, [u.enroll_emb for u in self.units[s]]) for s in names if s != outsider]
            ident = Identifier(profiles, threshold=thr)
            for u in self.units[outsider]:
                for e in u.test_embs:
                    r = ident.identify(e)
                    self.assertEqual(r.label, UNKNOWN_LABEL, f"{outsider} accepted as {r.label} ({r.score:.3f})")


if __name__ == "__main__":
    unittest.main()
