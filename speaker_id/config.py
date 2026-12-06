"""Central configuration for the offline speaker identification pipeline.

Values that come from the model (sample rate, embedding dimension) are *not*
trusted from this file: the embedder verifies them against the loaded model at
start-up and refuses to run if they disagree. The constants here are defaults
for things the model does not define (audio quality gates, segmentation).
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Local SpeechBrain ECAPA-TDNN checkpoint directory (never fetched from the net).
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "ecapa-voxceleb"
REQUIRED_MODEL_FILES = ("hyperparams.yaml", "embedding_model.ckpt")

# Default speaker database location.
DEFAULT_DB_PATH = PROJECT_ROOT / "speakers" / "speakers.json"

# Expected model contract (verified at load time against the real model).
EXPECTED_SAMPLE_RATE = 16_000
EXPECTED_EMBEDDING_DIM = 192
MODEL_NAME = "speechbrain/spkrec-ecapa-voxceleb"

# --- Audio quality gates -----------------------------------------------------
# Gates are RELATIVE to each recording's own noise floor, because recording
# level varies by >20 dB between devices (measured: person1/2 speech peaks at
# -20 dBFS, person3 at -42 dBFS with a -83 dBFS floor) while ECAPA embeddings
# are gain invariant (cos(x, 0.08x) == 1.0; log-mel + mean normalisation).
#
# Absolute level below which the 90th-percentile frame is treated as "no
# signal" (muted/disconnected mic). Well below the quietest real speech seen.
NO_SIGNAL_DBFS = -70.0
# A frame counts as active if it is this far above the noise floor
# (10th-percentile frame level) ...
SPEECH_MARGIN_DB = 12.0
# ... or within this many dB of the loud level (90th pct), whichever is
# lower; this keeps continuous speech with no pauses from being misjudged.
SPEECH_HEADROOM_DB = 6.0
# Below this loud-vs-floor dynamic range the audio is probably noise only.
MIN_DYNAMIC_RANGE_DB = 10.0
# Fraction of active frames below which a segment is flagged as mostly
# silence. Measured: segments with >=0.6 activity gave within-speaker
# similarity 0.64-0.73; a 0.24-activity tail gave ~0.3.
MIN_SPEECH_RATIO = 0.4
# Peak amplitude at/above which a recording is considered clipped (warning).
CLIP_LEVEL = 0.99
# Absolute minimum audio length accepted for an embedding (seconds).
MIN_AUDIO_SEC = 1.0
# Below this length ECAPA embeddings become noticeably less reliable (warning).
RECOMMENDED_MIN_AUDIO_SEC = 2.0

# --- Enrollment --------------------------------------------------------------
# A sample whose cosine similarity to the centroid of the *other* samples is
# below this value is flagged as a possible outlier (wrong speaker, noise,
# silence). This is a warning heuristic, not the identification threshold.
OUTLIER_SIMILARITY = 0.35
# Minimum number of embeddings recommended for a robust profile.
RECOMMENDED_MIN_SAMPLES = 3

DB_SCHEMA_VERSION = 1

# --- Identification ------------------------------------------------------------
# Fallback ONLY when no calibration is stored: SpeechBrain's VoxCeleb default
# for verify_batch. Results produced with it are flagged as uncalibrated.
UNCALIBRATED_THRESHOLD = 0.25
# Length of test windows used for calibration; should match the live window
# because score distributions depend strongly on utterance length.
DEFAULT_TEST_SEGMENT_SEC = 3.0
