from speechbrain.inference.speaker import SpeakerRecognition
from speechbrain.utils.fetching import LocalStrategy
import time
import os

print("Loading ECAPA-TDNN...")

model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="models/ecapa-voxceleb",
    local_strategy=LocalStrategy.COPY
)

print("Model loaded successfully!")

file1 = "audio/person1/testfile1.wav"
file2 = "audio/person2/testfile3.wav"

if not os.path.exists(file1) or not os.path.exists(file2):
    print("\nAudio files are missing.")
    print("Place person1.wav and person2.wav in the audio folder.")
    raise SystemExit(1)

print("\nComparing recordings...")

start = time.perf_counter()

score, prediction = model.verify_files(file1, file2)

latency_ms = (time.perf_counter() - start) * 1000

print("\n--- Speaker Verification Results ---")
print("Similarity score:", float(score.squeeze()))
print("Same speaker:", bool(prediction.squeeze()))
print(f"Comparison time: {latency_ms:.2f} ms")
