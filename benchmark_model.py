import os
import time
import torch
from speechbrain.inference.speaker import SpeakerRecognition
from speechbrain.utils.fetching import LocalStrategy

# Load the pretrained model
print("Loading ECAPA-TDNN...")

model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="models/ecapa-voxceleb",
    local_strategy=LocalStrategy.COPY
)

print("Model loaded successfully!")

# Measure model directory size
model_dir = "models/ecapa-voxceleb"

total_bytes = sum(
    os.path.getsize(os.path.join(root, filename))
    for root, _, files in os.walk(model_dir)
    for filename in files
)

print("\n--- MODEL BASELINE ---")
print(f"Model directory size: {total_bytes / 1024**2:.2f} MiB")

# Count embedding model parameters
embedding_model = model.mods.embedding_model

total_params = sum(
    parameter.numel()
    for parameter in embedding_model.parameters()
)

print(f"Embedding model parameters: {total_params:,}")

# Compare two recordings
file1 = "audio/person1/testfile1.wav"
file2 = "audio/person1/testfile2.wav"

if not os.path.exists(file1) or not os.path.exists(file2):
    print("\nPlace person1.wav and person2.wav in the audio folder.")
    raise SystemExit(1)

# Warm-up comparison
print("\nWarming up the model...")
model.verify_files(file1, file2)

# Measure repeated comparisons
times = []
scores = []
predictions = []

for i in range(5):
    start = time.perf_counter()

    score, prediction = model.verify_files(file1, file2)

    elapsed = (time.perf_counter() - start) * 1000

    times.append(elapsed)
    scores.append(float(score.squeeze()))
    predictions.append(bool(prediction.squeeze()))

print("\n--- VERIFICATION BENCHMARK ---")
print(f"Similarity score: {sum(scores) / len(scores):.4f}")
print(f"Mean comparison time: {sum(times) / len(times):.2f} ms")
print(f"Minimum comparison time: {min(times):.2f} ms")
print(f"Maximum comparison time: {max(times):.2f} ms")
print(f"Predictions: {predictions}")

print("\nBaseline measurements complete.")
