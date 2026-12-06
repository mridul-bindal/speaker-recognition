from speechbrain.inference.speaker import SpeakerRecognition
from speechbrain.utils.fetching import LocalStrategy

print("Loading pretrained ECAPA-TDNN model...")

model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="models/ecapa-voxceleb",
    local_strategy=LocalStrategy.COPY
)

print("Model loaded successfully!")
print("Ready for speaker identification.")
