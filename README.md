# Offline Speaker Identification (ECAPA-TDNN)

Fully offline speaker enrollment/identification built on the local SpeechBrain
`spkrec-ecapa-voxceleb` checkpoint in `models/ecapa-voxceleb/`. Target: on-device
Android deployment via ONNX Runtime.

## Status
- [x] Phase 1 – Enrollment: embeddings, profiles, local JSON speaker DB, CLI, tests
- [x] Phase 2 – Identification, unknown-speaker rejection, threshold calibration
- [x] Phase 3 – Live microphone + speech gate (implemented in the Android app)
- [ ] Phase 4 – Benchmarking (accuracy, FAR/FRR, latency, noise)
- [x] Phase 5 – ONNX export + parity validation
- [ ] Phase 6 – Android (Kotlin + ONNX Runtime): code complete & compile/unit-tested; on-device run pending

## Model contract (verified at load time)
16 kHz mono float32 waveform -> 80-bin log-mel Fbank (25 ms / 10 ms, top_db 80)
-> per-utterance mean normalisation -> ECAPA-TDNN -> 192-d embedding.
Scoring: cosine similarity of raw embeddings (same as SpeechBrain `verify_batch`).

## Usage
```
python -m speaker_id enroll --files a.wav b.wav [--name Alice] [--segment-sec 3]
python -m speaker_id add-samples "Speaker 1" --files c.wav
python -m speaker_id list
python -m speaker_id remove "Speaker 1"
python -m speaker_id calibrate --data audio [--segment-sec 3] [--apply]
python -m speaker_id identify --files x.wav [--segment-sec 0|3] [--threshold T]
```

## Identification (Phase 2)
Query embedding -> cosine against each speaker's centroid -> best match is
accepted if `score >= threshold`, otherwise **Unknown Speaker**.

The threshold is calibrated from labelled data (`audio/<speaker>/*.wav`):
* genuine trials: leave-one-recording-out (speaker enrolled from their other
  recordings, held-out recording scored in `--segment-sec` windows);
* unknown trials: leave-one-speaker-out (speaker removed from the enrolled
  set; any acceptance is a false acceptance);
* scoring method (centroid vs max-over-samples) chosen by lowest EER;
* threshold = midpoint of the interval meeting the FAR target.

Calibration result, window length and speech gate are stored in the DB
(`settings.calibration`) and must be reproduced by the live/Android pipeline.
Windows with <40 % active speech are not identified (they produced the only
misidentifications in testing).
The DB defaults to `speakers/speakers.json` (`--db` to override). It records
the model checkpoint SHA-256 and refuses to mix embeddings from another model.

The model is loaded only from the local directory with Hugging Face offline
mode forced; no network access is needed or attempted.

## Tests
```
python -m unittest discover -s tests -t . -v
```
Model tests block all socket connections to prove offline operation.

## Enrollment recording guidance
3–5 recordings of 5–10 s natural speech per speaker, same mic/environment as
use, little background noise. Segments that are mostly silence are flagged.

## ONNX export (Phase 5)
```
python export/export_onnx.py            # writes export/build/
```
Exports waveform -> embedding as one graph (`ecapa_embedding.onnx`, 80 MB fp32,
opset 17, standard ops only). SpeechBrain's complex-valued STFT is rebuilt as a
conv1d DFT so the fbank front-end is inside the model; the phone needs no DSP.
The script fails unless every check passes:
* cosine(ONNX, SpeechBrain) >= 0.9999 on whole files, all 3 s windows and random
  1-10 s crops (measured min 0.9999999);
* identical identification decisions with the calibrated speaker DB;
* golden clips (`golden/*.wav`, 16-bit PCM) + `golden.json` with Python reference
  embeddings, speech-gate values and decisions for on-device verification.

INT8 dynamic quantisation was evaluated and **not adopted**: 21 MB, but cosine
vs fp32 drops to 0.95 and it ran 6x slower on x86. Re-evaluate on device later.

## Android app (Phase 6) — `android/`
Kotlin, framework widgets only (no AndroidX), dependencies: ONNX Runtime
Android 1.31.0. Model/metadata/calibration/golden clips are packaged directly
from `export/build/`.

Offline guarantees: no INTERNET / ACCESS_NETWORK_STATE permission (both are
declared by onnxruntime-android and explicitly removed in the manifest), ORT's
auto-started telemetry provider is removed, and `setTelemetry(false)` is called.

Pipeline on the phone (mirrors the Python one):
AudioRecord 16 kHz mono (VOICE_RECOGNITION) -> 3 s window every 1 s ->
relative speech gate (>= calibrated 40 % speech, running noise floor) ->
ONNX embedding -> cosine vs centroids -> threshold -> 2-of-3 smoothing.

### Build and install
1. Run `python export/export_onnx.py` (the build fails if `export/build` is missing).
2. Android Studio -> Open -> `android/`; let Gradle sync (downloads AGP 9.4.1,
   Gradle 9.8.1 — checksum pinned — and ONNX Runtime; build-time only).
3. Phone: Settings -> About phone -> tap Build number 7x; Developer options ->
   USB debugging on. Connect via USB, accept the prompt.
4. Press Run, or `gradlew assembleDebug` -> `app/build/outputs/apk/debug/app-debug.apk`
   (sideloadable).
5. In the app: Run self-test (must say PASSED), enroll speakers (5 x 6 s each),
   Start listening. Test once in airplane mode.

### Troubleshooting: "Could not install Gradle distribution ... Connect timed out"
services.gradle.org redirects to GitHub's CDN, and on some networks one of its
addresses (seen: 185.199.109.133) is unreachable; Java does not fall back to the
other addresses (curl does). Workaround: download `gradle-9.8.1-bin.zip` with a
browser/curl, check its SHA-256 against `gradle/wrapper/gradle-wrapper.properties`,
and place it in `%USERPROFILE%\.gradle\wrapper\dists\gradle-9.8.1-bin\a2l6ltp3k1vth6lwipzm5p2jp\`.
Do not accept Android Studio's offer to change the Gradle version: it drops the
checksum pin and needs a new download.

### Re-calibrating for the phone microphone
Enrollment clips are saved to `Android/data/com.edge.speakerid/files/recordings/<speaker>/`.
Copy that folder to the PC (plus clips of people who are *not* enrolled, one
folder each) and run `python -m speaker_id calibrate --data <folder> --apply`,
then re-run the export and rebuild.
