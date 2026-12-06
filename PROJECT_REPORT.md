# Project Report: Offline Speaker Identification

**Prepared:** 2026-11-03  
**Project:** Offline speaker enrollment and open-set identification, with an Android implementation  
**Evidence basis:** Source files, checked-in model/export metadata, local audio inventory, and saved Android test reports in this workspace.

## 1. Executive Summary

This project identifies which previously enrolled person is speaking, or returns **Unknown Speaker** when no enrolled profile scores high enough. It is designed to work locally: the Python tools create and calibrate speaker profiles on a PC, while the Android app runs a packaged ECAPA-TDNN model through ONNX Runtime and keeps enrollment data on the phone.

The system uses SpeechBrain's pretrained `spkrec-ecapa-voxceleb` ECAPA-TDNN model. A recording is converted into a 192-dimensional speaker embedding. Each enrolled speaker is represented by one or more normalized embeddings and a normalized centroid. At inference time, the query is compared with those profiles using cosine similarity; the best profile is accepted only when its score meets the calibrated threshold. The Android live mode also gates low-speech windows and smooths results over recent windows.

The checked-in fp32 ONNX export metadata records 43 parity waveforms, a minimum cosine similarity of `0.99999988` and mean of `0.999999986` against the Python/SpeechBrain reference, with identical identification decisions on those test waveforms. The checked-in calibration records zero observed FAR, FRR, and EER on 16 genuine and 16 unknown trials from only three speaker folders. That result is a small, local evaluation, not a population-level accuracy guarantee. No on-device field evaluation is recorded in this workspace.

## 2. Purpose and Scope

### Intended use

- Enroll local voice samples for a small, known group of speakers.
- Identify one speaker in a supplied recording or from a live microphone stream.
- Reject a query as unknown when it is below the calibrated similarity threshold.
- Keep inference and speaker data on the device after the app is installed.

### Not provided

- Speech recognition, transcription, or language understanding.
- Multi-speaker diarization or speaker turn segmentation.
- Voice cloning, emotion recognition, or identity verification suitable for high-risk authentication.
- Cloud accounts, synchronization, remote inference, or a server API.

This is speaker identification, not proof of a real-world identity. A voice match should not be treated as a security factor without additional anti-spoofing and threat-model work.

## 3. Architecture at a Glance

```text
Python PC tools
  audio files -> quality checks -> SpeechBrain preprocessing -> ECAPA-TDNN
  -> 192-d embeddings -> speaker profiles / local JSON DB
  -> labeled-trial calibration -> threshold + scoring policy
  -> export waveform-to-embedding ONNX + metadata + golden vectors

Android app
  microphone PCM16 at 16 kHz -> Float32 rolling windows -> speech gate
  -> bundled ONNX model via ONNX Runtime -> cosine profile scores
  -> threshold rejection -> 2-of-3 decision smoothing -> UI
```

The same model checkpoint fingerprint and JSON database schema connect PC and Android enrollment. The ONNX graph contains the feature extraction front end as well as ECAPA-TDNN, so Android only supplies a mono waveform; it does not independently implement mel features.

## 4. Model and Signal Processing

- **Base model:** SpeechBrain `speechbrain/spkrec-ecapa-voxceleb`, stored under `models/ecapa-voxceleb/` and loaded from local files with Hugging Face offline mode enabled.
- **Model I/O:** mono, 16 kHz, float32 waveform to raw float32 embedding with 192 dimensions. Embedding input must be at least one second long.
- **Features:** 80-bin log-mel filterbank, 25 ms analysis window, 10 ms hop, top-dB clipping, then per-utterance mean normalization. ECAPA-TDNN produces the embedding.
- **Python preprocessing:** soundfile loads audio, then SpeechBrain's audio normalizer handles channel reduction and resampling so file audio follows the model's expected path.
- **Speaker representation:** each sample embedding is L2-normalized; the profile centroid is the re-normalized average of the normalized samples. This prevents differences in raw embedding magnitude from dominating the mean.
- **Scoring:** cosine similarity against the centroid (`centroid`) or the maximum similarity to any enrolled sample (`max`). Calibration selects the method with the lower measured EER; ties prefer centroid.
- **Unknown rejection:** accept the top speaker only if its score is at least the threshold and its optional margin over the runner-up is sufficient. The current calibration uses a zero margin.

The model is pretrained rather than trained by this repository. Enrollment adds profile data; it does not fine-tune ECAPA-TDNN.

## 5. Python Application

The Python package is `speaker_id/` and is usable as a command-line application with `python -m speaker_id`.

### Main modules

- `speaker_id/audio.py`: audio file decoding, frame-level RMS measurement, noise-floor estimation, quality reports, and fixed-length segmentation. Invalid, too-short, silent, or non-finite audio is rejected; clipping and short duration can produce warnings.
- `speaker_id/config.py`: model contract and defaults for quality gates, database paths, schema version, thresholds, and segmentation.
- `speaker_id/embedder.py`: local-only model loading, preprocessing, embedding inference, and SHA-256 checkpoint fingerprinting. Startup verifies the model's sample rate and embedding dimension.
- `speaker_id/enrollment.py`: loads recordings, segments them optionally, applies quality checks, and collects embeddings while keeping per-file warnings and skip reasons.
- `speaker_id/profiles.py`: vector normalization, cosine similarity, centroid construction, and profile consistency/outlier statistics.
- `speaker_id/store.py`: versioned JSON database, speaker CRUD, model compatibility checks, and atomic writes. Stored profiles include normalized embeddings, centroid, source names, timestamps, and model metadata.
- `speaker_id/identify.py`: centroid or max-over-samples scoring, ranking, threshold and margin handling, and unknown-speaker results.
- `speaker_id/calibration.py`: discovers `<speaker>/<recording>` data, builds genuine and unknown trials, sweeps thresholds, computes FAR/FRR/EER and rank-1 accuracy, selects scoring and threshold, and reports caveats.
- `speaker_id/__main__.py`: CLI commands, output formatting, and error handling.

### CLI operations

```text
python -m speaker_id enroll --files a.wav b.wav [--name Alice] [--segment-sec 3]
python -m speaker_id add-samples "Speaker 1" --files c.wav
python -m speaker_id list
python -m speaker_id remove "Speaker 1"
python -m speaker_id calibrate --data audio [--segment-sec 3] [--apply]
python -m speaker_id identify --files x.wav [--segment-sec 0] [--threshold T]
```

Calibration is a dry run unless `--apply` is passed. The FAR policy chooses a threshold whose observed false acceptance rate is no more than the requested target. Trial units are normally recordings; when a speaker has only one recording, the code splits it into halves and explicitly warns that this within-file evaluation may be optimistic.

The root-level `benchmark_model.py`, `test_models.py`, and `verify_users.py` are standalone model-loading and verification/benchmark scripts. They use hard-coded sample paths and are not substitutes for the packaged test suite or the labeled calibration workflow. The primary enrollment, identification, and calibration interface is the `speaker_id` CLI.

## 6. Android Application

The Android project is under `android/`. It is a Kotlin app using platform widgets rather than AndroidX, with ONNX Runtime Android `1.31.0`.

### User-facing workflow

1. The app loads the ONNX model and local database.
2. The user records six-second clips. At least three are required to save a speaker; five are recommended. Low-speech or unusable clips are rejected.
3. The app embeds each accepted clip, builds a profile, writes the JSON database, and attempts to save WAV recordings for later PC recalibration.
4. In live mode, the app records microphone audio, evaluates rolling windows, identifies or rejects a speaker, and displays the recent result and diagnostics.
5. A self-test compares bundled golden clips with Python reference embeddings, gate values, and (when present) reference speaker decisions.

### Runtime pipeline

- `MicRecorder.kt` captures mono PCM16 at 16 kHz in 100 ms chunks using Android's `VOICE_RECOGNITION` source.
- `core/LivePipeline.kt` keeps a rolling window and evaluates it once per hop. The configured calibration uses a three-second window and a one-second hop. Its running noise floor uses recent 20 ms frames, up to ten seconds of history.
- `core/AudioQuality.kt` ports the Python speech gate, including 20 ms RMS frames, relative noise floor, dynamic-range checks, silence ratio, and clipping warnings.
- `Embedder.kt` installs the model asset in app-private storage when its version hash changes and reads the model contract from metadata.
- `core/OnnxEmbeddingModel.kt` performs CPU inference, applies runtime graph optimization, sets the thread count, and disables ONNX Runtime telemetry.
- `core/Identifier.kt`, `core/Vectors.kt`, and `core/SpeakerDb.kt` implement scoring, vector operations, and JSON persistence in Kotlin.
- `DecisionSmoother` displays a label after it wins at least two of the last three inference decisions; repeated rejected/silent windows clear the display.
- `Engine.kt` coordinates the model, DB, bundled calibration, enrollment, and recordings.
- `SelfTest.kt` verifies golden-vector parity and measures a local five-run median for a three-second inference window when run in the app. No device-specific latency result is recorded in the checked-in export metadata.
- `MainActivity.kt` owns the single-screen UI, microphone permission flow, background worker, enrollment controls, delete actions, diagnostics, and self-test button.

The microphone and model/database work are kept off the UI thread. The app processes one inference at a time; if a new eligible window arrives while inference is busy, that window is dropped rather than queued.

### Android build configuration and data

- Application ID / namespace: `com.edge.speakerid`.
- Minimum SDK: 26. Target SDK: 36. Compile SDK: 37.
- Version: `0.1.0` / version code 1.
- ABI filter: `arm64-v8a` (the build file notes that emulator `x86_64` support increases native runtime size).
- Runtime permission: `RECORD_AUDIO`. The manifest removes `INTERNET` and `ACCESS_NETWORK_STATE`, and removes the ONNX Runtime telemetry initializer.
- The model and generated validation assets are packaged from `export/build/`; Gradle's `preBuild` fails if required export assets are missing.
- The JSON speaker database lives in app-private files. Original enrollment WAVs are saved under the app-specific external files `recordings/` folder when possible. Android backup is disabled.
- Gradle and dependency downloads require network access during development/build; the installed app is designed for offline inference.

## 7. Data, Persistence, and Privacy

The repository's example audio inventory contains **8 WAV files** across three folders: `person1` (2), `person2` (1), and `person3` (5). Folder names are labels for this local test set, not evidence of a larger or representative population.

The Python and Kotlin implementations share schema version 1 for the speaker DB. The DB stores model name, embedding dimension, sample rate, checkpoint SHA-256, calibration settings, and each speaker's identity label, normalized embeddings, centroid, sources, and timestamps. Both implementations reject incompatible checkpoint fingerprints; Python writes through a temporary file and atomic replacement, while Kotlin uses a temporary file and atomic move.

The Android app declares no runtime network permission and disables ORT telemetry. Speaker embeddings are biometric data even though the app remains offline; access to the device and its app-specific storage still matters. Enrollment recordings may be copied from app-specific external storage for PC recalibration, so that export should be treated as sensitive data.

## 8. Export and Quantization Status

`export/ecapa_onnx.py` recreates SpeechBrain's front end from basic operators: centered constant padding, a convolution-based DFT, power spectrum, the model's mel matrix, log/top-dB processing, utterance mean normalization, and the original ECAPA weights. `export/export_onnx.py` exports opset 17, checks the ONNX graph, compares against SpeechBrain, checks identification agreement when a DB is available, writes metadata and golden PCM clips, and fails if configured parity requirements are missed.

### Checked-in artifact measurements

| Item | Workspace evidence |
|---|---|
| ONNX model | 84,170,963 bytes (about 80.3 MiB), fp32 waveform-to-embedding graph |
| ONNX parity set | 43 waveforms; minimum cosine 0.9999998808; mean cosine 0.9999999861 |
| Identification parity | 100% agreement; no mismatches; maximum score difference about `7.15e-7` |
| Golden parity minimum | 0.9999998808; configured minimum is 0.9999 |
| Export latency metadata | Empty (`{}`); no PC or phone timing is included in this checked-in export metadata |
| Debug APK present | 120,454,006 bytes; its presence does not establish phone installation or successful field use |

The export is float32. There is **no quantized model or pruning implementation/artifact** in the project tree. The README states that INT8 dynamic quantization was evaluated at 21 MB, with cosine around 0.95 and six-times-slower execution on x86, and was not adopted. Those are documentation claims rather than measurements reproduced by the current export script or checked-in metadata. This report does not present them as independently verified benchmarks, and it does not invent pruning results.

## 9. Calibration Snapshot and Interpretation

The checked-in database and `export/build/calibration.json` record:

- 3 speaker folders, 16 genuine trials, and 16 unknown trials.
- Three-second test windows, centroid scoring, and a 40% minimum active-speech ratio.
- FAR-target policy `far<=0.01` and selected threshold `0.3092`.
- On this trial set: FAR 0%, FRR 0%, EER 0%, misidentification 0%, and rank-1 accuracy 100%.
- Lowest genuine score `0.3612`; highest unknown score `0.2572`.

These are observed sample results, not estimates with demonstrated statistical confidence. Sixteen unknown trials cannot establish a dependable 1% FAR; the smallest nonzero rate resolvable by 16 trials is 6.25%. In addition, `person2` has only one source recording in the local audio inventory, so its genuine fold uses a within-recording split. Recording conditions, microphones, accents, speakers, and impostor diversity are too limited to support broad claims about real-world performance. A larger, independently recorded and demographically varied evaluation set is required before making general accuracy or security claims.

## 10. Tests and Verification

### Python tests

The Python suite is documented as:

```text
python -m unittest discover -s tests -t . -v
```

Test files cover audio/profile/database unit behavior, real SpeechBrain model integration, calibration/open-set identification, and ONNX export parity. The model tests block socket connections to detect unexpected network access. In this workspace, the system `python` invocation could not import `soundfile`, so it failed during test discovery/setup before meaningful tests ran. The dependency is listed in `requirements.txt`; run the suite from the project's correctly installed virtual environment to obtain a valid result. No successful completion result is asserted here.

### Android tests

The saved Gradle unit-test reports show 12 test cases total: 11 passed, no failures or errors, and one skipped. The passing tests cover vector math, thresholds, unknown rejection, profile/database behavior, audio quality, streaming windows, decision smoothing, WAV round trips, and parity of Kotlin quality/database/decision logic with Python reference data. The ONNX inference test was skipped because the Android Gradle JVM test runner could not load a JVM-compatible ONNX Runtime native library (`onnxruntime4j_jni`). This does not mean the test failed, but it does mean that exact ONNX inference through the Kotlin JVM path was not established by that run.

The repository contains a debug APK and the README marks Android source as compile/unit-tested, but the README also says on-device execution is pending. No phone/device run, install test, microphone test, or user study is evidenced by the files reviewed for this report.

## 11. Repository Map

- `README.md`: project status, model contract, CLI usage, offline design, Android build/install guidance, and troubleshooting.
- `requirements.txt`: Python model/audio dependencies plus PC-only ONNX export/validation dependencies.
- `speaker_id/`: Python application modules described in Section 5.
- `tests/`: Python unit, real-model integration, calibration, and ONNX parity tests.
- `benchmark_model.py`, `test_models.py`, `verify_users.py`: standalone predecessor/demo scripts for loading or comparing the pretrained model.
- `models/ecapa-voxceleb/`: local SpeechBrain model checkpoint, hyperparameters, normalization and label assets.
- `audio/`: small local example/evaluation corpus; not a production benchmark.
- `speakers/speakers.json`: current local profile DB and calibration snapshot, including biometric embeddings.
- `export/ecapa_onnx.py`: portable ONNX implementation of the SpeechBrain waveform front end and embedding graph.
- `export/export_onnx.py`: ONNX exporter, numerical parity checks, metadata, calibration copy, and golden-data generator.
- `export/build/`: generated ONNX model, metadata, calibration, golden WAVs, and Python reference vectors used by Android tests.
- `android/`: Gradle/Kotlin application, manifest, UI, microphone capture, inference/runtime wrapper, shared logic ports, persistence, self-test, and JVM unit tests.
- `android/app/build/`: generated build intermediates, test reports, and a debug APK; these are outputs, not the application source of truth.

## 12. Build and Use

### Python setup

Install the versions listed in `requirements.txt` in the selected Python environment. The model and audio assets are expected to be local. Run the tests and use the CLI examples in Section 5. For Android updates, calibrate against recordings that reflect the target phone microphone and use conditions, apply the calibration, then regenerate the export.

### ONNX export

```text
python export/export_onnx.py
```

The script writes to `export/build/` by default. It requires the local model, audio corpus, Python dependencies, ONNX, and ONNX Runtime. Review the generated parity and latency fields rather than assuming a benchmark result from a previous machine.

### Android build

Open `android/` in Android Studio and allow Gradle to resolve the pinned wrapper/plugin and ONNX Runtime dependencies. The export assets must exist first. A debug APK can be built with `android/gradlew.bat assembleDebug`; on-device testing requires a supported arm64 Android device and microphone permission. Confirm the in-app self-test and test airplane-mode operation on the target hardware.

## 13. Main Risks and Recommended Next Work

1. **Expand evaluation data.** Capture multiple independent sessions per enrolled person and a much larger set of non-enrolled speakers. Keep speaker/session splits independent; report confidence intervals and operating points for FAR/FRR rather than only point values.
2. **Measure on target devices.** Record cold-start and warm inference latency, memory, battery/thermal behavior, APK size, and performance under realistic microphone/noise conditions. Keep measurements tied to device, runtime, model hash, and test procedure.
3. **Run an end-to-end phone check.** Install the APK, run the golden self-test, enroll from the actual microphone, test live recognition and unknown rejection, test lifecycle interruptions, and verify offline operation.
4. **Validate threshold transfer.** PC calibration and a phone microphone can have different acoustics and processing. Use the supported recordings export and recalibration path for each deployment context.
5. **Treat biometric files as sensitive.** Define retention/deletion expectations for both embeddings and saved source recordings; verify storage and backup behavior on supported Android versions.
6. **Keep optimization claims evidence-based.** If quantization or pruning is explored, check model size, embedding cosine parity, downstream identification agreement and error rates, and real-device latency. Do not infer phone gains from x86 measurements.

## 14. Overall Assessment

The codebase contains a coherent offline speaker-identification workflow from enrollment and calibration through ONNX export and an Android live client. The strongest verified result in the checked-in metadata is numerical parity between the current fp32 ONNX graph and the Python/SpeechBrain reference. The Kotlin logic also has passing saved unit/parity reports. The principal evidence gaps are the very small calibration corpus, missing reproducible latency/quantization/pruning measurements, an ONNX JVM test skipped for native-runtime reasons, and the absence of an evidenced on-device field run. The project is a functional prototype with a substantial implementation, but it should not be described as production-validated or as having proven population-level accuracy.