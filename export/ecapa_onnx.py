"""Export the SpeechBrain ECAPA-TDNN pipeline (waveform -> embedding) to ONNX.

Why a wrapper instead of exporting SpeechBrain modules directly
---------------------------------------------------------------
SpeechBrain's Fbank computes the STFT with complex tensors
(``torch.stft(return_complex=True)`` + ``view_as_real``), which does not export
portably. :class:`WaveformToEmbedding` rebuilds the *identical* computation
from basic ops so the whole pipeline lives in one ONNX graph and the Android
app needs no DSP code of its own:

  pad 200 zeros each side (center=True, constant)
  -> STFT as conv1d with fixed [hamming*cos, -hamming*sin] kernels (n_fft 400, hop 160)
  -> power spectrum re^2 + im^2
  -> mel filterbank matrix (extracted from SpeechBrain's own Filterbank module)
  -> 10*log10(clamp(x, amin)), clip to (utterance max - top_db)
  -> subtract per-utterance mean over time (sentence mean norm, no std norm)
  -> original ECAPA-TDNN weights -> 192-d embedding

All constants are read from the loaded model, not hard-coded, and
:func:`check_features` verifies the rebuilt features against SpeechBrain.

Model I/O contract (also written to the metadata JSON):
  input  "waveform":  float32 [1, num_samples], mono, 16 kHz, range [-1, 1]
  output "embedding": float32 [1, 192], raw (not L2-normalised); compare by cosine
"""

from __future__ import annotations

import math

import torch


class WaveformToEmbedding(torch.nn.Module):
    def __init__(self, sb_model):
        super().__init__()
        fb = sb_model.mods.compute_features
        stft, filt = fb.compute_STFT, fb.compute_fbanks
        self._check_supported(fb, stft, filt, sb_model.mods.mean_var_norm)

        n_fft, win, hop = stft.n_fft, stft.win_length, stft.hop_length
        self.pad = n_fft // 2
        self.hop = hop
        window = stft.window.detach().float()
        if win < n_fft:  # torch.stft centre-pads a short window to n_fft
            left = (n_fft - win) // 2
            window = torch.nn.functional.pad(window, (left, n_fft - win - left))
        n_bins = n_fft // 2 + 1
        k = torch.arange(n_bins, dtype=torch.float64).unsqueeze(1)
        n = torch.arange(n_fft, dtype=torch.float64).unsqueeze(0)
        ang = 2 * math.pi * k * n / n_fft
        kernel = torch.cat([torch.cos(ang), -torch.sin(ang)], 0) * window.double()
        self.register_buffer("dft_kernel", kernel.float().unsqueeze(1))  # [2*bins, 1, n_fft]
        self.n_bins = n_bins

        # Mel matrix exactly as SpeechBrain builds it: push an identity
        # "spectrogram" through the Filterbank with the log disabled.
        log_mel = filt.log_mel
        try:
            filt.log_mel = False
            with torch.no_grad():
                mel = filt(torch.eye(n_bins).unsqueeze(0))[0]  # [bins, n_mels]
        finally:
            filt.log_mel = log_mel
        self.register_buffer("mel_matrix", mel.float())
        self.multiplier = float(filt.multiplier)
        self.amin = float(filt.amin)
        self.db_offset = float(filt.multiplier * filt.db_multiplier)
        self.top_db = float(filt.top_db)

        self.embedding_model = sb_model.mods.embedding_model

    @staticmethod
    def _check_supported(fb, stft, filt, norm):
        problems = []
        if fb.deltas or fb.context:
            problems.append("deltas/context features")
        if not stft.center or stft.pad_mode != "constant" or stft.normalized_stft or not stft.onesided:
            problems.append("STFT options (need center, constant pad, unnormalised, onesided)")
        if filt.power_spectrogram != 2 or not filt.log_mel or filt.filter_shape != "triangular":
            problems.append("filterbank options")
        if norm.norm_type != "sentence" or norm.std_norm:
            problems.append("input normalisation (need sentence mean-norm without std)")
        if problems:
            raise NotImplementedError("Unsupported model configuration: " + "; ".join(problems))

    def features(self, waveform: torch.Tensor) -> torch.Tensor:
        """[1, T] waveform -> [1, frames, n_mels] normalised log-mel features."""
        x = torch.nn.functional.pad(waveform.unsqueeze(1), (self.pad, self.pad))
        spec = torch.nn.functional.conv1d(x, self.dft_kernel, stride=self.hop)  # [1, 2*bins, F]
        re, im = spec[:, : self.n_bins], spec[:, self.n_bins:]
        power = (re * re + im * im).transpose(1, 2)                            # [1, F, bins]
        mel = torch.matmul(power, self.mel_matrix)                               # [1, F, n_mels]
        db = self.multiplier * torch.log10(torch.clamp(mel, min=self.amin)) - self.db_offset
        floor = db.amax(dim=(-2, -1), keepdim=True) - self.top_db
        db = torch.maximum(db, floor)
        return db - db.mean(dim=1, keepdim=True)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        emb = self.embedding_model(self.features(waveform))  # [1, 1, dim]
        return emb.reshape(emb.shape[0], -1)


def reference_features(sb_model, waveform: torch.Tensor) -> torch.Tensor:
    """SpeechBrain's own features for comparison (same as encode_batch)."""
    with torch.no_grad():
        f = sb_model.mods.compute_features(waveform)
        return sb_model.mods.mean_var_norm(f, torch.ones(waveform.shape[0]))
