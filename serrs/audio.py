from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn


def hz_to_mel(freq: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + freq / 700.0)


def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int = 16000, n_fft: int = 1024, n_mels: int = 64,
                   f_min: float = 20.0, f_max: float = 8000.0,
                   *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    frequencies = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1, dtype=dtype)
    mel_limits = hz_to_mel(torch.tensor([f_min, f_max], dtype=dtype))
    mel_points = torch.linspace(mel_limits[0], mel_limits[1], n_mels + 2, dtype=dtype)
    hz_points = mel_to_hz(mel_points)
    left, center, right = hz_points[:-2, None], hz_points[1:-1, None], hz_points[2:, None]
    rising = (frequencies[None, :] - left) / (center - left)
    falling = (right - frequencies[None, :]) / (right - center)
    return torch.clamp(torch.minimum(rising, falling), min=0.0)


def deterministic_reflect_pad1d(values: torch.Tensor, padding: int) -> torch.Tensor:
    """Reflection padding expressed only with slices, flips, and concat.

    PyTorch's CUDA ``reflection_pad1d`` backward uses an operation without a
    deterministic implementation.  These three branches have deterministic
    slice/flip gradients while reproducing ``pad(..., mode="reflect")``
    exactly for the STFT's symmetric padding.
    """
    if values.ndim < 1 or padding < 0:
        raise ValueError("invalid tensor or reflection padding")
    if padding == 0:
        return values
    if padding >= values.shape[-1]:
        raise ValueError("reflection padding must be smaller than the signal")
    left = values[..., 1:padding + 1].flip(-1)
    right = values[..., -padding - 1:-1].flip(-1)
    return torch.cat((left, values, right), dim=-1)


def _stft_kernels(window: torch.Tensor, n_fft: int = 1024) -> torch.Tensor:
    """Real DFT kernels (cos and sin rows) with the window centred in n_fft, as torch.stft does."""
    win_length = window.numel()
    left = (n_fft - win_length) // 2
    padded = torch.zeros(n_fft, dtype=torch.float64)
    padded[left:left + win_length] = window.double()
    n = torch.arange(n_fft, dtype=torch.float64)
    k = torch.arange(n_fft // 2 + 1, dtype=torch.float64)
    angle = 2 * math.pi * k[:, None] * n[None, :] / n_fft
    kernels = torch.cat((torch.cos(angle), torch.sin(angle))) * padded[None, :]
    return kernels.float().unsqueeze(1)  # [2*(n_fft//2+1), 1, n_fft]


class LogMelFrontend(nn.Module):
    """Log-mel features: 1024-point STFT (hop 160, Hann window 400), 64 mel bands, per-band normalisation.

    ``backend="stft"`` uses torch.stft (complex numbers). ``backend="conv"`` computes the same
    power spectrum with a strided real convolution, which compiles on devices without complex
    support such as AWS Trainium. Both give the same values up to float32 rounding, and both load
    the same checkpoints.
    """

    def __init__(self, mean: torch.Tensor | None = None, std: torch.Tensor | None = None,
                 backend: str = "stft"):
        super().__init__()
        if backend not in {"stft", "conv"}:
            raise ValueError(f"unknown STFT backend: {backend}")
        self.backend = backend
        self.register_buffer("window", torch.hann_window(400))
        self.register_buffer("filters", mel_filterbank())
        self.register_buffer("mean", torch.zeros(64) if mean is None else mean.detach().clone())
        self.register_buffer("std", torch.ones(64) if std is None else std.detach().clone())
        self.register_buffer("kernels", _stft_kernels(self.window), persistent=False)

    def power_spectrum(self, waveform: torch.Tensor) -> torch.Tensor:
        # Explicit reflection padding plus center=False equals torch.stft(center=True, pad_mode="reflect").
        padded = deterministic_reflect_pad1d(waveform, 1024 // 2)
        if self.backend == "stft":
            spectrum = torch.stft(padded, n_fft=1024, hop_length=160, win_length=400,
                                  window=self.window, center=False, return_complex=True)
            return spectrum.abs().square()
        parts = nn.functional.conv1d(padded.unsqueeze(1), self.kernels, stride=160)
        half = parts.shape[1] // 2
        return parts[:, :half].square() + parts[:, half:].square()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 1:
            waveform = waveform[None, :]
        if waveform.ndim != 2:
            raise ValueError("waveform must have shape [time] or [batch,time]")
        power = self.power_spectrum(waveform)
        mel = torch.einsum("mf,bft->bmt", self.filters, power)
        logged = torch.log(mel + 1e-6)
        return ((logged - self.mean[None, :, None]) / self.std.clamp_min(1e-12)[None, :, None]).unsqueeze(1)


@torch.no_grad()
def estimate_logmel_statistics(waveforms, frontend: LogMelFrontend) -> tuple[torch.Tensor, torch.Tensor]:
    total = torch.zeros(64, dtype=torch.float64)
    squared = torch.zeros(64, dtype=torch.float64)
    count = 0
    old_mean, old_std = frontend.mean.clone(), frontend.std.clone()
    frontend.mean.zero_(); frontend.std.fill_(1)
    for waveform in waveforms:
        features = frontend(waveform).squeeze(1).double()
        total += features.sum(dim=(0, 2))
        squared += features.square().sum(dim=(0, 2))
        count += features.shape[0] * features.shape[2]
    frontend.mean.copy_(old_mean); frontend.std.copy_(old_std)
    mean = total / count
    variance = squared / count - mean.square()
    return mean.float(), variance.clamp_min(0).sqrt().float()


def _decode_pcm(raw: bytes, sample_width: int) -> np.ndarray:
    """Decode integer PCM using the codec's fixed full-scale divisor."""
    if sample_width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 3:
        bytes_ = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        values = (bytes_[:, 0].astype(np.int32) | (bytes_[:, 1].astype(np.int32) << 8) |
                  (bytes_[:, 2].astype(np.int32) << 16))
        values = np.where(values & 0x800000, values | ~0xFFFFFF, values)
        return values.astype(np.float32) / 8388608.0
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise ValueError(f"unsupported PCM sample width: {sample_width}")


def decode_wav_fixed_scale(path: str | Path) -> tuple[np.ndarray, int]:
    """Decode mono PCM without peak, RMS, gain, or per-example normalization."""
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getcomptype() != "NONE":
            raise ValueError("expected uncompressed mono PCM")
        sample_rate = source.getframerate()
        values = _decode_pcm(source.readframes(source.getnframes()), source.getsampwidth())
    return values, sample_rate


def decode_pcm16_wav(path: str | Path, target_length: int, sample_rate: int = 16000,
                     offset: int = 0) -> np.ndarray:
    values, actual_rate = decode_wav_fixed_scale(path)
    if actual_rate != sample_rate:
        raise ValueError(f"expected {sample_rate}-Hz PCM, received {actual_rate} Hz")
    values = values[offset:offset + target_length]
    if len(values) >= target_length:
        return values[:target_length]
    return np.pad(values, (0, target_length - len(values)))


def deterministic_resample(waveform: torch.Tensor, source_rate: int, target_rate: int = 16000) -> torch.Tensor:
    if source_rate == target_rate:
        return waveform
    divisor = math.gcd(source_rate, target_rate)
    values = resample_poly(waveform.detach().cpu().numpy(), target_rate // divisor,
                           source_rate // divisor, padtype="constant")
    return torch.from_numpy(np.asarray(values, dtype=np.float32))
