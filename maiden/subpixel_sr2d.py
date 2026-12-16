"""Low-resolution shared trunk with learned image and audio subpixel heads."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from .audio import COMP
from .model import MODALITIES, UnifiedSR2D

IMAGE_SCALES = (2, 3, 4)
AUDIO_SCALES = (2, 3, 6)
ROBUST_AUDIO_GRIDS = (1, 2, 3, 4, 6)
# Retain a 4:1 analysis-window-to-hop ratio with lengths divisible by all audio scales.
# The native and 48 kHz frames then share both time centres and bin spacing (Hz).
N_FFT, HOP = 1008, 252
N_BINS = N_FFT // 2 + 1


def collate_native(items):
    """Keep the original mixed-scale batch, stacking native inputs by shape."""
    items = sorted(items, key=lambda item: int(item.get("grid", item["scale"])))
    grouped = {}
    conditions = {}
    for item in items:
        scale = int(item["scale"])
        grid = item.get("grid", scale)
        grouped.setdefault(grid, []).append(item["lr"])
        if "grid" in item:
            conditions.setdefault(grid, []).append(scale)
    batch = {
        "hr": default_collate([item["hr"] for item in items]),
        "lr_up": default_collate([item["lr_up"] for item in items]),
        "lr": {scale: torch.stack(inputs) for scale, inputs in grouped.items()},
    }
    if conditions:
        batch["condition"] = {grid: torch.tensor(values) for grid, values in conditions.items()}
    return batch


def _power(features, exponent):
    magnitude = (features.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
    return features * magnitude.pow(exponent - 1)


def _analyse(waveform, scale):
    fft, hop = N_FFT // scale, HOP // scale
    wav = waveform[:, 0].float()
    window = torch.hann_window(fft, device=wav.device, dtype=wav.dtype)
    padding = "reflect" if wav.shape[-1] > fft // 2 else "constant"
    spec = torch.stft(wav, fft, hop, window=window, pad_mode=padding, return_complex=True)
    # Compensate for the shorter native window before compression.
    return _power(torch.stack((spec.real, spec.imag), dim=1) * scale, COMP)


def _synthesise(features, length):
    real, imag = _power(features, 1 / COMP).unbind(dim=1)
    spec = torch.complex(real, imag)
    window = torch.hann_window(N_FFT, device=real.device, dtype=real.dtype)
    return torch.istft(spec, N_FFT, HOP, window=window, length=length)[:, None]


class SubpixelSR2D(UnifiedSR2D):
    def __init__(self, width=48, n_res=2, audio_grids=AUDIO_SCALES):
        super().__init__(width, n_res)
        for modality, scales in (("image", IMAGE_SCALES), ("audio1", audio_grids)):
            channels = MODALITIES[modality]
            heads = nn.ModuleDict()
            for scale in scales:
                outputs = channels * (scale**2 if modality == "image" else scale)
                head = nn.Conv2d(width, outputs, 3, padding=1)
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
                heads[str(scale)] = head
            self.heads[modality] = heads

    def _image(self, x, scale):
        condition = torch.full((x.shape[0],), scale, dtype=torch.long, device=x.device)
        h = self.features(x, "image", condition)
        height, width = x.shape[-2:]
        residual = self.heads["image"][str(scale)](h)[..., :height, :width]
        return F.pixel_shuffle(residual, scale).float()

    def _audio(self, wav, scale, frames, condition):
        with torch.autocast(wav.device.type, enabled=False):
            x = _analyse(wav, scale)
        if x.shape[-1] < frames:
            raise ValueError(f"Native audio has {x.shape[-1]} frames but target needs {frames}")
        if condition is None:
            condition = torch.full((x.shape[0],), scale, dtype=torch.long, device=x.device)
        h = self.features(x[..., :frames], "audio1", condition, band_fraction=1 / scale)
        residual = self.heads["audio1"][str(scale)](h)[..., :x.shape[-2], :frames]
        # Map channel groups to contiguous bands. In band 0, bin i stays at bin i.
        return residual.reshape(x.shape[0], 2, -1, frames)[..., :N_BINS, :].float()

    def forward(self, native, modality, base, conditions=None):
        """Native grid groups and optional audio conditions follow the batch order."""
        if modality == "image":
            residual = torch.cat([self._image(x, scale) for scale, x in native.items()])
            return base + residual
        if modality != "audio1":
            raise ValueError(f"Unsupported subpixel modality {modality}")
        with torch.autocast(base.device.type, enabled=False):
            spectrum = _analyse(base, 1)
        residual = torch.cat([
            self._audio(wav, grid, spectrum.shape[-1], None if conditions is None else conditions[grid])
            for grid, wav in native.items()
        ])
        with torch.autocast(base.device.type, enabled=False):
            return _synthesise(spectrum + residual, base.shape[-1])
