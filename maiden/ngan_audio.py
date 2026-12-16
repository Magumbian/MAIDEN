"""NGAN's low-resolution audio degradation, ported from github.com/Magumbian/NGAN (data.py, ssr_eval/lowpass.py, layers.cubic_upsampler).

Pipeline (per sample, 48 kHz mono):
  filter type  ~ random.choice(["butter", "cheby1", "ellip", "bessel"]), order 8, cutoff = rate/2, rate = 48000 // scale
  lowpass_filter = sosfiltfilt -> stft_hard_lowpass (resample_poly down/up) -> sosfiltfilt   (zero-phase, as in the repo)
  librosa.resample(48k -> rate)  ->  cubic-spline upsample back to 48 kHz  (layers.cubic_upsampler)
The repo's data.py draws the rate from [8000, 16000, 24000] (scales 6, 3, 2). Here the rate is tied to the sr2d scale (2/4/6 -> 24k/12k/8k) so the
scale-conditioned model and the NGAN x2/x4/x6 evaluation keep working; everything else is the repo's setup.
NOTE: the unified-trainer dataset (VCTKAudioSRDataset) lives only in a .pyc on the cluster; this port follows the repo's data.py.
"""
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline
from scipy.signal import bessel, butter, cheby1, ellip, resample_poly, sosfiltfilt

from .data import AudioSR, _read_wav

FILTER_TYPES = ["butter", "cheby1", "ellip", "bessel"]
ORDER = 8
SR = 48000


def _align(y, n):
    return np.pad(y, (0, n - len(y))) if len(y) < n else y[:n]


def _stft_hard_lowpass(x, ratio, fs):
    fs_down = int(ratio * fs)
    y = resample_poly(resample_poly(x, fs_down, fs), fs, fs_down)
    return _align(y, len(x))


def lowpass_filter(x, highcut, fs, order, ftype):
    hi = highcut / (0.5 * fs)
    sos = {"butter": lambda: butter(order, hi, btype="low", output="sos"),
           "cheby1": lambda: cheby1(order, 0.1, hi, btype="low", output="sos"),
           "ellip": lambda: ellip(order, 0.1, 60, hi, btype="low", output="sos"),
           "bessel": lambda: bessel(order, hi, btype="low", output="sos")}[ftype]()
    y = _align(sosfiltfilt(sos, x), len(x))
    y = _stft_hard_lowpass(y, hi, fs)
    return _align(sosfiltfilt(sos, y), len(x))


def _resample_down(z, rate):
    try:
        import librosa
        return librosa.resample(z, orig_sr=SR, target_sr=rate)
    except ImportError:  # local smoke-test fallback only (cluster has librosa)
        return resample_poly(z, rate, SR)


def cubic_upsampler(v, rate, target=SR):
    dur = len(v) / rate
    t0 = np.linspace(0, dur, len(v))
    t1 = np.linspace(0, dur, int(dur * target))
    return CubicSpline(t0, v, axis=-1)(t1)


def ngan_degrade(x: np.ndarray, scale: int, ftype: str = None) -> np.ndarray:
    """x: 1-D float array at 48 kHz -> degraded input of the same length."""
    rate = SR // scale
    ftype = ftype or random.choice(FILTER_TYPES)
    z = lowpass_filter(x.astype(np.float64), rate * 0.5, SR, ORDER, ftype)
    z = _resample_down(z.astype(np.float32), rate)
    return _align(cubic_upsampler(z, rate, SR), len(x)).astype(np.float32)


RATE_AUG_MIN, RATE_AUG_MAX = int(os.environ.get("RATE_AUG_MIN", 4000)), int(os.environ.get("RATE_AUG_MAX", 40000))   # env override for wider-range runs; defaults unchanged


def ngan_degrade_rate(x: np.ndarray, rate: int, ftype: str = None) -> np.ndarray:
    """Same as ngan_degrade but for an ARBITRARY low-res sample rate (Hz) instead of 48000 // integer scale."""
    z = ngan_native_rate(x, rate, ftype)
    return _align(cubic_upsampler(z, rate, SR), len(x)).astype(np.float32)


def ngan_native_rate(x: np.ndarray, rate: int, ftype: str = None) -> np.ndarray:
    """Return degraded samples on their native grid before interpolation."""
    ftype = ftype or random.choice(FILTER_TYPES)
    z = lowpass_filter(x.astype(np.float64), rate * 0.5, SR, ORDER, ftype)
    return _resample_down(z.astype(np.float32), rate).astype(np.float32, copy=False)


def draw_rate_scale(scales, rate_aug: float = 0.0):
    """-> (rate Hz, scale index). rate_aug = 0: NGAN's discrete draw (identical random stream to before). Otherwise with probability
    rate_aug the rate is log-uniform in [RATE_AUG_MIN, RATE_AUG_MAX] and the scale index is round(48000 / rate) clipped to [1, 8]."""
    s = random.choice(scales)
    if rate_aug > 0 and random.random() < rate_aug:
        rate = int(round(float(np.exp(random.uniform(np.log(RATE_AUG_MIN), np.log(RATE_AUG_MAX))))))
        return rate, int(min(max(round(SR / rate), 1), 8))
    return SR // s, s


class NganAudioSR(AudioSR):
    """AudioSR with NGAN's randomised low-pass + decimate + cubic-spline-upsample input (mono)."""

    def __getitem__(self, i):
        x, _ = _read_wav(self.files[i])
        x = torch.from_numpy(x)[random.randrange(x.shape[0])][None]
        if x.shape[-1] < self.seg:
            x = F.pad(x, (0, self.seg - x.shape[-1]))
        st = random.randint(0, x.shape[-1] - self.seg)
        x = x[:, st:st + self.seg]
        rate, s = draw_rate_scale(self.scales, getattr(self, "rate_aug", 0.0))
        lr = torch.from_numpy(ngan_degrade_rate(x[0].numpy(), rate))[None]
        return {"hr": x, "lr_up": lr, "scale": torch.tensor(s)}


class NganZipAudioSR(AudioSR):
    """NGAN training data exactly as NGAN/data.py VoiceDataset: files are `spk/file` entries read from the VCTK-0.92 zip (no extraction),
    one random `seg`-sample crop per file per draw (zero-padded if shorter), scale from `scales` (rate 48000//scale), random filter type,
    order-8 filter at 48 kHz -> librosa resample -> cubic-spline upsample (ngan_degrade). Mono source, so no channel pick."""

    ZIP = os.environ.get("VCTK_ZIP", os.path.expanduser("~/datasets/VCTK/VCTK-Corpus-0.92.zip"))

    def __init__(self, files, channels=1, scales=(2, 3, 6), seg=24000, train=True,
                 return_native=False, native_grids=None):
        self.files, self.channels, self.scales, self.seg, self.train, self.z = list(files), 1, list(scales), seg, train, None
        self.return_native = return_native
        self.native_grids = native_grids
        if not self.files:
            raise RuntimeError("no usable audio files")

    def __getitem__(self, i):
        import io, zipfile
        import soundfile as sf
        if self.z is None:  # one handle per DataLoader worker
            self.z = zipfile.ZipFile(self.ZIP)
        spk, f = self.files[i].split("/")
        x, sr = sf.read(io.BytesIO(self.z.read(f"wav48_silence_trimmed/{spk}/{f}")), dtype="float32", always_2d=True)
        assert sr == SR, sr
        x = torch.from_numpy(np.ascontiguousarray(x[:, 0]))[None]
        if x.shape[-1] < self.seg:
            x = F.pad(x, (0, self.seg - x.shape[-1]))
        st = random.randint(0, x.shape[-1] - self.seg)
        x = x[:, st:st + self.seg]
        rate, s = draw_rate_scale(self.scales, getattr(self, "rate_aug", 0.0))
        if self.return_native:
            low = ngan_native_rate(x[0].numpy(), rate)
            up = _align(cubic_upsampler(low, rate, SR), self.seg).astype(np.float32)
            grid = s
            if self.native_grids is not None:
                # Choose the smallest aligned grid that can represent the degraded bandwidth.
                grid = max(scale for scale in self.native_grids if rate * scale <= SR)
                grid_rate = SR // grid
                if grid_rate == SR:
                    low = up
                elif grid_rate != rate:
                    low = _align(cubic_upsampler(low, rate, grid_rate), self.seg // grid).astype(np.float32)
            return {"hr": x, "lr": torch.from_numpy(low)[None], "lr_up": torch.from_numpy(up)[None],
                    "scale": torch.tensor(s), "grid": grid}
        lr = torch.from_numpy(ngan_degrade_rate(x[0].numpy(), rate))[None]
        return {"hr": x, "lr_up": lr, "scale": torch.tensor(s)}
