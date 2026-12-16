"""Datasets. Image conventions follow NGAN image_data_onthefly.py (random scale, bicubic LR then bicubic up,
flips/rot90) but add a real held-out split: DIV2K_train_HR 0751-0800 are never trained on."""
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
HOLDOUT_DIR, HOLDOUT_FROM = "DIV2K_train_HR", 751


def _is_holdout(p: Path) -> bool:
    return p.parent.name == HOLDOUT_DIR and p.stem.isdigit() and int(p.stem) >= HOLDOUT_FROM


def list_images(root: str, split: str):
    paths = sorted(Path(d) / n for d, _, fs in os.walk(root, followlinks=True) for n in fs
                   if Path(n).suffix.lower() in IMG_EXTS)
    keep = [p for p in paths if _is_holdout(p) == (split == "val")]
    if not keep:
        raise RuntimeError(f"no {split} images under {root}")
    return keep


class ImageSR(Dataset):
    def __init__(self, root, split="train", scales=(2, 3, 4), patch=192, val_patch=252):
        self.paths, self.scales, self.split = list_images(root, split), list(scales), split
        self.patch = patch if split == "train" else val_patch
        assert all(self.patch % s == 0 for s in self.scales), "patch must be divisible by all scales"

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.item(i, None)

    def item(self, i, scale=None):
        hr = torch.from_numpy(np.array(Image.open(self.paths[i]).convert("RGB"))).permute(2, 0, 1).float() / 255
        p, train = self.patch, self.split == "train"
        if min(hr.shape[-2:]) < p:
            hr = F.interpolate(hr[None], size=(max(hr.shape[1], p), max(hr.shape[2], p)), mode="bicubic",
                               align_corners=False)[0]
        _, h, w = hr.shape
        t, l = (random.randint(0, h - p), random.randint(0, w - p)) if train else ((h - p) // 2, (w - p) // 2)
        hr = hr[:, t:t + p, l:l + p]
        if train:
            if random.random() < .5: hr = hr.flip(1)
            if random.random() < .5: hr = hr.flip(2)
            hr = torch.rot90(hr, random.randint(0, 3), [1, 2])
        s = scale or (random.choice(self.scales) if train else self.scales[i % len(self.scales)])
        lr = F.interpolate(hr[None], size=(p // s, p // s), mode="bicubic", align_corners=False)
        lr_up = F.interpolate(lr, size=(p, p), mode="bicubic", align_corners=False)[0]
        return {"hr": hr.clamp(0, 1).contiguous(), "lr_up": lr_up.clamp(0, 1), "scale": torch.tensor(s)}


def _read_wav(path):
    try:
        import soundfile as sf
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except ImportError:
        from scipy.io import wavfile
        sr, x = wavfile.read(str(path))
        x = x.astype(np.float32) / (np.iinfo(x.dtype).max if x.dtype.kind == "i" else 1.0)
        x = x[:, None] if x.ndim == 1 else x
    return x.T, sr  # (C, T)


class AudioSR(Dataset):
    """channels=1: mono samples (a random channel of stereo files is used, so stereo data also feeds the mono path);
    channels=2: only files that really have 2 channels. `files` is a list of wav paths (or a text file of paths)."""

    def __init__(self, files, channels=1, scales=(2, 4, 6), seg=16384, train=True):
        if isinstance(files, (str, Path)):
            files = [l.strip() for l in open(files) if l.strip()]
        self.files, self.channels, self.scales, self.seg, self.train = list(files), channels, list(scales), seg, train
        if channels == 2:
            self.files = [f for f in self.files if _read_wav(f)[0].shape[0] >= 2]
        if not self.files:
            raise RuntimeError("no usable audio files")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x, _ = _read_wav(self.files[i])
        x = torch.from_numpy(x)
        x = x[random.randrange(x.shape[0])][None] if self.channels == 1 else x[:2]
        if x.shape[-1] < self.seg:
            x = F.pad(x, (0, self.seg - x.shape[-1]))
        st = random.randint(0, x.shape[-1] - self.seg) if self.train else (x.shape[-1] - self.seg) // 2
        x = x[:, st:st + self.seg]
        s = random.choice(self.scales) if self.train else self.scales[i % len(self.scales)]
        from .audio import lowpass
        return {"hr": x, "lr_up": lowpass(x, s), "scale": torch.tensor(s)}


def loader(ds, batch, shuffle=True, workers=4):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, drop_last=shuffle,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
