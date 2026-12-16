"""Standard classical-SR evaluation protocol (EDSR / RCAN / SwinIR / HAT style), following BasicSR's conventions:
  * HR is mod-cropped to a multiple of the scale;
  * LR = MATLAB-compatible antialiased bicubic downscale (matlab_functions.imresize), quantised to uint8;
  * the model sees the bicubic-upsampled LR (matlab imresize, clipped, uint8-rounded) -- also the 'bicubic' baseline row;
  * PSNR / SSIM on the Y channel (BT.601, MATLAB rgb2ycbcr range 16-235, uint8-rounded like BasicSR's to_y_channel),
    after cropping `scale` border pixels, SR output clipped and rounded to uint8.
"""
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .matlab_functions import imresize

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_set(root):
    return sorted(p for p in Path(root).iterdir() if p.suffix.lower() in IMG_EXTS)


def load_rgb(p):
    """uint8 HxWx3 and a flag: grayscale files are replicated to 3 channels but their 'Y' is the gray value itself
    (standard practice: MATLAB eval scripts skip rgb2ycbcr for grayscale images)."""
    im = Image.open(p)
    return np.array(im.convert("RGB")), im.mode in ("L", "LA", "1", "I;16")


def modcrop(img, s):
    h, w = img.shape[:2]
    return img[: h - h % s, : w - w % s]


def to_u8(x):
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def make_lr(hr_u8, s):
    """MATLAB-style antialiased bicubic downscale of a uint8 HR image -> uint8 LR."""
    return to_u8(imresize(hr_u8.astype(np.float64) / 255.0, 1.0 / s))


def bicubic_up(lr_u8, s, out_hw=None):
    up = imresize(lr_u8.astype(np.float64) / 255.0, float(s))
    if out_hw is not None:
        assert up.shape[:2] == tuple(out_hw), (up.shape, out_hw)
    return np.clip(np.round(up * 255.0), 0, 255) / 255.0  # float [0,1], uint8-quantised


def rgb_to_y_u8(img_u8):
    """MATLAB rgb2ycbcr luma, uint8-rounded (what BasicSR's to_y_channel returns for uint8 input)."""
    x = img_u8.astype(np.float64) / 255.0
    y = np.dot(x, [65.481, 128.553, 24.966]) + 16.0
    return np.round(y).astype(np.uint8)


def luma(img_u8, gray):
    return img_u8[..., 0] if gray else rgb_to_y_u8(img_u8)


def psnr_y(a_u8, b_u8, border, gray=False):
    a, b = luma(a_u8, gray).astype(np.float64), luma(b_u8, gray).astype(np.float64)
    if border:
        a, b = a[border:-border, border:-border], b[border:-border, border:-border]
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse))


def _gauss_window(size=11, sigma=1.5):
    ax = np.arange(size) - (size - 1) / 2.0
    k = np.exp(-(ax ** 2) / (2 * sigma ** 2)); k /= k.sum()
    return torch.from_numpy(np.outer(k, k))[None, None]


_WIN = _gauss_window()


def ssim_y(a_u8, b_u8, border, gray=False):
    a, b = luma(a_u8, gray).astype(np.float64), luma(b_u8, gray).astype(np.float64)
    if border:
        a, b = a[border:-border, border:-border], b[border:-border, border:-border]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    x, y = torch.from_numpy(a)[None, None], torch.from_numpy(b)[None, None]
    f = lambda t: F.conv2d(t, _WIN)  # valid conv == BasicSR's filter2D(...)[5:-5, 5:-5] for the symmetric window
    mu1, mu2 = f(x), f(y)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1, s2, s12 = f(x * x) - mu1_sq, f(y * y) - mu2_sq, f(x * y) - mu12
    m = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return float(m.mean())


@torch.no_grad()
def evaluate_set(root, scale, model_fn=None, device="cuda", limit=0, native=False):
    """Evaluate the model on bicubic inputs, also passing native LR when requested."""
    ps, ss = [], []
    paths = list_set(root)
    if limit:
        paths = paths[:limit]
    for p in paths:
        hr, gray = load_rgb(p)
        hr = modcrop(hr, scale)
        lr = make_lr(hr, scale)
        up = bicubic_up(lr, scale, hr.shape[:2])
        if model_fn is None:
            sr_u8 = to_u8(up)
        else:
            x = torch.from_numpy(up).permute(2, 0, 1)[None].float().to(device)
            if native:
                low = torch.from_numpy(lr).permute(2, 0, 1)[None].to(device, dtype=torch.float32) / 255
                pred = model_fn(low, x, scale)
            else:
                pred = model_fn(x, scale)
            sr = pred.clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
            sr_u8 = to_u8(sr)
        ps.append(psnr_y(sr_u8, hr, scale, gray)); ss.append(ssim_y(sr_u8, hr, scale, gray))
    return float(np.mean(ps)), float(np.mean(ss)), len(paths)


# published bicubic rows (Y channel, MATLAB bicubic, shave = scale), from memory of the standard SR tables -- used only as a sanity check
REF_BICUBIC = {"Set5": {2: 33.66, 3: 30.39, 4: 28.42}, "Set14": {2: 30.24, 3: 27.55, 4: 26.00},
               "BSD100": {2: 29.56, 3: 27.21, 4: 25.96}, "Urban100": {2: 26.88, 3: 24.46, 4: 23.14}}

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/datasets/SRbench"))
    ap.add_argument("--sets", default="Set5,Set14,BSD100,Urban100,DIV2K_valid")
    ap.add_argument("--scales", default="2,3,4")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    print("bicubic baseline (Y-channel, shave=scale); ref = published bicubic row from memory")
    for name in a.sets.split(","):
        for s in [int(x) for x in a.scales.split(",")]:
            psnr, ssim, n = evaluate_set(os.path.join(a.root, name), s, None, limit=a.limit)
            ref = REF_BICUBIC.get(name, {}).get(s)
            print(f"{name:12s} x{s} n={n:3d} PSNR {psnr:.3f} SSIM {ssim:.4f}" + (f"  (ref {ref:.2f}, diff {psnr - ref:+.3f})" if ref else ""), flush=True)
