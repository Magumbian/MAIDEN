"""Audio <-> spectrogram representation for the 2D model.

Waveform (B, C, T) -> complex STFT -> power-law compressed (|S|^0.3, phase kept)
-> real tensor (B, 2C, F, T') with channel order [c0_re, c0_im, c1_re, ...].
Band-limited input is made by brick-wall low-pass in the FFT domain (ideal band-limited
interpolation); this replaces NGAN's cubic-spline upsampling of a decimated signal.
"""
import torch

N_FFT, HOP, COMP = 1024, 256, 0.3
_EPS = 1e-8


def _win(x):
    return torch.hann_window(N_FFT, device=x.device)


def lowpass(wav: torch.Tensor, scale: int) -> torch.Tensor:
    """Keep only the bottom 1/scale of the band (what a decimate-by-scale then ideal upsample leaves)."""
    n = wav.shape[-1]
    S = torch.fft.rfft(wav, dim=-1)
    S[..., int(S.shape[-1] / scale):] = 0
    return torch.fft.irfft(S, n=n, dim=-1)


def replace_low(pred: torch.Tensor, ref: torch.Tensor, scale: int, margin: float = 0.05) -> torch.Tensor:
    """Optional low-band replacement (inference only): below the input bandwidth (bottom 1/scale of the spectrum) use the
    known low-res input `ref` instead of the model output; above it keep the model. Raised-cosine crossfade over the top
    `margin` fraction of the input band, since real input filters roll off before Nyquist. pred, ref: (..., T)."""
    n = pred.shape[-1]
    P, R = torch.fft.rfft(pred, dim=-1), torch.fft.rfft(ref, dim=-1)
    F = P.shape[-1]
    hi = int(F / scale)
    lo = int(hi * (1 - margin))
    w = torch.zeros(F, device=pred.device)
    w[:lo] = 1
    if hi > lo:
        w[lo:hi] = 0.5 * (1 + torch.cos(torch.linspace(0, 3.141592653589793, hi - lo, device=pred.device)))
    return torch.fft.irfft(w * R + (1 - w) * P, n=n, dim=-1)


def wav_to_feat(wav: torch.Tensor) -> torch.Tensor:
    B, C, T = wav.shape
    S = torch.stft(wav.reshape(B * C, T), N_FFT, HOP, window=_win(wav), return_complex=True)
    r = torch.view_as_real(S)                                        # (BC, F, T', 2)
    mag = torch.sqrt((r ** 2).sum(-1, keepdim=True) + _EPS)
    r = r * mag ** (COMP - 1)
    r = r.reshape(B, C, *r.shape[1:]).permute(0, 1, 4, 2, 3)          # (B, C, 2, F, T')
    return r.reshape(B, C * 2, r.shape[-2], r.shape[-1])


def feat_to_wav(feat: torch.Tensor, length: int) -> torch.Tensor:
    B, C2, Fq, Tf = feat.shape
    C = C2 // 2
    r = feat.reshape(B, C, 2, Fq, Tf).permute(0, 1, 3, 4, 2).reshape(B * C, Fq, Tf, 2).contiguous()
    mag = torch.sqrt((r ** 2).sum(-1, keepdim=True) + _EPS)
    r = r * mag ** (1.0 / COMP - 1)
    wav = torch.istft(torch.view_as_complex(r), N_FFT, HOP, window=_win(feat), length=length)
    return wav.reshape(B, C, length)


def audio_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """L1 on compressed complex + L1 on log-magnitude (same domain as the model output)."""
    def logmag(f):
        B, C2, Fq, Tf = f.shape
        r = f.reshape(B, C2 // 2, 2, Fq, Tf)
        return torch.log(torch.sqrt((r ** 2).sum(2) + _EPS))
    return (pred - tgt).abs().mean() + 0.5 * (logmag(pred) - logmag(tgt)).abs().mean()


def lsd(a: torch.Tensor, b: torch.Tensor) -> float:
    """Log-spectral distance, same definition as NGAN eval_audio.py (n_fft 2048, hop 512)."""
    def p(x):
        S = torch.stft(x.reshape(-1, x.shape[-1]), 2048, 512, window=torch.hann_window(2048, device=x.device),
                       return_complex=True)
        return S.abs() ** 2 + 1e-10
    d = torch.log10(p(a)) - torch.log10(p(b))
    return float(torch.sqrt((d ** 2).mean(dim=-2)).mean())
