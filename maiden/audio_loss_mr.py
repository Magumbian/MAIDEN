"""Magnitude-domain multi-resolution STFT loss for the audio path (replaces the complex-L1 loss that pushes unpredictable-phase HF bins to zero).

Computed on the RECONSTRUCTED waveform (iSTFT of the model output), so the phase of newly synthesised bands is unconstrained apart from STFT
consistency; only magnitudes are matched:
  per resolution (n_fft, hop): spectral convergence ||Mt-Mp||_F/||Mt||_F  +  L1 of log10 power  (power floor 1e-10, same floor as the LSD metric)
  NO term equals the evaluation metric (LSD: n_fft 2048 hop 512, rms over frequency): training on the metric would inflate the reported number.
  The loss is the standard multi-resolution STFT recipe; its finest resolution uses hop 240, so no training resolution coincides with the eval STFT.
  + w_wav * waveform L1 (keeps the low band aligned; small on purpose, it also drives regression-to-the-mean on HF)
"""
import torch

RES = ((256, 64), (512, 128), (1024, 256), (2048, 240))
_win = {}


def _stft_pow(x, n_fft, hop):
    key = (n_fft, x.device)
    if key not in _win:
        _win[key] = torch.hann_window(n_fft, device=x.device)
    S = torch.stft(x.reshape(-1, x.shape[-1]), n_fft, hop, window=_win[key], return_complex=True)
    return S.real ** 2 + S.imag ** 2


def mr_loss(pred, tgt, w_wav=1.0):
    tot = 0.0
    for n_fft, hop in RES:
        Pp, Pt = _stft_pow(pred, n_fft, hop), _stft_pow(tgt, n_fft, hop)
        mp, mt = torch.sqrt(Pp + 1e-10), torch.sqrt(Pt + 1e-10)
        sc = torch.linalg.vector_norm(mt - mp) / torch.linalg.vector_norm(mt)
        lm = (torch.log10(Pt + 1e-10) - torch.log10(Pp + 1e-10)).abs().mean()
        tot = tot + (sc + lm) / len(RES)
    wav = (pred - tgt).abs().mean()
    return tot + w_wav * wav
