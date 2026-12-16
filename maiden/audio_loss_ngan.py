"""NGAN's own generator reconstruction loss, vendored UNCHANGED from github.com/Magumbian/NGAN (layers.py ReconstructionLoss; model.py l_t).

g_loss in NGAN = 3*l_g/K + 3*l_feat/KL + l_t/10 + g_rec_loss. This module has the non-adversarial part (g_rec_loss + l_t/10); the adversarial
(hinge) + feature-matching terms need the MS-STFT discriminator (encodec/msstftd.py in the repo) and are NOT included here yet.
"""
import torch
import torch.nn as nn


class ReconstructionLoss(nn.Module):
    """Reconstruction loss from https://arxiv.org/pdf/2107.03312.pdf but uses STFT instead of mel-spectrogram (NGAN layers.py)."""

    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, input, target):
        loss = 0
        input = input.to(torch.float32)
        target = target.to(torch.float32)
        for i in range(6, 12):
            s = 2 ** i
            alpha = (s / 2) ** 0.5
            x = torch.stft(input, n_fft=s, hop_length=s // 4, win_length=s, normalized=True, onesided=True, return_complex=True)
            x = torch.abs(x)
            y = torch.stft(target, n_fft=s, hop_length=s // 4, win_length=s, normalized=True, onesided=True, return_complex=True)
            y = torch.abs(y)
            if x.shape[-1] > y.shape[-1]:
                x = x[:, :, :y.shape[-1]]
            elif x.shape[-1] < y.shape[-1]:
                y = y[:, :, :x.shape[-1]]
            loss += torch.mean(torch.abs(x - y))
            loss += alpha * torch.mean(torch.square(torch.log(x + self.eps) - torch.log(y + self.eps)))
        return loss / (12 - 6)


_rec = ReconstructionLoss()


def ngan_audio_loss(pred_wav, tgt_wav):
    """pred_wav, tgt_wav: (B, 1, T). = g_rec_loss + l_t / 10 of NGAN's generator step (adversarial terms excluded)."""
    return _rec(pred_wav[:, 0, :], tgt_wav[:, 0, :]) + torch.nn.functional.l1_loss(pred_wav, tgt_wav) / 10
