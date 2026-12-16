"""2D building blocks, ported from NGAN layers.py (ResNet1d / EncoderBlock / DecoderBlock).

Kept from NGAN: dilated residual units with a 1x1 mix, ELU, strided-conv downsampling,
resize-then-convolve (nearest + conv) upsampling instead of transposed convs.
Changed: Conv1d -> Conv2d, no activation after the residual sum (keeps an identity path),
residual scaling, and FiLM conditioning on (modality, scale).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch: int, cond_dim: int, dilation: int = 1, res_scale: float = 0.2) -> None:
        super().__init__()
        self.conv0 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.conv1 = nn.Conv2d(ch, ch, 1)
        self.film = nn.Linear(cond_dim, 2 * ch)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        h = self.conv0(x)
        if self.film is not None:
            gamma, beta = self.film(cond)[:, :, None, None].chunk(2, dim=1)
            h = h * (1 + gamma) + beta
        h = F.elu(h)
        h = self.conv1(h)
        return x + self.res_scale * h


class Down(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 4, stride=2, padding=1)

    def forward(self, x):
        return F.elu(self.conv(x))


class Up(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)

    def forward(self, x):
        return F.elu(self.conv(F.interpolate(x, scale_factor=2, mode="nearest")))
