import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class PatchD(nn.Module):
    def __init__(self, cin=3, ch=48):
        super().__init__()
        sn = spectral_norm
        self.layers = nn.ModuleList([
            nn.Sequential(sn(nn.Conv2d(cin, ch, 3, padding=1)), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(ch, 2 * ch, 4, 2, 1)), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(2 * ch, 4 * ch, 4, 2, 1)), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(4 * ch, 4 * ch, 3, padding=1)), nn.LeakyReLU(0.2)),
        ])
        self.out = sn(nn.Conv2d(4 * ch, 1, 3, padding=1))

    def forward(self, x):
        feats = []
        for l in self.layers:
            x = l(x)
            feats.append(x)
        return self.out(x), feats


class MultiScaleD(nn.Module):
    def __init__(self, n=2, ch=48):
        super().__init__()
        self.ds = nn.ModuleList([PatchD(ch=ch) for _ in range(n)])

    def forward(self, x):
        outs, feats = [], []
        for d in self.ds:
            o, f = d(x)
            outs.append(o); feats.append(f)
            x = F.avg_pool2d(x, 3, 2, 1, count_include_pad=False)
        return outs, feats
