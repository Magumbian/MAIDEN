"""UnifiedSR2D: one 2D U-Net trunk shared by images and audio spectrograms.

Per-modality stems/heads, shared trunk, FiLM conditioning on (modality, scale).
Input is already at target resolution (bicubic-upsampled image / band-limited audio
spectrogram); the model predicts a residual on top of it (zero-init head => starts at the
input, which is what made the NGAN residual run work).

Modalities and channels:
  image  : 3 (RGB)
  audio1 : 2 (Re, Im of the mono STFT)            + 1 frequency-coordinate channel in the stem
  audio2 : 4 (Re, Im for L and R)                 + 1 frequency-coordinate channel in the stem
Mono audio uses its own stem/head: nothing is zero-padded to stereo.
"""
import torch
import torch.nn as nn
import math
import torch.nn.functional as F

from .blocks import Down, ResBlock, Up

MODALITIES = {"image": 3, "audio1": 2, "audio2": 4}
MOD_IDS = {"image": 0, "audio1": 1, "audio2": 2}


class WaveCodec(nn.Module):
    """Waveform <-> (B, 2, Fb, T') 'spectrogram-like' map with plain strided convolutions: NO FFT / STFT / iSTFT anywhere.

    analysis : Conv1d(1 -> 2*Fb, kernel k, stride hop); channels = [Re_0..Re_{Fb-1}, Im_0..Im_{Fb-1}] -> (B, 2, Fb, T')
    synthesis: ConvTranspose1d(2*Fb -> 1, kernel k, stride hop)
    Both are initialised as the Hann-windowed DFT basis (an STFT in conv form, Fb = k/2 bins, 4x overlap) and are LEARNED afterwards.
    The same power-law compression (|S|^comp, phase kept) as audio.py is applied elementwise.
    """

    def __init__(self, k: int = 256, hop: int = 64, comp: float = 0.3) -> None:
        super().__init__()
        self.k, self.hop, self.comp, self.fb = k, hop, comp, k // 2
        n = torch.arange(k, dtype=torch.float64)
        win = torch.hann_window(k, periodic=True, dtype=torch.float64)
        kk = torch.arange(self.fb, dtype=torch.float64)[:, None]
        ang = 2 * math.pi * kk * n / k
        a_cos, a_sin = win * torch.cos(ang), win * torch.sin(ang)
        self.analysis = nn.Parameter(torch.cat([a_cos, -a_sin], 0)[:, None, :].float())            # (2Fb, 1, k)
        c = torch.full((self.fb, 1), 2.0, dtype=torch.float64); c[0] = 1.0                          # one-sided spectrum: interior bins count twice
        norm = (k / hop) * float((win ** 2).mean()) * k                                              # sum of w^2 over overlapping frames, times k
        self.synthesis = nn.Parameter((torch.cat([c * a_cos, -c * a_sin], 0) / norm)[:, None, :].float())

    def _comp(self, r: torch.Tensor, power: float) -> torch.Tensor:
        mag = torch.sqrt((r ** 2).sum(1, keepdim=True) + 1e-8)
        return r * mag ** (power - 1)

    def analyse(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B,1,T), T % hop == 0 -> compressed (B, 2, Fb, T')."""
        x = F.pad(wav, (self.k // 2, self.k // 2), mode="reflect")
        co = F.conv1d(x, self.analysis, stride=self.hop)                                            # (B, 2Fb, T')
        return self._comp(co.reshape(co.shape[0], 2, self.fb, co.shape[-1]), self.comp)

    def synthesise(self, feat: torch.Tensor, length: int) -> torch.Tensor:
        """compressed (B, 2, Fb, T') -> wav (B,1,length)."""
        co = self._comp(feat, 1.0 / self.comp).reshape(feat.shape[0], 2 * self.fb, feat.shape[-1])
        y = F.conv_transpose1d(co, self.synthesis, stride=self.hop)
        return y[..., self.k // 2: self.k // 2 + length]


class UnifiedSR2D(nn.Module):
    def __init__(self, width: int = 48, n_res: int = 2, cond_dim: int = 64, max_scale: int = 8, wave_audio: bool = False) -> None:
        super().__init__()
        w = width
        # wave_audio=True: mono audio enters/leaves as a WAVEFORM (B,1,T) through a learned conv codec (no STFT/iSTFT at inference)
        self.codec = WaveCodec() if wave_audio else None
        self.stems = nn.ModuleDict({
            m: nn.Conv2d(c + (1 if m.startswith("audio") else 0), w, 3, padding=1)
            for m, c in MODALITIES.items()})
        self.heads = nn.ModuleDict({m: nn.Conv2d(w, c, 3, padding=1) for m, c in MODALITIES.items()})
        for h in self.heads.values():
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)
        self.mod_emb = nn.Embedding(len(MOD_IDS), cond_dim)
        self.scale_emb = nn.Embedding(max_scale + 1, cond_dim)

        def stack(ch, dils):
            return nn.ModuleList([ResBlock(ch, cond_dim, d) for d in dils])

        self.enc1 = stack(w, [1] * n_res)
        self.down1 = Down(w, 2 * w)
        self.enc2 = stack(2 * w, [1] * n_res)
        self.down2 = Down(2 * w, 4 * w)
        self.mid = stack(4 * w, [1, 2, 4, 1][: max(n_res, 2) + 2])
        self.up2 = Up(4 * w, 2 * w)
        self.fuse2 = nn.Conv2d(4 * w, 2 * w, 1)
        self.dec2 = stack(2 * w, [1] * n_res)
        self.up1 = Up(2 * w, w)
        self.fuse1 = nn.Conv2d(2 * w, w, 1)
        self.dec1 = stack(w, [1] * n_res)

    @staticmethod
    def _run(blocks, x, cond):
        for b in blocks:
            x = b(x, cond)
        return x

    def forward(self, x: torch.Tensor, modality: str, scale: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) in the modality's representation; scale: (B,) long.
        With wave_audio, modality 'audio1' takes a waveform (B,1,T) and returns a waveform (B,1,T)."""
        if self.codec is not None and modality == "audio1":
            T0 = x.shape[-1]
            with torch.autocast(x.device.type, enabled=False):
                wav = x.float()
                pad = (-T0) % self.codec.hop
                if pad:
                    wav = F.pad(wav, (0, pad))
                feat = self.codec.analyse(wav)
            res = self._forward_2d(feat, modality, scale) - feat                                      # residual in the coefficient domain
            with torch.autocast(x.device.type, enabled=False):
                # exact identity at init (head is zero-init) and independent of the codec's own reconstruction error:
                # out = x + [S(D(C + res)) - S(D(C))]
                y = self.codec.synthesise(feat + res.float(), wav.shape[-1]) - self.codec.synthesise(feat, wav.shape[-1])
            return x.float() + y[..., :T0]
        return self._forward_2d(x, modality, scale)

    def _forward_2d(self, x: torch.Tensor, modality: str, scale: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        return x + self.heads[modality](self.features(x, modality, scale))[..., :height, :width]

    def features(self, x: torch.Tensor, modality: str, scale: torch.Tensor, band_fraction: float = 1.0) -> torch.Tensor:
        """Return the shared trunk's features on the padded input grid."""
        if modality.startswith("audio"):
            f = torch.linspace(-1, -1 + 2 * band_fraction, x.shape[2], device=x.device, dtype=x.dtype)
            x = torch.cat([x, f[None, None, :, None].expand(x.shape[0], 1, -1, x.shape[3])], dim=1)
        H, W = x.shape[-2:]
        ph, pw = (-H) % 4, (-W) % 4
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        mid = torch.full_like(scale, MOD_IDS[modality])
        cond = None if self.mod_emb is None else self.mod_emb(mid) + self.scale_emb(scale)

        s1 = self._run(self.enc1, self.stems[modality](x), cond)
        s2 = self._run(self.enc2, self.down1(s1), cond)
        h = self._run(self.mid, self.down2(s2), cond)
        h = self._run(self.dec2, self.fuse2(torch.cat([self.up2(h), s2], 1)), cond)
        h = self._run(self.dec1, self.fuse1(torch.cat([self.up1(h), s1], 1)), cond)
        return h

def configure_film(model, mode):
    if mode == "none":
        model.mod_emb = model.scale_emb = None
        for layer in model.modules():
            if isinstance(layer, ResBlock):
                layer.film = None
    return model
