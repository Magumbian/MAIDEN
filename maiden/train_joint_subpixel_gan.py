"""The established SR2D image and audio GAN losses for subpixel training."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .encodec.msstftd import MultiScaleSTFTDiscriminator
from .train_gan import MultiScaleD


def make_audio_discriminator():
    return MultiScaleSTFTDiscriminator(
        filters=32,
        hop_lengths=[256, 512, 128],
        win_lengths=[1024, 2048, 512],
        n_ffts=[1024, 2048, 512],
    )


def set_req(m, flag):
    for p in m.parameters():
        p.requires_grad_(flag)


def sync_grads(m, world):
    if world > 1:
        for p in m.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad)
                p.grad /= world


def audio_g_terms(D, fake, real):
    """NGAN model.py generator terms: l_g/K_scale and l_feat/KL_scale (normalisations copied exactly). fake/real: (B, 1, T)."""
    logits_fake, fmap_fake = D(fake)
    with torch.no_grad():
        _, fmap_real = D(real)
    l_g = l_feat = 0
    for i in range(len(fmap_real)):
        l_g = l_g + torch.mean(F.relu(1 - logits_fake[i])) / len(logits_fake)
        for j in range(len(fmap_real[i])):
            l_feat = l_feat + F.l1_loss(fmap_fake[i][j], fmap_real[i][j]) / torch.mean(torch.abs(fmap_real[i][j]))
    return l_g / len(fmap_real), l_feat / (len(fmap_real) * len(fmap_real[0]))


def audio_d_loss(D, fake, real):
    logits_real, _ = D(real)
    logits_fake, _ = D(fake)
    ld = 0
    for lr_, lf_ in zip(logits_real, logits_fake):
        ld = ld + torch.mean(F.relu(1 - lr_)) + torch.mean(F.relu(1 + lf_))
    return ld / len(logits_real)


def image_g_terms(D, fake, real):
    f_out, f_feat = D(fake.clamp(0, 1))
    with torch.no_grad():
        _, r_feat = D(real)
    adv = -sum(f.float().mean() for f in f_out) / len(f_out)
    fm = sum(F.l1_loss(a_.float(), b_.float()) for fa, fb in zip(f_feat, r_feat) for a_, b_ in zip(fa, fb)) / sum(len(fa) for fa in f_feat)
    return adv, fm


def image_d_loss(D, fake, real):
    r_out, _ = D(real)
    f_out, _ = D(fake.clamp(0, 1))
    return sum(F.relu(1 - r.float()).mean() + F.relu(1 + f.float()).mean() for r, f in zip(r_out, f_out)) / len(r_out)
