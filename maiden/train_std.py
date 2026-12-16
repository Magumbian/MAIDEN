"""sr2d image-only training on the STANDARD classical-SR protocol (DF2K train, MATLAB-bicubic LR, Y-channel PSNR/SSIM eval).

Differences to ~/sr2d/train.py (which used non-antialiased F.interpolate LR and a 50-image DIV2K hold-out):
  * LR = MATLAB-compatible antialiased bicubic of the HR patch (+ margin so the border is not an artefact), uint8-quantised, then
    bicubic-upsampled and uint8-quantised again = exactly the model input of std_protocol.evaluate_set;
  * ALL 3450 DF2K images are used for training (benchmarks are separate: Set5/Set14/BSD100/Urban100/DIV2K_valid);
  * one scale-conditioned model for x2/x3/x4 (random scale per step), DDP over torchrun ranks, cosine LR schedule;
  * eval on Set5+Set14 (all scales) every --eval-every steps, full benchmark table at the end (rank 0).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from .model import UnifiedSR2D  # noqa: E402
from . import std_protocol as P  # noqa: E402
from .matlab_functions import imresize  # noqa: E402

SCALES = (2, 3, 4)
ALIGN = 12  # lcm(2,3,4): HR crop offsets that are multiples of 12 keep the LR sampling phase identical for every scale


class StdImages(Dataset):
    def __init__(self, roots, patch=192, margin=24, return_native=False):
        self.paths = [p for r in roots for p in P.list_set(r)]
        assert patch % ALIGN == 0 and margin % ALIGN == 0
        self.patch, self.margin = patch, margin
        self.return_native = return_native

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        hr_full, _ = P.load_rgb(self.paths[i])
        p, m = self.patch, self.margin
        big = p + 2 * m
        h, w = hr_full.shape[:2]
        if h < big or w < big:
            hr_full = np.pad(hr_full, ((0, max(0, big - h)), (0, max(0, big - w)), (0, 0)), mode="reflect")
            h, w = hr_full.shape[:2]
        # offsets on the ALIGN grid
        t = random.randint(0, (h - big) // ALIGN) * ALIGN
        l = random.randint(0, (w - big) // ALIGN) * ALIGN
        hr = hr_full[t:t + big, l:l + big]
        if random.random() < .5: hr = hr[:, ::-1]
        if random.random() < .5: hr = hr[::-1]
        hr = np.ascontiguousarray(np.rot90(hr, random.randint(0, 3)))
        s = random.choice(SCALES)
        lr = P.make_lr(hr, s)                       # uint8, antialiased MATLAB bicubic
        up = P.bicubic_up(lr, s, (big, big))        # float [0,1], uint8-quantised
        sl = slice(m, m + p)
        hr_t = torch.from_numpy(hr[sl, sl].copy()).permute(2, 0, 1).float() / 255
        up_t = torch.from_numpy(np.ascontiguousarray(up[sl, sl])).permute(2, 0, 1).float()
        item = {"hr": hr_t, "lr_up": up_t, "scale": torch.tensor(s)}
        if self.return_native:
            low = slice(m // s, (m + p) // s)
            item["lr"] = torch.from_numpy(lr[low, low].copy()).permute(2, 0, 1).float() / 255
        return item


def seed_worker(wid):
    torch.set_num_threads(1)
    s = torch.initial_seed() % 2 ** 32
    random.seed(s); np.random.seed(s)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model, dev, sets, root, limit=0, native=False):
    model.eval()
    out = {}
    for name in sets:
        for s in SCALES:
            if native:
                fn = lambda lr, up, sc: model({sc: lr}, "image", up)
            else:
                fn = lambda x, sc: model(x, "image", torch.tensor([sc], device=dev))
            ps, ss, n = P.evaluate_set(os.path.join(root, name), s, fn, device=dev, limit=limit, native=native)
            out[f"{name}_x{s}"] = {"psnr": ps, "ssim": ss, "n": n}
    model.train()
    return out


def fmt(res):
    return " ".join(f"{k}={v['psnr']:.3f}" for k, v in res.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--train-roots", default=os.path.expanduser("~/datasets/DF2K/DIV2K_train_HR") + "," + os.path.expanduser("~/datasets/DF2K/Flickr2K_HR"))
    ap.add_argument("--bench-root", default=os.path.expanduser("~/datasets/SRbench"))
    ap.add_argument("--width", type=int, default=48); ap.add_argument("--n-res", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8, help="per GPU")
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--steps", type=int, default=300000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--time-limit-min", type=float, default=0)
    ap.add_argument("--final-sets", default="Set5,Set14,BSD100,Urban100,DIV2K_valid")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local)
    dev = f"cuda:{local}" if use_cuda else "cpu"
    if world > 1:
        from datetime import timedelta
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
    random.seed(1234 + rank); torch.manual_seed(1234 + rank); np.random.seed(1234 + rank)
    run = Path(a.run_dir); run.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    model = UnifiedSR2D(a.width, a.n_res).to(dev)
    for name in ("audio1", "audio2"):  # image-only: keep unused modality params out of DDP / the optimizer
        for p in list(model.stems[name].parameters()) + list(model.heads[name].parameters()):
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        print(f"trainable params: {n_params(model) / 1e6:.3f}M (width {a.width}, n_res {a.n_res})", flush=True)
    opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.99))
    step = 0
    last = run / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        if rank == 0:
            print(f"resumed {last} at step {step}", flush=True)
    dmodel = DDP(model, device_ids=[local]) if world > 1 else model

    ds = StdImages(a.train_roots.split(","), a.patch)
    if rank == 0:
        print(f"train images: {len(ds)}", flush=True)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=use_cuda,
                    persistent_workers=a.workers > 0, worker_init_fn=seed_worker, prefetch_factor=4 if a.workers else None)

    def batches():
        while True:
            for b in dl:
                yield b
    it = batches()

    t0, acc = time.time(), []
    stop = False
    while step < a.steps and not stop:
        lr = a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        lr *= min(1.0, (step + 1) / a.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        b = next(it)
        hr, up, sc = b["hr"].to(dev, non_blocking=True), b["lr_up"].to(dev, non_blocking=True), b["scale"].to(dev)
        with torch.autocast(dev.split(":")[0], dtype=torch.bfloat16, enabled=use_cuda):
            loss = F.l1_loss(dmodel(up, "image", sc).float(), hr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        acc.append(loss.item())
        if step % a.log_every == 0 and rank == 0:
            print(f"step {step} l1={sum(acc) / len(acc):.5f} lr={lr:.2e} {(time.time() - t0) / a.log_every:.3f}s/step "
                  f"elapsed {(time.time() - t_start) / 60:.1f}min", flush=True)
            acc, t0 = [], time.time()
        if a.time_limit_min:
            st = torch.tensor([float((time.time() - t_start) / 60 > a.time_limit_min)], device=dev)
            if world > 1:
                dist.all_reduce(st)
            stop = st.item() > 0
        if rank == 0 and (step % a.ckpt_every == 0 or stop or step == a.steps):
            tmp = f"{last}.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a)}, tmp)
            os.replace(tmp, last)
        if a.eval_every and step % a.eval_every == 0 and rank == 0:
            r = evaluate(model, dev, ["Set5", "Set14"], a.bench_root, limit=2 if a.smoke else 0)
            print(f"EVAL step {step} " + fmt(r), flush=True)
        if world > 1 and a.eval_every and step % a.eval_every == 0:
            dist.barrier()
        if a.smoke and step >= 3:
            break
    if rank == 0 and (step >= a.steps or a.smoke):
        res = evaluate(model, dev, a.final_sets.split(","), a.bench_root, limit=2 if a.smoke else 0)
        (run / "final_eval.json").write_text(json.dumps({"step": step, "params_M": n_params(model) / 1e6, "results": res}, indent=1))
        print("FINAL " + fmt(res), flush=True)
    if world > 1:
        dist.barrier()


if __name__ == "__main__":
    main()
