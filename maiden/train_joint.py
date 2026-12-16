"""sr2d JOINT image + mono-audio training on the standard image protocol (interference experiment).

Question: does image quality (standard protocol, see train_std.py) hold up when the shared trunk also learns audio?

Arms (all width 48, same eval):
  reference  : train_std.py (image only, 300k steps)  == --mix image:1 here (should reproduce it; sanity arm, optional)
  joint      : --mix image:3,audio1:1   image schedule (steps, LR cosine, batch) identical to the reference; audio steps are EXTRA
  warm start : --init-from <reference last.pt> (+ --lr smaller) to check forgetting
  audio-only : --mix audio1:1 --steps N   (separates "audio is hard" from "audio interferes")

Design points
  * The modality of global step g is drawn from random.Random(seed*1000003+g), so every DDP rank picks the SAME modality on the same
    step (a mismatch would hang the gradient all-reduce) and resuming from a checkpoint replays the same schedule.
  * Progress / LR schedule / stop condition count steps of the PRIMARY modality only (image if in the mix, else audio1), so the image
    update count and cosine schedule are the same as the image-only reference no matter how many audio steps are interleaved.
  * DDP with find_unused_parameters=True (stems/heads of the other modality get no gradient on a step; Adam skips params whose grad is None).
  * Audio features / loss run outside autocast (STFT in fp32); only the trunk runs in bf16.
  * Audio eval = LSD (n_fft 2048, hop 512, same definition as NGAN eval_audio.py) at x2/x4/x6 on held-out SPEAKERS, centre 16384-sample segment.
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
from torch.utils.data import DataLoader

from . import audio as A  # noqa: E402
from .data import AudioSR, _read_wav  # noqa: E402
from .model import UnifiedSR2D  # noqa: E402
from .subpixel_sr2d import AUDIO_SCALES as SUBPIXEL_AUDIO_SCALES  # noqa: E402
from .subpixel_sr2d import ROBUST_AUDIO_GRIDS, SubpixelSR2D, collate_native  # noqa: E402
from . import ngan_audio as NA  # noqa: E402
from . import audio_loss_mr as MR  # noqa: E402
from . import audio_loss_ngan as NL  # noqa: E402
from . import train_std as T  # noqa: E402

AUDIO_SCALES = (2, 4, 6)  # overridden by --audio-scales in main()


WAVE = False   # --audio-frontend conv: the model takes/returns a waveform itself (no STFT/iSTFT in the forward path)


def audio_fwd(m_, x, sc, length, native=None):
    """Mono audio forward: x (B,1,T) low-res waveform -> predicted waveform (B,1,T)."""
    if native is not None:
        return m_(native, "audio1", x).float()
    if WAVE:
        return m_(x, "audio1", sc).float()
    return A.feat_to_wav(m_(A.wav_to_feat(x), "audio1", sc).float(), length)


def read_list(p):
    return [l.strip() for l in open(p) if l.strip()]


@torch.no_grad()
def eval_audio(model, dev, files, seg=16384, degrade="ngan", filters=None, subpixel=False):
    """Mean LSD(input, HR) and LSD(model, HR) per scale over `files` (centre segment; every file at every scale).
    degrade="ngan": NGAN input (filter -> decimate -> cubic spline); each file uses filter FILTER_TYPES[i % 4], or every filter in `filters`
    if given (keys then get a _<filter> suffix as well as the overall mean). degrade="brickwall": the original FFT low-pass."""
    model.eval()
    agg = {s: [] for s in AUDIO_SCALES}
    per = {}
    for fi, f in enumerate(files):
        x, _ = _read_wav(f)
        x = torch.from_numpy(x)[:1]
        if x.shape[-1] < seg:
            x = F.pad(x, (0, seg - x.shape[-1]))
        st = (x.shape[-1] - seg) // 2
        hr = x[:, st:st + seg][None].to(dev)
        for s in AUDIO_SCALES:
            for ft in ([None] if degrade != "ngan" else (filters or [NA.FILTER_TYPES[fi % len(NA.FILTER_TYPES)]])):
                native = None
                if subpixel:
                    rate = NA.SR // s
                    low = NA.ngan_native_rate(hr[0, 0].cpu().numpy(), rate, ft)
                    up = NA._align(NA.cubic_upsampler(low, rate, NA.SR), seg).astype(np.float32)
                    native = {s: torch.from_numpy(low)[None, None].to(dev)}
                    lr = torch.from_numpy(up)[None, None].to(dev)
                elif degrade == "ngan":
                    lr = torch.from_numpy(NA.ngan_degrade(hr[0, 0].cpu().numpy(), s, ft))[None, None].to(dev)
                else:
                    lr = A.lowpass(hr, s)
                pred = audio_fwd(model, lr, torch.tensor([s], device=dev), seg, native=native)
                r = (A.lsd(lr, hr), A.lsd(pred, hr))
                agg[s].append(r)
                if filters:
                    per.setdefault((s, ft), []).append(r)
    model.train()
    out = {}
    for s, v in agg.items():
        out[f"audio1_x{s}_lsd_input"] = sum(a for a, _ in v) / len(v)
        out[f"audio1_x{s}_lsd_model"] = sum(b for _, b in v) / len(v)
    for (s, ft), v in per.items():
        out[f"audio1_x{s}_{ft}_lsd_input"] = sum(a for a, _ in v) / len(v)
        out[f"audio1_x{s}_{ft}_lsd_model"] = sum(b for _, b in v) / len(v)
    out["audio_n_files"] = len(files)
    return out


def modality_at(g, seed, mods, wts):
    return random.Random(seed * 1000003 + g).choices(mods, wts)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume-source")
    ap.add_argument("--film-conditioning",choices=["full","none"],default="full")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mix", default="image:3,audio1:1", help="sampling weights per global step, e.g. image:3,audio1:1")
    ap.add_argument("--train-roots", default=os.path.expanduser("~/datasets/DF2K/DIV2K_train_HR") + "," + os.path.expanduser("~/datasets/DF2K/Flickr2K_HR"))
    ap.add_argument("--bench-root", default=os.path.expanduser("~/datasets/SRbench"))
    ap.add_argument("--audio-train", default=os.path.expanduser("~/datasets/VCTK/vctk_mic1_train_150.txt"))
    ap.add_argument("--audio-heldout", default=os.path.expanduser("~/datasets/VCTK/vctk_mic1_heldout_150.txt"))
    ap.add_argument("--audio-scales", default="2,4,6", help="audio scales drawn in training (rate 48000//scale); NGAN: 2,3,6 = 24k,16k,8k")
    ap.add_argument("--audio-zip", action="store_true", help="--audio-train lists `spk/file` entries read from the VCTK-0.92 zip with NGAN's data.py pipeline (ngan_audio.NganZipAudioSR)")
    ap.add_argument("--audio-eval-n", type=int, default=150, help="held-out files for periodic eval (final eval uses all)")
    ap.add_argument("--degrade", default="ngan", choices=["ngan", "brickwall"],
                    help="audio low-res input: NGAN's random-filter + decimate + cubic-spline pipeline (default) or the original FFT brick-wall")
    ap.add_argument("--audio-final-n", type=int, default=300, help="held-out files for the FINAL audio eval (every NGAN filter type per file)")
    ap.add_argument("--audio-loss", default="orig", choices=["orig", "mr", "ngan"],
                    help="orig: L1 on compressed complex + 0.5 L1 log-mag (sr2d/audio.py); mr: my own multi-res STFT loss (superseded); ngan: NGAN's own g_rec_loss + l_t/10 (no adversarial terms yet)")
    ap.add_argument("--mr-w-wav", type=float, default=1.0, help="weight of the waveform-L1 term inside the mr loss")
    ap.add_argument("--audio-w", type=float, default=1.0, help="weight of the audio loss")
    ap.add_argument("--rate-aug", type=float, default=0.0,
                    help="AUDIO only: probability that a training sample uses a RANDOM low-res rate (log-uniform 4k-40k Hz, scale index = round(48000/rate)) instead of NGAN's discrete --audio-scales")
    ap.add_argument("--scale-drop", type=float, default=0.0,
                    help="AUDIO only: with this probability per sample the scale index is replaced by 0 = a learned 'rate unknown' token (row 0 of scale_emb is otherwise unused), so the model also works without a rate hint on unseen rates")
    ap.add_argument("--audio-frontend", default="stft", choices=["stft", "conv"],
                    help="stft: waveform -> STFT -> model -> iSTFT (default); conv: learned strided-conv codec INSIDE the model, waveform in/out, no STFT at inference (training losses unchanged; needs --audio-loss ngan|mr)")
    ap.add_argument("--width", type=int, default=48); ap.add_argument("--n-res", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8, help="image batch per GPU")
    ap.add_argument("--batch-audio", type=int, default=8, help="audio batch per GPU")
    ap.add_argument("--patch", type=int, default=192); ap.add_argument("--seg", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--steps", type=int, default=300000, help="steps of the PRIMARY modality (image if in --mix, else audio1)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--init-from", default="", help="warm start weights (model only; fresh optimizer, step 0)")
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--workers-audio", type=int, default=2)
    ap.add_argument("--time-limit-min", type=float, default=0)
    ap.add_argument("--final-sets", default="Set5,Set14,BSD100,Urban100,DIV2K_valid")
    ap.add_argument("--plateau", action="store_true", help="validation-driven schedule: constant LR, x--decay on plateau, stop after --max-decays plateaus; --steps is only a safety cap")
    ap.add_argument("--subpixel", action="store_true", help="run the shared trunk on the native grids with modality- and scale-specific subpixel output heads")
    ap.add_argument("--gan-image", action="store_true", help="use image PatchGAN and feature matching on subpixel image steps")
    ap.add_argument("--gan-audio", action="store_true", help="use NGAN's MS-STFT discriminator on subpixel audio steps")
    ap.add_argument("--d-warmup", type=int, default=1000, help="global steps before adding adversarial terms to the generator loss")
    ap.add_argument("--patience", type=int, default=3, help="evals without improvement of EITHER val metric before a decay / stop")
    ap.add_argument("--max-decays", type=int, default=4); ap.add_argument("--decay", type=float, default=0.3)
    ap.add_argument("--tol-img", type=float, default=0.005, help="dB: min val PSNR gain that counts as improvement")
    ap.add_argument("--tol-aud", type=float, default=0.003, help="min val LSD drop that counts as improvement")
    ap.add_argument("--val-img-set", default="DIV2K_valid"); ap.add_argument("--val-img-n", type=int, default=25)
    ap.add_argument("--val-audio", default="", help="list of `spk/file` validation utterances (zip); speakers disjoint from training and from the test set")
    ap.add_argument("--val-audio-n", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global AUDIO_SCALES
    AUDIO_SCALES = tuple(int(v) for v in a.audio_scales.split(","))

    mix = {k: float(v) for k, v in (kv.split(":") for kv in a.mix.split(",")) if float(v) > 0}
    assert set(mix) <= {"image", "audio1"}, "this experiment is image + MONO audio"
    if a.subpixel and (a.audio_frontend != "stft" or a.init_from):
        ap.error("--subpixel uses its own STFT frontend and starts with its own checkpoint layout")
    if a.subpixel and "audio1" in mix:
        if not a.audio_zip or a.degrade != "ngan" or a.audio_loss == "orig":
            ap.error("--subpixel audio requires NGAN zip data and the ngan or mr waveform loss")
        if not set(AUDIO_SCALES) <= set(SUBPIXEL_AUDIO_SCALES):
            ap.error(f"--subpixel audio requires base scales from {SUBPIXEL_AUDIO_SCALES}")

    if a.gan_image and "image" not in mix:
        ap.error("--gan-image requires image training")
    if a.gan_audio and ("audio1" not in mix or a.audio_loss != "ngan"):
        ap.error("--gan-audio requires audio training with --audio-loss ngan")
    mods, wts = list(mix), list(mix.values())
    primary = "image" if "image" in mix else "audio1"

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local)
    dev = f"cuda:{local}" if use_cuda else "cpu"
    if world > 1:
        from datetime import timedelta
        dist.init_process_group("nccl" if use_cuda else "gloo", timeout=timedelta(hours=2))
    random.seed(a.seed + rank); torch.manual_seed(a.seed + rank); np.random.seed(a.seed + rank)
    run = Path(a.run_dir); run.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    global WAVE
    WAVE = a.audio_frontend == "conv"
    assert not WAVE or a.audio_loss != "orig", "--audio-frontend conv needs a waveform-domain loss (--audio-loss ngan or mr)"
    if a.subpixel:
        audio_grids = ROBUST_AUDIO_GRIDS if a.rate_aug else SUBPIXEL_AUDIO_SCALES
        model = SubpixelSR2D(a.width, a.n_res, audio_grids).to(dev)
    else:
        model = UnifiedSR2D(a.width, a.n_res, wave_audio=WAVE).to(dev)
    from .model import configure_film
    configure_film(model, a.film_conditioning)
    if a.init_from and not (run / "last.pt").exists():
        sd = torch.load(a.init_from, map_location=dev)["model"]
        model.load_state_dict(sd)
        if rank == 0:
            print(f"warm start from {a.init_from}", flush=True)
    used = {"image"} if "image" in mix else set()
    if "audio1" in mix:
        used.add("audio1")
    for name in ("image", "audio1", "audio2"):  # unused modalities: out of DDP and the optimizer
        if name not in used:
            for p in list(model.stems[name].parameters()) + list(model.heads[name].parameters()):
                p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        print(f"trainable params: {T.n_params(model) / 1e6:.3f}M mix={mix} primary={primary}", flush=True)
    opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.99))
    discriminators = {}
    if a.gan_image or a.gan_audio:
        from . import train_joint_subpixel_gan as gan

        if a.gan_image:
            discriminators["image"] = gan.MultiScaleD().to(dev)
        if a.gan_audio:
            discriminators["audio1"] = gan.make_audio_discriminator().to(dev)
    discriminator_opts = {
        modality: torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.5, 0.9))
        for modality, discriminator in discriminators.items()
    }
    g = prim = 0
    pl = {"lr_scale": 1.0, "bad": 0, "decays": 0, "best_img": -1e9, "best_aud": 1e9, "last_eval_prim": -1, "stopped": False}
    last = run / "last.pt"
    assert not last.exists()
    if a.resume_source:
        ck = torch.load(a.resume_source, map_location=dev, weights_only=True)
        for key in ("rate_aug","scale_drop","width","n_res","mix","lr","seed","audio_w","patch","seg","batch","batch_audio","patience","max_decays","decay","eval_every","lr_min","warmup","d_warmup","subpixel","gan_image","gan_audio","film_conditioning"):
            if key in ck["args"]:
                assert ck["args"][key]==getattr(a,key), (key, ck["args"][key],getattr(a,key))
        assert not ck["plateau"]["stopped"]
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); g, prim = ck["g"], ck["prim"]
        pl.update(ck.get("plateau", {}))
        for modality, discriminator in discriminators.items():
            discriminator.load_state_dict(ck["discriminators"][modality])
            discriminator_opts[modality].load_state_dict(ck["discriminator_opts"][modality])
        if rank == 0:
            print(f"resumed {a.resume_source} at global step {g} (primary steps {prim})", flush=True)
    if world > 1:
        with torch.no_grad():
            for discriminator in discriminators.values():
                for tensor in discriminator.state_dict().values():
                    dist.broadcast(tensor, src=0)

    def save_checkpoint():
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "g": g, "prim": prim,
                 "plateau": pl, "args": vars(a)}
        if discriminators:
            state["discriminators"] = {m: discriminator.state_dict() for m, discriminator in discriminators.items()}
            state["discriminator_opts"] = {m: optimizer.state_dict() for m, optimizer in discriminator_opts.items()}
        state["elapsed_min"] = (time.time()-t_start)/60
        target = run / f"step_{g:08d}_{pl['last_eval_prim']}.pt"
        with target.open("xb") as file:
            torch.save(state, file)
        if stop and not last.exists():
            os.link(target, last)

    find_unused = a.subpixel or len(used) > 1
    dmodel = DDP(model, device_ids=[local] if use_cuda else None, find_unused_parameters=find_unused) if world > 1 else model

    its = {}
    collate = collate_native if a.subpixel else None
    if "image" in mix:
        ds = T.StdImages(a.train_roots.split(","), a.patch, return_native=a.subpixel)
        if rank == 0:
            print(f"train images: {len(ds)}", flush=True)
        its["image"] = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=use_cuda,
                                  persistent_workers=a.workers > 0, worker_init_fn=T.seed_worker,
                                  prefetch_factor=4 if a.workers else None, collate_fn=collate)
    if "audio1" in mix:
        dataset = NA.NganZipAudioSR if a.audio_zip else NA.NganAudioSR if a.degrade == "ngan" else AudioSR
        native_arg = {"return_native": True, "native_grids": audio_grids if a.rate_aug else None} if a.subpixel else {}
        ads = dataset(read_list(a.audio_train), 1, scales=AUDIO_SCALES, seg=a.seg, **native_arg)
        ads.rate_aug = a.rate_aug
        if rank == 0:
            print(f"audio train files: {len(ads)}", flush=True)
        its["audio1"] = DataLoader(ads, batch_size=a.batch_audio, shuffle=True, num_workers=a.workers_audio, drop_last=True,
                                   pin_memory=use_cuda, persistent_workers=a.workers_audio > 0, worker_init_fn=T.seed_worker,
                                   prefetch_factor=4 if a.workers_audio else None, collate_fn=collate)
    gens = {}

    def nxt(m):
        while True:
            if m not in gens:
                gens[m] = iter(its[m])
            try:
                return next(gens[m])
            except StopIteration:
                del gens[m]

    held = read_list(a.audio_heldout) if "audio1" in mix else []
    rs = random.Random(7); rs.shuffle(held)
    held_small = held[:a.audio_eval_n] if not a.smoke else held[:2]

    def do_eval(final=False):
        r = {}
        if "image" in mix:
            sets = a.final_sets.split(",") if final else ["Set5", "Set14"]
            r.update({k: v["psnr"] for k, v in T.evaluate(model, dev, sets, a.bench_root, limit=2 if a.smoke else 0, native=a.subpixel).items()})
        if held:
            if final and not a.smoke:
                r.update(eval_audio(model, dev, held[:a.audio_final_n], degrade=a.degrade,
                                    filters=NA.FILTER_TYPES if a.degrade == "ngan" else None, subpixel=a.subpixel))
            else:
                r.update(eval_audio(model, dev, held_small, degrade=a.degrade, subpixel=a.subpixel))
        return r


    val_items = []
    if a.plateau and "audio1" in mix and a.val_audio and rank == 0:
        import io, zipfile
        import librosa
        import soundfile as sf
        vf = read_list(a.val_audio); random.Random(11).shuffle(vf); vf = vf[:a.val_audio_n]
        from . import eval_ssreval2 as E
        vz = zipfile.ZipFile(E.ZIP)
        for i, fl in enumerate(vf):   # fixed val inputs, ssr_eval test-style degradation, filter cycled per file
            spk, f = fl.split("/")
            x, _ = sf.read(io.BytesIO(vz.read(f"wav48_silence_trimmed/{spk}/{f}")), dtype="float32", always_2d=True)
            x = np.ascontiguousarray(x[:, 0])
            for sc_ in AUDIO_SCALES:
                rate = 48000 // sc_
                y = E._lp.lowpass(librosa.resample(x, orig_sr=48000, target_sr=rate), (rate - 1) // 2, rate, order=8, _type=NA.FILTER_TYPES[i % 4])
                low = np.asarray(y, dtype=np.float32)
                up = E.cubic_upsampler(low, rate, 48000).astype(np.float32)
                val_items.append((sc_, up, x, low if a.subpixel else None))
        print(f"validation: {len(vf)} audio files x {len(AUDIO_SCALES)} scales cached; image {a.val_img_set}[:{a.val_img_n}]", flush=True)

    @torch.no_grad()
    def val_eval():
        v = {}
        r = T.evaluate(model, dev, [a.val_img_set], a.bench_root, limit=a.val_img_n, native=a.subpixel)
        v["img_psnr"] = float(np.mean([x["psnr"] for x in r.values()]))
        v.update({f"img_{k}": x["psnr"] for k, x in r.items()})
        if val_items:
            model.eval()
            per = {}
            for sc_, up, x, low in val_items:
                lr_ = torch.as_tensor(up)[None, None].to(dev)
                native = {sc_: torch.from_numpy(low)[None, None].to(dev)} if low is not None else None
                pred = audio_fwd(model, lr_, torch.tensor([sc_], device=dev), lr_.shape[-1], native=native)[0, 0].cpu().numpy()
                per.setdefault(sc_, []).append(E.lsd(pred, x))
            model.train()
            v["aud_lsd"] = float(np.mean([np.mean(z) for z in per.values()]))
            v.update({f"aud_x{k}": float(np.mean(z)) for k, z in per.items()})
        return v

    def plateau_step(v):
        """update best/bad/decay state from validation metrics v; save snapshots; returns True if training should stop."""
        imp = []
        if v["img_psnr"] > pl["best_img"] + a.tol_img:
            pl["best_img"] = v["img_psnr"]; imp.append("img")
            torch.save({"model": model.state_dict(), "prim": prim, "val": v}, run / f"best_image_{prim}.pt")
        if "aud_lsd" in v and v["aud_lsd"] < pl["best_aud"] - a.tol_aud:
            pl["best_aud"] = v["aud_lsd"]; imp.append("aud")
            torch.save({"model": model.state_dict(), "prim": prim, "val": v}, run / f"best_audio_{prim}.pt")
        (run / "snaps").mkdir(exist_ok=True)
        torch.save({"model": model.state_dict(), "prim": prim, "val": v}, run / "snaps" / f"prim{prim:08d}.pt")
        pl["bad"] = 0 if imp else pl["bad"] + 1
        note = "improved " + "+".join(imp) if imp else f"no improvement ({pl['bad']}/{a.patience})"
        if pl["bad"] >= a.patience:
            if pl["decays"] >= a.max_decays:
                pl["bad"] = 0; note += " -> hold final LR until time budget"
            else:
                pl["decays"] += 1; pl["lr_scale"] *= a.decay; pl["bad"] = 0; note += f" -> LR x{a.decay} (decay {pl['decays']}/{a.max_decays}, lr_scale {pl['lr_scale']:.4f})"
        na = g - prim
        ep = f"image epochs {prim * a.batch * world / max(1, len(its['image'].dataset)):.0f}" if "image" in its else ""
        ep += f", audio epochs {na * a.batch_audio * world / max(1, len(its['audio1'].dataset)):.1f}" if "audio1" in its else ""
        with open(run / "val_history.jsonl", "a") as fh:
            fh.write(json.dumps({"prim": prim, "g": g, "lr_scale": pl["lr_scale"], "note": note, **v}) + "\n")
        print(f"VAL prim {prim} " + " ".join(f"{k}={x:.4f}" for k, x in v.items() if k in ("img_psnr", "aud_lsd")) + f" | {note} | {ep}", flush=True)
        return pl["stopped"]

    t0, acc, cnt, gns = time.time(), {}, {}, {}
    stop = False
    while prim < a.steps and not stop and not pl["stopped"]:
        m = modality_at(g, a.seed, mods, wts)
        lr = max(a.lr * pl["lr_scale"], a.lr_min) if a.plateau else a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * prim / a.steps))
        lr *= min(1.0, (prim + 1) / a.warmup)
        for gr in opt.param_groups:
            gr["lr"] = lr
        b = nxt(m)
        hr = b["hr"].to(dev, non_blocking=True)
        x = b["lr_up"].to(dev, non_blocking=True)
        if a.subpixel:
            native = {s: v.to(dev, non_blocking=True) for s, v in b["lr"].items()}
            conditions = None
            if m == "audio1" and (a.rate_aug or a.scale_drop):
                conditions = {}
                for grid, values in b["condition"].items():
                    values = values.to(dev, non_blocking=True)
                    if a.scale_drop:
                        values = values.masked_fill(torch.rand(values.shape, device=dev) < a.scale_drop, 0)
                    conditions[grid] = values
            with torch.autocast(dev.split(":")[0], dtype=torch.bfloat16, enabled=use_cuda):
                pred = dmodel(native, m, x, conditions)
            if m == "image":
                loss = F.l1_loss(pred, hr)
            elif a.audio_loss == "ngan":
                loss = a.audio_w * NL.ngan_audio_loss(pred, hr)
            else:
                loss = a.audio_w * MR.mr_loss(pred, hr, a.mr_w_wav)
        elif m == "image":
            sc = b["scale"].to(dev, non_blocking=True)
            with torch.autocast(dev.split(":")[0], dtype=torch.bfloat16, enabled=use_cuda):
                pred = dmodel(x, "image", sc).float()
                loss = F.l1_loss(pred, hr)
        else:
            sc = b["scale"].to(dev, non_blocking=True)
            sc_a = torch.where(torch.rand(sc.shape, device=sc.device) < a.scale_drop, torch.zeros_like(sc), sc) if a.scale_drop > 0 else sc
            if WAVE:
                with torch.autocast(dev.split(":")[0], dtype=torch.bfloat16, enabled=use_cuda):
                    pred_w = dmodel(x, "audio1", sc_a).float()               # waveform in -> waveform out, no STFT in the forward path
                loss = a.audio_w * (NL.ngan_audio_loss(pred_w, hr) if a.audio_loss == "ngan" else MR.mr_loss(pred_w, hr, a.mr_w_wav))
            else:
                with torch.no_grad():
                    fx, fy = A.wav_to_feat(x), A.wav_to_feat(hr)
                with torch.autocast(dev.split(":")[0], dtype=torch.bfloat16, enabled=use_cuda):
                    out = dmodel(fx, "audio1", sc_a).float()
                if a.audio_loss == "orig":
                    loss = a.audio_w * A.audio_loss(out, fy)
                elif a.audio_loss == "ngan":
                    pred = A.feat_to_wav(out, hr.shape[-1])
                    loss = a.audio_w * NL.ngan_audio_loss(pred, hr)
                else:
                    loss = a.audio_w * MR.mr_loss(A.feat_to_wav(out, hr.shape[-1]), hr, a.mr_w_wav)
        discriminator = discriminators.get(m)
        if discriminator is not None and g >= a.d_warmup:
            gan.set_req(discriminator, False)
            if m == "image":
                adv, fm = gan.image_g_terms(discriminator, pred, hr)
                loss = loss + 0.003 * adv + fm
                terms = (("adv_i", adv), ("fm_i", fm))
            else:
                adv, fm = gan.audio_g_terms(discriminator, pred, hr)
                loss = loss + a.audio_w * (3 * adv + 3 * fm)
                terms = (("adv_a", adv), ("feat_a", fm))
            gan.set_req(discriminator, True)
            for name, value in terms:
                acc[name] = acc.get(name, 0.0) + value.detach().item()
                cnt[name] = cnt.get(name, 0) + 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))   # pre-clip norm; logged per modality (loss-scale mismatch shows up here)
        opt.step()
        if discriminator is not None:
            d_loss_fn = gan.image_d_loss if m == "image" else gan.audio_d_loss
            d_loss = d_loss_fn(discriminator, pred.detach(), hr)
            discriminator_opt = discriminator_opts[m]
            discriminator_opt.zero_grad(set_to_none=True)
            d_loss.backward()
            gan.sync_grads(discriminator, world)
            discriminator_opt.step()
            name = f"d_{m}"
            acc[name] = acc.get(name, 0.0) + d_loss.item()
            cnt[name] = cnt.get(name, 0) + 1
        g += 1
        gns.setdefault(m, []).append(gn)
        prim += int(m == primary)
        acc[m] = acc.get(m, 0.0) + loss.item(); cnt[m] = cnt.get(m, 0) + 1
        if g % a.log_every == 0 and rank == 0:
            print(f"g {g} prim {prim} " + " ".join(f"{k}={acc[k] / cnt[k]:.5f}" for k in acc) + f" lr={lr:.2e} "
                  f"gnorm " + " ".join(f"{k}={sum(v) / len(v):.3f}" for k, v in gns.items()) + f" "
                  f"{(time.time() - t0) / a.log_every:.3f}s/step elapsed {(time.time() - t_start) / 60:.1f}min", flush=True)
            acc, cnt, gns, t0 = {}, {}, {}, time.time()
        if a.time_limit_min:
            st = torch.tensor([float((time.time() - t_start) / 60 > a.time_limit_min)], device=dev)
            if world > 1:
                dist.all_reduce(st)
            stop = st.item() > 0
        if rank == 0 and (g % a.ckpt_every == 0 or stop or prim == a.steps):
            save_checkpoint()
        # eval trigger keyed on primary progress; computed identically on every rank
        if not stop and a.eval_every and m == primary and prim % a.eval_every == 0 and prim != pl["last_eval_prim"]:
            pl["last_eval_prim"] = prim
            if rank == 0:
                if a.plateau:
                    plateau_step(val_eval())
                    save_checkpoint()
                else:
                    print(f"EVAL prim {prim} " + " ".join(f"{k}={v:.3f}" for k, v in do_eval().items()), flush=True)
            if world > 1:
                dist.barrier()
                if a.plateau:   # rank 0 owns the plateau state; broadcast what the other ranks need
                    st_ = torch.tensor([pl["lr_scale"], float(pl["stopped"])], device=dev)
                    dist.broadcast(st_, 0)
                    pl["lr_scale"], pl["stopped"] = float(st_[0]), bool(st_[1] > 0)
        if a.smoke and prim >= 3:
            break
    if rank == 0 and (prim >= a.steps or a.smoke or pl["stopped"]):
        res = do_eval(final=True)
        (run / "final_eval.json").write_text(json.dumps({"prim_steps": prim, "global_steps": g, "mix": mix,
                                                         "params_M": T.n_params(model) / 1e6, "plateau": pl, "results": res}, indent=1))
        print("FINAL " + " ".join(f"{k}={v:.3f}" for k, v in res.items()), flush=True)
    if world > 1:
        dist.barrier()


if __name__ == "__main__":
    main()
