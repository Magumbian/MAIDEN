"""sr2d vs NGAN on NGAN's own test protocol (ssr_eval as driven by NGAN/test_gpu.py), whole utterances, IDENTICAL inputs for every model.

Verified against github.com/Magumbian/NGAN @0076244 (data.py, test_gpu.py, ssr_eval/*, generators/n8.ckpt md5-identical to the cluster copy).

Two low-res input styles are evaluated (both then cubic-spline upsampled to 48 kHz exactly like NGAN's cubic_upsampler):
  test  : ssr_eval/test_gpu.py -> x = load(file, sr=rate); lowpass(x, (rate-1)//2, fs=rate, order 8, type)       [filter AFTER resampling, cutoff at Nyquist]
  train : NGAN data.py          -> z = lowpass_filter(x48k, rate/2, fs=48000, order 8, type); z = librosa.resample(z, 48000 -> rate)  [what NGAN was trained on]
rate = 48000 // scale; type in butter/cheby1/ellip/bessel (ssr_eval's own filter code is imported from the NGAN checkout).
Metric: ssr_eval AudioMetrics.lsd (n_fft 2048, hop 480, |STFT|, log10(t^2/(e+1e-12)^2+1e-12)^2, rms over freq, mean over time, min-length crop).
Models: any number of sr2d checkpoints (name=path) and original NGAN SuperResolver checkpoints (name=path:n_channels, GitHub layers.py, as test_gpu.py loads them).
Aggregation is done by compare_ssreval2.py (per-speaker mean, then mean over speakers, = ssr_eval "averaged"). Files are read from the VCTK-0.92 zip.
"""
import argparse, importlib.util, io, json, os, sys, time, zipfile

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
from . import audio as A  # noqa: E402
from .model import UnifiedSR2D  # noqa: E402

NGAN = os.environ.get("NGAN_ROOT", os.path.expanduser("~/NGAN"))
ZIP = os.environ.get("VCTK_ZIP", os.path.expanduser("~/datasets/VCTK/VCTK-Corpus-0.92.zip"))
FILTERS = ["butter", "cheby1", "ellip", "bessel"]
EPS = 1e-12


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


_lp = _load("ssr_lowpass", NGAN + "/ssr_eval/lowpass.py")  # the benchmark's own filters (identical to GitHub)


WAVS = {}   # (model, rate_or_scale) -> {"<filter>|<spk>|<file>": int16 wav}; dumped at the end when --save-wavs is given (one npz per model/scale to keep inode use low)
SAVE = {"dir": "", "cond": "A", "models": set()}


def save_wav(model, label, ft, spk, f, w):
    if SAVE["dir"] and (not SAVE["models"] or model in SAVE["models"] or model == "reference"):
        WAVS.setdefault((model, label), {})[f"{ft}|{spk}|{f}"] = np.clip(np.asarray(w, dtype=np.float32).reshape(-1) * 32767.0, -32768, 32767).astype(np.int16)


def lsd_all(est, target):
    return {h: lsd(est, target, h) for h in HOPS}


def cubic_upsampler(v, rate, target=48000):  # NGAN layers.cubic_upsampler / test_gpu.py MyTestee.cubic_upsampler
    dur = v.size / rate
    t0 = np.linspace(0, dur, v.size)
    t1 = np.linspace(0, dur, int(dur * target))
    return CubicSpline(t0, v, axis=-1)(t1)


HOPS = [480]   # LSD hops scored in the same pass (480 = ssr_eval/NGAN, 512 = AP-BWE family); results for hop != 480 are keyed "<model>@hop<h>"


def hk(name, h):
    return name if h == 480 else f"{name}@hop{h}"


def spec(w, hop=480):
    f = np.abs(librosa.stft(w, hop_length=hop, n_fft=2048))
    return torch.tensor(np.transpose(f, (1, 0))[None, None, ...])


def lsd(est, target, hop=480):
    assert abs(target.shape[0] - est.shape[0]) < 100, (target.shape, est.shape)
    n = min(target.shape[0], est.shape[0])
    e, t = spec(est[:n], hop), spec(target[:n], hop)
    d = torch.log10(t ** 2 / ((e + EPS) ** 2) + EPS) ** 2
    return float(torch.mean(torch.mean(d, dim=3) ** 0.5, dim=2))


class Files(torch.utils.data.Dataset):
    def __init__(self, items, scales, filters, styles, rates=None):
        self.items, self.filters, self.styles, self.z = items, filters, styles, None
        self.conditions = (
            [(f"{rate}Hz", rate, max(1, min(8, round(48000 / rate)))) for rate in rates]
            if rates else [(f"x{scale}", 48000 // scale, scale) for scale in scales]
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        spk, f = self.items[i]
        if self.z is None:
            self.z = zipfile.ZipFile(ZIP)
        x, sr = sf.read(io.BytesIO(self.z.read(f"wav48_silence_trimmed/{spk}/{f}")), dtype="float32", always_2d=True)
        assert sr == 48000, sr
        x = np.ascontiguousarray(x[:, 0])
        out = {}
        for label, rate, scale in self.conditions:
            xr = librosa.resample(x, orig_sr=48000, target_sr=rate) if "test" in self.styles else None  # == librosa.load(file, sr=rate)
            for ft in self.filters:
                for st in self.styles:
                    if ft == "sinc":   # AP-BWE's own degradation (inference_48k.py): torchaudio sinc resample 48 kHz -> rate (no ssr_eval filter); style-independent
                        y = torchaudio.functional.resample(torch.from_numpy(x)[None], 48000, rate)[0].numpy()
                    elif st == "test":
                        y = _lp.lowpass(xr, (rate - 1) // 2, rate, order=8, _type=ft)
                    else:
                        z = _lp.lowpass_filter(x, rate * 0.5, 48000, 8, ft)
                        y = librosa.resample(z, orig_sr=48000, target_sr=rate)
                    up = cubic_upsampler(np.asarray(y, dtype=np.float32), rate, 48000).astype(np.float32)
                    out[(st, label, rate, scale, ft)] = (up, lsd_all(up, x), np.asarray(y, dtype=np.float32))
        return spk, f, x, out


def parse(spec_str):
    return [tuple(p.split("=", 1)) for p in spec_str.split(",") if p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sr2d", default="", help="name=ckpt,name=ckpt")
    ap.add_argument("--ngan", default="", help="name=ckpt:n_channels,...  (original NGAN SuperResolver, e.g. n8=/path/n8.ckpt:8)")
    ap.add_argument("--ngan-layers", default=os.path.join(NGAN, "layers.py"), help="GitHub layers.py of NGAN (original architecture)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-json", default=NGAN + "/results/2024-11-19-04:33:25.000486-8x48_n6_latest.json", help="NGAN results json defining the test files")
    ap.add_argument("--train-list", default=os.path.expanduser("~/datasets/VCTK/vctk_mic1_train_150.txt"))
    ap.add_argument("--scales", default="2,3,6")
    ap.add_argument("--rates", default="", help="Evaluate these input rates in Hz instead of --scales")
    ap.add_argument("--save-wavs", default="", help="directory: save 48 kHz int16 outputs (+input, +reference) as npz per model/scale for offline perceptual metrics")
    ap.add_argument("--save-wav-models", default="", help="Save waveform outputs only for these comma-separated model labels")
    ap.add_argument("--wavs-only", action="store_true", help="Render saved waveforms without recomputing LSD")
    ap.add_argument("--cond", default="A", help="tag used in saved npz names (A = ssr_eval filters, B = sinc)")
    ap.add_argument("--hops", default="480", help="comma list of LSD hop lengths scored in the same pass (e.g. 480,512); 480 keeps the old keys")
    ap.add_argument("--ext", default="", help="name=adapter.py,... external published models; adapter defines load(dev) -> run(y, rate, up, scale) -> 48 kHz float32 wav (y = true low-rate samples after the ssr_eval filter, up = the cubic-upsampled 48 kHz input NGAN/sr2d see)")
    ap.add_argument("--filters", default=",".join(FILTERS))
    ap.add_argument("--styles", default="test,train")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--low-replace", type=float, default=None, metavar="MARGIN", help="also score each sr2d model with its low band (below the input bandwidth) replaced by the input; crossfade margin as fraction of the band, e.g. 0.05")
    ap.add_argument("--limit", type=int, default=0, help="max files per speaker (smoke)")
    ap.add_argument("--speakers", default="")
    a = ap.parse_args()
    global HOPS
    if a.wavs_only and not a.save_wavs:
        ap.error("--wavs-only requires --save-wavs")
    HOPS = [] if a.wavs_only else [int(h) for h in a.hops.split(",")]
    SAVE["models"] = set(a.save_wav_models.split(",")) if a.save_wav_models else set()
    SAVE["dir"], SAVE["cond"] = a.save_wavs, a.cond
    if a.save_wavs: os.makedirs(a.save_wavs, exist_ok=True)
    scales = [int(s) for s in a.scales.split(",")]; filters = a.filters.split(","); styles = a.styles.split(",")
    rates = [int(value) for value in a.rates.split(",")] if a.rates else None
    if rates and (len(set(rates)) != len(rates) or any(not 0 < rate < 48000 for rate in rates)):
        ap.error("--rates must contain distinct positive input rates below 48000 Hz")
    if rates and a.low_replace is not None:
        ap.error("--low-replace requires integer scales")
    ref = json.load(open(a.ref_json))
    spks = [k for k in ref if k not in ("each_speaker", "averaged")]
    if a.speakers:
        spks = [s for s in spks if s in a.speakers.split(",")]
    items = [(sp, f) for sp in spks for f in sorted(ref[sp])[: a.limit or None]]
    seen = sorted({f"{os.path.basename(os.path.dirname(l.strip()))}/{os.path.basename(l.strip())}" for l in open(a.train_list) if l.strip()})
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    models = {}
    for name, p in parse(a.sr2d):
        _sd = torch.load(p, map_location=dev)["model"]; wave_audio = any(k.startswith("codec.") for k in _sd)
        m = UnifiedSR2D(48, 2, wave_audio=wave_audio).to(dev); m.load_state_dict(_sd); m.eval()
        models[name] = ("sr2d", m)
    if a.ngan:
        L = _load("ngan_orig_layers", a.ngan_layers)
        for name, p in parse(a.ngan):
            path, nch = p.rsplit(":", 1)
            m = L.SuperResolver(int(nch), "same").to(dev); m.load_state_dict(torch.load(path, map_location=dev)); m.eval()
            models[name] = ("ngan", m)
    for name, p in parse(a.ext):
        em = _load("ext_" + name, p); models[name] = ("ext", em.load(dev))
    print(f"{len(items)} files, speakers {spks}, rates or scales {rates or scales}, filters {filters}, styles {styles}, models {list(models)}, dev {dev}", flush=True)

    dl = torch.utils.data.DataLoader(Files(items, scales, filters, styles, rates=rates), batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=2 if a.workers else None)
    res = {}  # res[style][rate_or_scale][filter][model][speaker][file] = lsd
    t0 = time.time()
    with torch.no_grad():
        for n, (spk, f, x, out) in enumerate(dl):
            x = np.asarray(x)
            for (st, label, rate, s, ft), (up, l_in, ylow) in out.items():
                node = res.setdefault(st, {}).setdefault(label, {}).setdefault(ft, {})
                for h, v in l_in.items():
                    node.setdefault(hk("input", h), {}).setdefault(spk, {})[f] = v
                save_wav("input", label, ft, spk, f, up)
                save_wav("reference", "x0", "ref", spk, f, x)
                lr = torch.as_tensor(up)[None].to(dev)  # (1, T)
                for name, (kind, m) in models.items():
                    if kind == "sr2d":
                        pred = (m(lr[None], "audio1", torch.tensor([s], device=dev)).float() if getattr(m, "codec", None) is not None else A.feat_to_wav(m(A.wav_to_feat(lr[None]), "audio1", torch.tensor([s], device=dev)).float(), lr.shape[-1]))[0, 0]
                    elif kind == "ext":
                        up_np = np.asarray(up); r_ext = m(np.asarray(ylow), rate, up_np, s)
                        for vk, pw in (r_ext.items() if isinstance(r_ext, dict) else [(None, r_ext)]):   # an adapter may return several named variants of one model run
                            pw = np.asarray(pw, dtype=np.float32).reshape(-1)
                            pw = np.pad(pw, (0, max(0, up_np.shape[0] - pw.shape[0])))[: up_np.shape[0]]   # adapter output length -> input length (ssr_eval min-length crop does the rest)
                            for h, v in lsd_all(pw, x).items():
                                node.setdefault(hk(name if vk is None else f"{name}_{vk}", h), {}).setdefault(spk, {})[f] = v
                            save_wav(name if vk is None else f"{name}_{vk}", label, ft, spk, f, pw)
                        continue
                    else:  # test_gpu.py: superResolver([x, x]).squeeze(0)[0]
                        pred = m([lr, lr]).squeeze(0)[0]
                    for h, v in lsd_all(pred.cpu().numpy(), x).items():
                        node.setdefault(hk(name, h), {}).setdefault(spk, {})[f] = v
                    save_wav(name, label, ft, spk, f, pred.cpu().numpy())
                    if a.low_replace is not None and kind == "sr2d":
                        p2 = A.replace_low(pred, lr[0], s, a.low_replace)
                        for h, v in lsd_all(p2.cpu().numpy(), x).items():
                            node.setdefault(hk(name + "+lowrep", h), {}).setdefault(spk, {})[f] = v
            if n % 100 == 0:
                print(f"{n}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    json.dump({"protocol": "NGAN ssr_eval/test_gpu.py whole utterances; styles test|train", "models": {k: a.sr2d + "|" + a.ngan for k in models}, "seen": seen, "results": res},
              open(a.out, "w"))
    if a.save_wavs:
        for (m, label), d in WAVS.items():
            np.savez(os.path.join(a.save_wavs, f"{m}_{a.cond}_{label}.npz"), **d)
        print(f"saved {len(WAVS)} npz files to {a.save_wavs}", flush=True)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
