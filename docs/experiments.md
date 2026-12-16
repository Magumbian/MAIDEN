# Experiments

Use four fields in order, separated by underscores. The default is `pre_full_pl_std`.

| Field | First choice | Second choice |
| --- | --- | --- |
| Architecture | `pre` — interpolate before the trunk | `pix` — native grid and subpixel heads |
| Conditioning | `full` — FiLM | `none` — disable FiLM |
| Objective | `pl` — reconstruction | `gan` — joint adversarial training from scratch |
| Rates | `std` — fixed training rates | `rob` — 50% rate augmentation (4–40 kHz), 30% scale dropout |

Scale dropout has no conditioning effect without FiLM. The native audio frontend uses FFT 1008 and hop 252, compared with FFT 1024 and hop 256 for pre-upsampling.

## Trained checkpoints

[Download the release assets](../README.md#download-pretrained-checkpoints) into `checkpoints/`. Each filename matches a variant tag followed by `.pt`. Select the main model for evaluation with:

```bash
export SR_CHECKPOINT="$PWD/checkpoints/pre_full_pl_std.pt"
```

The exports preserve the original model and optimizer tensors, GAN training state where applicable, step counters and training arguments. Cluster-specific paths in the arguments are now relative to `datasets/` and `runs/`. Those paths record provenance and may refer to data or intermediate runs outside this repository.

For historical comparisons, read the saved `args` and `prim` (image updates) instead of assuming every run used the current recipe. The pre-upsampling FiLM controls used 470,000 updates for standard reconstruction, 500,000 for robust reconstruction and 100,000 for standard GAN training. The older GAN checkpoint uses different discriminator state keys from the current trainer. Use `maiden.adapter.restore` for inference across all variants.

## Training

Preview the command without launching GPU work:

```bash
python train.py --run-dir runs/main --dry-run
python train.py --variant pix_full_pl_std --run-dir runs/subpixel --dry-run
python train.py --variant pre_none_gan_rob --run-dir runs/ablation --dry-run
```

The shared recipe assumes Linux, four GPUs, a 22-hour limit and a 3:1 image-to-audio schedule. Set `--gpus` to change the process count. Remove `--dry-run` only when ready to train in an allocated GPU environment. Use a fresh output directory for each run.

Prepare the following inputs before training:

- Image training directories under `~/datasets/DF2K/{DIV2K_train_HR,Flickr2K_HR}` and benchmark images under `~/datasets/SRbench`. See `maiden/std_protocol.py` for the expected layout.
- Set `VCTK_ZIP` to the VCTK 0.92 archive. Provide speaker-disjoint training and validation manifests with one speaker/file entry per line at the paths in the JSON configuration.
- Set `NGAN_ROOT` to the NGAN checkout containing `ssr_eval/lowpass.py`. The original protocol used revision `0076244`.

This recipe supports controlled new runs. Historical controls used different budgets. Keep warm-start GAN results separate from scratch training.

## Evaluation

Export `SR_CHECKPOINT` pointing to a joint checkpoint. On CUDA, run `python -m maiden.adapter image.json` for the 319-image suite at all three scales. Use a new output filename.

For audio, set `REFERENCE` to the NGAN test reference JSON and `TRAIN_LIST` to the training manifest. Use separate output files for the two protocols.

```bash
set -e
for filters in butter,cheby1,ellip,bessel sinc; do
    styles=test,train
    output=audio.json
    if [ "$filters" = sinc ]; then styles=test; output=sinc.json; fi
    test ! -e "$output"
    python -m maiden.eval_ssreval2 --ext maiden=maiden/adapter.py \
        --ref-json "$REFERENCE" --train-list "$TRAIN_LIST" --limit 0 \
        --styles "$styles" --filters "$filters" --scales 2,3,6 --hops 480,512 --out "$output"
    python -m maiden.verify "$REFERENCE" "$output" "$styles" "$filters" maiden
done
```

Report joint scores only after verifying all 319 images and 2,937 VCTK utterances. Periodic validation on 25 images and 100 utterances is for scheduling.
