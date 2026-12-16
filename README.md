# MAIDEN

**M**ulti-rate **A**udio and **I**mage **D**igital **E**nhancement **N**etwork

MAIDEN uses one shared 2D U-Net to reconstruct higher-resolution images and extend the bandwidth of speech. Modality-specific input and output layers connect the shared network to RGB images and complex audio spectra.

| Task | Input | Output |
| --- | --- | --- |
| Image super-resolution | Low-resolution RGB | ×2, ×3 or ×4 |
| Speech bandwidth extension | 8, 16 or 24 kHz | 48 kHz |

The default model uses pre-upsampling, FiLM conditioning and reconstruction losses, with no adversarial training or random rate augmentation. All 16 combinations share one training entry point. See [the experiment guide](docs/experiments.md).

## Quick start

From the repository root, install PyTorch and a matching torchaudio build for your hardware, then run:

```bash
python -m pip install -r requirements.txt
python train.py --run-dir runs/maiden --dry-run
```

## Download pretrained checkpoints

The [v1.0.0 release](https://github.com/MarkMagumba/MAIDEN/releases/tag/v1.0.0) hosts 16 checkpoints. Git tracks their [SHA-256 checksums](checkpoints/SHA256SUMS). Use the matching version of the code and run the commands below from the repository root. For a private repository, sign in with `gh auth login` using an account with read access.

**Main model only (31.2 MiB).** Download the standard reconstruction model with pre-upsampling and FiLM.

```bash
gh release download v1.0.0 --repo MarkMagumba/MAIDEN --pattern pre_full_pl_std.pt --dir checkpoints --skip-existing
grep '  checkpoints/pre_full_pl_std\.pt$' checkpoints/SHA256SUMS | sha256sum --check
```

**All 16 variants (about 652 MiB).** Existing files are kept. Check that every requested file reports `OK` before using it.

```bash
gh release download v1.0.0 --repo MarkMagumba/MAIDEN --pattern '*.pt' --dir checkpoints --skip-existing
sha256sum --check checkpoints/SHA256SUMS
```

Without the GitHub CLI, download the desired `.pt` assets from the release page into `checkpoints/` and run the corresponding checksum command.

## Run the main model

Try a CPU forward pass with the trained main model. It takes a bicubic-upsampled input and a scale per image.

```python
import torch
from maiden.adapter import restore

model, subpixel, metadata = restore("checkpoints/pre_full_pl_std.pt", "cpu")
low = torch.rand(1, 3, 32, 32)
base = torch.nn.functional.interpolate(low, scale_factor=2, mode="bicubic", align_corners=False)
with torch.inference_mode():
    output = model(base, "image", torch.tensor([2]))
print(output.shape)
```

For an existing SR2D joint checkpoint, use `model, subpixel, metadata = restore(path, "cpu")` from `maiden.adapter`. The loader reconstructs the architecture from the saved training arguments. Internal SR2D identifiers are retained for compatibility.

## Repository layout

- [maiden/](maiden/) — models, data processing, losses, training and evaluation
- [configs/maiden.json](configs/maiden.json) — shared training recipe and default variant
- [train.py](train.py) — launcher with a dry run and fresh output directories
- [docs/experiments.md](docs/experiments.md) — variant selection, datasets and evaluation

This release excludes datasets and cluster-specific job scripts. The audio protocol uses [NGAN](https://github.com/Magumbian/NGAN). The bundled EnCodec discriminator components retain their [MIT license](maiden/encodec/LICENSE).
