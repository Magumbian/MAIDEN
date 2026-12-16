## MAIDEN — Multi-rate Audio and Image Digital Enhancement Network

This release pairs the v1.0.0 source code with 16 trained checkpoints for image super-resolution and speech bandwidth extension.

**Start with `pre_full_pl_std.pt` (31.2 MiB).** This is the main model, trained with pre-upsampling, FiLM and reconstruction losses at fixed training rates.

The remaining 15 files cover the other combinations of architecture, conditioning, objective and rate augmentation. Each checkpoint includes training state. Historical training budgets differ across variants.

- [Download and verify the checkpoints](https://github.com/MarkMagumba/MAIDEN/blob/v1.0.0/README.md#download-pretrained-checkpoints)
- [Decode the filenames and run evaluations](https://github.com/MarkMagumba/MAIDEN/blob/v1.0.0/docs/experiments.md)

The 16 checkpoints total about 652 MiB. The source archives include the checksum manifest. Download the weights separately from the assets below.
