import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def main():
    config = json.loads(Path(__file__).with_name("configs").joinpath("maiden.json").read_text())
    parser = argparse.ArgumentParser(description="Launch a MAIDEN joint training run")
    parser.add_argument("--variant", default=config["variant"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if not re.fullmatch(r"(pre|pix)_(full|none)_(pl|gan)_(std|rob)", options.variant):
        parser.error("Expected (pre|pix)_(full|none)_(pl|gan)_(std|rob)")
    if options.gpus < 1:
        parser.error("At least one GPU is required")
    arch, film, loss, rates = options.variant.split("_")
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc-per-node={options.gpus}", "-m", "maiden.train_joint",
        "--run-dir", str(options.run_dir), "--film-conditioning", film,
        *map(os.path.expanduser, config["arguments"]),
    ]
    if arch == "pix":
        command.append("--subpixel")
    if loss == "gan":
        command.extend(["--gan-image", "--gan-audio"])
    if rates == "rob":
        command.extend(["--rate-aug", "0.5", "--scale-drop", "0.3"])
    print(shlex.join(command), flush=True)
    if not options.dry_run:
        options.run_dir.mkdir(parents=True, exist_ok=False)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
