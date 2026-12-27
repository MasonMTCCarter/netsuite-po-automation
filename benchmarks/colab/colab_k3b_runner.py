"""Colab VM entrypoint: unpack K3b bundle and run Contender E + B Tier-R transfer eval."""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

BUNDLE = Path("/content/k3b_colab_bundle.tar.gz")
DEST = Path("/content/k3b_bundle")
OUT_DIR = Path("/content/k3b_out")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(DEST)

    env = os.environ.copy()
    env["KAGGLE_WORK_DIR"] = str(OUT_DIR)
    env["BENCH_DATA_DIR"] = str(DEST / "code")
    env["TIER_R_MANIFEST"] = str(DEST / "real_world" / "manifest.jsonl")
    env["LORA_ADAPTER_DIR"] = str(DEST / "lora_adapter")
    env["PYTHONUNBUFFERED"] = "1"

    subprocess.run(
        [sys.executable, "-u", str(DEST / "run_kernel_3b_tier_r.py")],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
