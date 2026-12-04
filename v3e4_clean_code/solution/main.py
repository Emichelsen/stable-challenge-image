"""All three steps in one command from the repository root: python v3e4_clean_code/solution/main.py

Setup: from the fork's top-level directory, using Python 3.12 and a CUDA-capable GPU:

    python -m pip install -r v3e4_clean_code/solution/requirements.txt
    python training_data.py
    python v3e4_clean_code/solution/main.py

The fork already contains the organizer scripts; no second clone is needed.
The training_data.py command downloads data/train.parquet into the repository.

Outputs below are relative to v3e4_clean_code: domain clusters (skipped when cache/domain_clusters.npy exists),
the encoder (about 108 min on an RTX 5070 Ti), then the ONNX file cache/REPRO_ONLY_V3E4.onnx.
Each step runs as its own process. The final encoder checkpoint is runs/final_simclr_w80_v3/ckpt.pt.
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLUSTERS = "../cache/domain_clusters.npy"
LEJEPA = "../runs/p1_lejepa/ckpt.pt"
ENCODER = "../runs/final_simclr_w80_v3/ckpt.pt"
ONNX = "../cache/REPRO_ONLY_V3E4.onnx"


def run(*args):
    print(f"\n=== python {' '.join(args)} ===", flush=True)
    if subprocess.call([sys.executable, *args], cwd=HERE):
        sys.exit(f"stopped: python {' '.join(args)} failed")


def main():
    argparse.ArgumentParser(description="Runs clustering, encoder training and ONNX export in order.").parse_args()  # no options
    clusters = (HERE / CLUSTERS).exists()
    for p in ([] if clusters else [LEJEPA]) + [ENCODER, ONNX]:  # check now, not after hours of training
        if (HERE / p).exists():
            sys.exit(f"{p} exists: move it away first.")
    if clusters:
        print(f"{CLUSTERS} exists: step 1 skipped")
    else:
        run("train.py", "--name", "p1_lejepa", "--method", "lejepa")
        run("cluster.py", LEJEPA)
    run("train.py", "--name", "final_simclr_w80_v3")
    run("export.py", ENCODER, "--out", ONNX)


if __name__ == "__main__":
    main()
