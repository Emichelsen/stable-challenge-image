"""Paths, the training data and the organisers' ridge probe."""

import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
CACHE = ROOT / "cache"
RUNS = ROOT / "runs"

sys.path.insert(0, str(REPO))
from evaluate import Ridge  # noqa: E402

# Classes of each source dataset; only used to report the purity of the domain clusters.
DOMAINS = [
    [2, 4, 6, 10, 11, 16, 21, 23, 26, 28],  # Imagenette
    [0, 3, 8, 12, 13, 18, 19, 20, 25, 29],  # Galaxy10 DECaLS
    [1, 5, 7, 9, 14, 15, 17, 22, 24, 27],  # EuroSAT
]


def load_train():
    """uint8 images [7500, 96, 96, 3] and labels (-1 = unlabelled), decoded once into cache/train_u8.npz."""
    cache = CACHE / "train_u8.npz"
    if cache.exists():
        d = np.load(cache)
        return d["x"], d["y"]
    import pyarrow.parquet as pq
    from PIL import Image

    t = pq.read_table(REPO / "data" / "train.parquet")
    x = np.stack([np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB"))
                  for c in t.column("image").to_pylist()])
    y = np.asarray(t.column("label").to_pylist(), np.int64)
    CACHE.mkdir(exist_ok=True)
    np.savez(cache, x=x, y=y)
    return x, y


def ridge_loo(z, y):
    """Leave-one-out accuracy of the organisers' ridge probe on the features z."""
    z = np.ascontiguousarray(z, dtype=np.float32)
    with np.errstate(all="ignore"):
        return float((Ridge().fit(z, y).loo_pred == y).mean())
