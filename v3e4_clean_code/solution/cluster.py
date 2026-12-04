"""Label-free domain clusters of the training images, written to cache/domain_clusters.npy (read by train.py).

    python cluster.py ../runs/p1_lejepa/ckpt.pt

k-means (k = 3) on the last-stage features of the LeJEPA encoder. The clusters are named without labels: galaxies
have the darkest top and bottom borders, satellite tiles the least fine detail. Labels only enter the printed purity.
"""

import argparse
import sys

import numpy as np
import torch

from common import CACHE, DOMAINS, load_train
from models import load_backbone, prep, recalibrate


def kmeans(f, k, restarts=20, iters=100, seed=0):
    """k-means with k-means++ starts; returns the assignment of the restart with the lowest inertia."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        c = [f[rng.integers(len(f))]]
        for _ in range(k - 1):
            d = np.min([((f - ci) ** 2).sum(1) for ci in c], 0)
            c.append(f[rng.choice(len(f), p=d / d.sum())])
        c = np.array(c)
        for _ in range(iters):
            a = np.argmin(((f[:, None] - c[None]) ** 2).sum(-1), 1)
            c = np.array([f[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
        inertia = ((f - c[a]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, a)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="the LeJEPA checkpoint, e.g. ../runs/p1_lejepa/ckpt.pt")
    ckpt = ap.parse_args().ckpt
    out = CACHE / "domain_clusters.npy"
    if out.exists():
        sys.exit(f"{out} exists and would be overwritten: move it away first.")
    x, y = load_train()
    X = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().cuda()
    bb = load_backbone(ckpt)
    recalibrate(bb, X)
    with torch.no_grad():
        f = torch.cat([bb(prep(X[i:i + 250])).float().cpu() for i in range(0, len(X), 250)]).numpy()
    f = f - f.mean(0)
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    u, s, vt = np.linalg.svd(f, full_matrices=False)
    g = u[:, :64] * s[:64]  # the first 64 principal components
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    a = kmeans(g, 3, restarts=30)

    # name the clusters without labels
    lum = x.astype(np.float32).mean(-1) / 255
    border = np.concatenate([lum[:, :8].reshape(len(x), -1), lum[:, -8:].reshape(len(x), -1)], 1).mean(1)
    lap = np.abs(4 * lum[:, 1:-1, 1:-1] - lum[:, :-2, 1:-1] - lum[:, 2:, 1:-1] - lum[:, 1:-1, :-2] - lum[:, 1:-1, 2:])
    hf = lap.mean((1, 2))  # fine detail
    cb = np.array([border[a == k].mean() for k in range(3)])
    ch = np.array([np.median(hf[a == k]) for k in range(3)])
    gal = int(cb.argmin())
    rest = [k for k in range(3) if k != gal]
    sat = rest[int(np.argmin(ch[rest]))]
    nat = [k for k in rest if k != sat][0]
    remap = np.empty(3, int)
    remap[[nat, gal, sat]] = [0, 1, 2]
    a = remap[a]  # 0 natural photos, 1 galaxies, 2 satellite tiles
    print("cluster border brightness", cb.round(3), "median HF energy", ch.round(4))

    # report only: purity on the labelled images
    lab = y >= 0
    lut = {c: d for d, cs in enumerate(DOMAINS) for c in cs}
    conf = np.zeros((3, 3), int)
    for di, ai in zip([lut[int(c)] for c in y[lab]], a[lab]):
        conf[di, ai] += 1
    print("rows: source dataset of the labelled images, columns: cluster\n", conf)
    print("purity on labelled images:", np.trace(conf) / conf.sum())
    print("cluster sizes:", {n: int((a == k).sum()) for k, n in enumerate(["natural", "galaxy", "satellite"])})
    np.save(out, a)


if __name__ == "__main__":
    main()
