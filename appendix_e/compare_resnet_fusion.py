"""Compare frozen ResNet and ViT features with the official challenge probe."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import image_data, image_split, read_embeddings
from train_resnet_ssl import official_ridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    images, labels = image_data(args.data)
    _, fit, dev = image_split(labels, np.random.default_rng(2952))
    ridge = official_ridge(args.evaluator)
    incumbent = tuple(z.numpy().astype(np.float64) for z in
                      read_embeddings(args.incumbent, images, fit, dev))
    vit = tuple(z[:, :384] for z in incumbent)
    correctness = {}

    def evaluate(name, pair):
        prediction = ridge().fit(pair[0], labels[fit]).predict(pair[1])
        correctness[name] = prediction == labels[dev]

    evaluate("vit", vit)
    for run in args.runs:
        with np.load(run / "development.npz", allow_pickle=False) as features:
            if not np.array_equal(features["fit"], fit) or not np.array_equal(features["dev"], dev):
                raise ValueError(f"Split mismatch in {run}")
        exported = read_embeddings(run / "model.onnx", images, fit, dev)
        if any(z[:, 512:].count_nonzero().item() for z in exported):
            raise ValueError(f"Expected zero padding after the 512 encoder features in {run}")
        pair = tuple(z[:, :512].numpy().astype(np.float64) for z in exported)
        evaluate(run.name, pair)
        evaluate(f"vit+{run.name}", tuple(np.c_[a, b] for a, b in zip(vit, pair)))
        # Match the existing ConvNeXt branch's feature count without fitting to development images.
        mean = pair[0].mean(0)
        scale = pair[0].std(0) + 1e-6
        fit_normalized, dev_normalized = ((z - mean) / scale for z in pair)
        _, _, basis = np.linalg.svd(fit_normalized, full_matrices=False)
        compressed = fit_normalized @ basis[:320].T, dev_normalized @ basis[:320].T
        evaluate(f"vit+{run.name}-pca320", tuple(np.c_[a, b] for a, b in zip(vit, compressed)))

    vit_baseline = correctness["vit"]
    report = {"development_images": len(dev), "results": {
        name: {"correct": int(result.sum()),
               "gained_vs_vit": int((result & ~vit_baseline).sum()),
               "lost_vs_vit": int((~result & vit_baseline).sum())}
        for name, result in correctness.items()
    }}
    message = json.dumps(report, indent=2)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(message + "\n")
    print(message)


if __name__ == "__main__":
    main()
