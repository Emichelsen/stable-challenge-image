"""Train matched ResNet9 LeJEPA and VICReg encoders on the challenge images."""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import export, image_batch, image_data, image_split


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU())


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(conv(channels, channels), conv(channels, channels))

    def forward(self, x):
        return x + self.layers(x)


class ResNet9(nn.Module):
    def __init__(self, width, resolution=64):
        super().__init__()
        self.resolution = resolution
        self.layers = nn.Sequential(
            conv(3, width, stride=2), conv(width, 2 * width), nn.MaxPool2d(2),
            Residual(2 * width), conv(2 * width, 4 * width), nn.MaxPool2d(2),
            conv(4 * width, 4 * width), nn.MaxPool2d(2), Residual(4 * width),
            nn.MaxPool2d(resolution // 32), nn.Flatten(), nn.Linear(16 * width, 512),
        )

    def forward(self, images):
        if self.resolution == 64:
            images = F.interpolate(images, size=(64, 64), mode="bilinear", align_corners=False)
        return F.pad(self.layers(images), (0, 512))

    def local_and_global(self, images):
        for layer in list(self.layers)[:-3]:
            images = layer(images)
        return images, self.layers[-1](self.layers[-3](images).flatten(1))


def views(batch, resolution):
    """Three moderate crops with shared settings across the two objectives."""
    n = len(batch) * 3
    identity = torch.eye(2, 3, device=batch.device).expand(n, -1, -1).clone()
    scale = 0.72 + 0.28 * torch.rand((n, 1), device=batch.device)
    flip = torch.where(torch.rand((n, 1), device=batch.device) < 0.5, -1, 1)
    identity[:, 0, 0] = (scale * flip).flatten()
    identity[:, 1, 1] = scale.flatten()
    identity[:, :, 2] = (2 * torch.rand((n, 2), device=batch.device) - 1) * (1 - scale)
    augmented = F.grid_sample(batch.repeat(3, 1, 1, 1),
                              F.affine_grid(identity, (n, 3, resolution, resolution), align_corners=False),
                              align_corners=False)
    gain = 0.85 + 0.30 * torch.rand((n, 3, 1, 1), device=batch.device)
    offset = 0.20 * torch.rand((n, 1, 1, 1), device=batch.device) - 0.10
    return augmented * gain + offset, identity


def aligned_patches(features, transforms):
    """Gather feature cells at shared locations in the original image."""
    axis = features.new_tensor((-0.38, -0.12, 0.12, 0.38))
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    anchors = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
    # The crop transforms map view coordinates to original-image coordinates.
    # All chosen anchors are in the common central area of the three crops.
    view = (anchors - transforms[:, None, :, 2]) / transforms.diagonal(dim1=1, dim2=2)[:, None]
    height, width = features.shape[-2:]
    cells = ((view + 1) * features.new_tensor((width, height)) / 2).floor().long()
    indices = cells[..., 1].clamp(0, height - 1) * width + cells[..., 0].clamp(0, width - 1)
    tokens = features.flatten(2).transpose(1, 2)
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, features.shape[1]))


def lejepa(z, directions, rng):
    # Characteristic function distance to N(0,1), estimated along random directions.
    projection = F.normalize(torch.randn(z.shape[-1], directions, generator=rng).to(z.device), dim=0)
    grid = torch.linspace(0, 5, 9, device=z.device)
    target = (-grid.square() / 2).exp()
    angles = (z.flatten(0, 1) @ projection).unsqueeze(-1) * grid
    discrepancy = ((angles.cos().mean(0) - target).square() + angles.sin().mean(0).square()) * target
    regularizer = 2 * z.shape[0] * z.shape[1] * torch.trapz(discrepancy, grid, dim=-1).mean()
    return (z - z.mean(0)).square().mean() + 0.01 * regularizer


def vicreg(z):
    # Average over the three view pairs to match LeJEPA's input budget.
    invariance = sum(F.mse_loss(z[i], z[j]) for i, j in ((0, 1), (0, 2), (1, 2))) / 3
    centered = z - z.mean(1, keepdim=True)
    covariance = centered.transpose(-1, -2) @ centered / (z.shape[1] - 1)
    variances = covariance.diagonal(dim1=-2, dim2=-1)
    std_penalty = F.relu(1 - (variances + 1e-4).sqrt()).mean()
    off_diagonal = covariance - torch.diag_embed(variances)
    return 25 * (invariance + std_penalty) + 2 * off_diagonal.square().sum((-2, -1)).mean() / z.shape[-1]


def official_ridge(path):
    spec = importlib.util.spec_from_file_location("challenge_image_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Ridge


@torch.inference_mode()
def embeddings(model, images, rows, device):
    return torch.cat([model(image_batch(images, rows[i:i + 64], device))[:, :512].cpu()
                      for i in range(0, len(rows), 64)]).numpy().astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objective", choices=("lejepa", "vicreg"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--directions", type=int, default=256)
    parser.add_argument("--resolution", type=int, choices=(64, 96), default=64)
    parser.add_argument("--patch-weight", type=float, default=0,
                        help="coefficient for local VICReg on corresponding patches")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if min(args.epochs, args.width, args.directions) < 1 or args.batch < 2:
        parser.error("Positive epochs, width, directions and batch of at least two are required.")
    if not 0 <= args.patch_weight <= 1 or (
            args.patch_weight and (args.objective != "vicreg" or args.resolution != 96)):
        parser.error("Use a patch weight in [0, 1] with 96-pixel VICReg.")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    direction_rng = torch.Generator().manual_seed(args.seed + 1000)
    order = np.random.default_rng(args.seed)
    images, labels = image_data(args.data)
    train, fit, dev = image_split(labels, np.random.default_rng(2952))
    ridge = official_ridge(args.evaluator)
    encoder = ResNet9(args.width, args.resolution).to(device, memory_format=torch.channels_last)
    projector = nn.Sequential(nn.Linear(512, 1024, bias=False), nn.BatchNorm1d(1024),
                              nn.ReLU(), nn.Linear(1024, 128)).to(device)
    params = [*encoder.parameters(), *projector.parameters()]
    patch_projector = None
    if args.patch_weight:
        # Keep the minibatch/augmentation RNG stream matched to the global control.
        with torch.random.fork_rng(devices=[]):
            patch_projector = nn.Linear(4 * args.width, 128).to(device)
        params.extend(patch_projector.parameters())
    optimizer = torch.optim.AdamW(params, lr=1.8e-3, weight_decay=0.05)
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"training {args.objective} on {len(train)} images, {len(dev)} development images", flush=True)
    history = []
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        encoder.train()
        batches = order.permutation(train)
        for begin in range(0, len(batches) - 1, args.batch):
            rows = batches[begin:begin + args.batch]
            augmented, transforms = views(image_batch(images, rows, device), args.resolution)
            augmented = augmented.contiguous(memory_format=torch.channels_last)
            if patch_projector is None:
                encoded = encoder.layers(augmented)
            else:
                feature_map, encoded = encoder.local_and_global(augmented)
            projection = projector(encoded).reshape(3, len(rows), -1)
            loss = (lejepa(projection, args.directions, direction_rng)
                    if args.objective == "lejepa" else vicreg(projection))
            if patch_projector is not None:
                local = patch_projector(aligned_patches(feature_map, transforms)).reshape(3, -1, 128)
                loss = loss + args.patch_weight * vicreg(local)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Nonfinite loss at epoch {epoch}")
        if epoch in {1, 3, 10, 20, args.epochs}:
            encoder.eval()
            x, y = embeddings(encoder, images, fit, device), embeddings(encoder, images, dev, device)
            correct = int((ridge().fit(x, labels[fit]).predict(y) == labels[dev]).sum())
            update = {"epoch": epoch, "correct": correct, "examples": len(dev),
                      "last_loss": loss.item(), "seconds": round(time.monotonic() - start, 1)}
            history.append(update)
            print(json.dumps(update), flush=True)
    torch.save(encoder.state_dict(), args.out / "encoder.pt")
    np.savez_compressed(args.out / "development.npz", fit=fit, dev=dev, x=x, y=y)
    report = {"config": vars(args), "history": history}
    metrics = args.out / "metrics.json"
    metrics.write_text(json.dumps(report, default=str, indent=2) + "\n")
    sample = image_batch(images, dev[:2], device)
    report["onnx_bytes"] = export(encoder, (sample,), args.out / "model.onnx")
    metrics.write_text(json.dumps(report, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
