"""Self-supervised training on the 7,500 challenge images; no labels in the objective.

    python train.py --name p1_lejepa --method lejepa  # encoder for the domain clusters (then cluster.py)
    python train.py --name final_simclr_w80_v3        # the V3E4 encoder; reads cache/domain_clusters.npy

Writes runs/<name>/: args.json, log.jsonl and ckpt.pt (saved at every probe epoch; the last one is the result).
Labels only feed the logged probe. GPU training is not bit-reproducible: the same seed gives a slightly different
encoder each time.
"""

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from augment import MultiCropAug
from common import CACHE, RUNS, load_train, ridge_loo
from models import ResNet, mlp, prep, recalibrate

RECIPES = {
    # the V3E4 encoder
    "simclr": dict(widths=(80, 160, 320, 640), opt="lars", lr=0.4, wd=1e-5, epochs=800, eval_every=100,
                   domain_aug=True, temp=0.2),
    # the encoder behind the domain clusters
    "lejepa": dict(widths=(64, 128, 256, 512), opt="adamw", lr=2e-3, wd=0.05, epochs=100, eval_every=20,
                   domain_aug=False, lam=0.05, slices=256),
}
BATCH = 256  # images per step, 2 global + 6 local views each
WARMUP = 10  # epochs of linear warm-up, then cosine decay to 0.1% of the peak


def simclr_loss(zg, zl, temp):
    """Multi-positive NT-Xent (zg [2, B, D], zl [6, B, D]): the other 7 views of an image are its positives."""
    z = torch.cat([zg, zl], 0)  # [V, B, D]
    V, B, _ = z.shape
    z = F.normalize(z.reshape(V * B, -1), dim=1)
    ids = torch.arange(B, device=z.device).repeat(V)  # image of each view
    sim = z @ z.T / temp
    eye = torch.eye(V * B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)  # no self-pairs
    pos = (ids[:, None] == ids[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return (-(logp * pos).sum(1) / pos.sum(1)).mean()


class SIGReg(nn.Module):
    """LeJEPA's SIGReg: Epps-Pulley test of Gaussianity on random 1-D projections."""

    def __init__(self, slices, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[[0, -1]] = dt
        phi = torch.exp(-t.square() / 2)
        self.slices = slices
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("w", w * phi)

    def forward(self, z):  # z: [V, B, D]
        A = torch.randn(z.shape[-1], self.slices, device=z.device)  # new directions at every step
        A = A / A.norm(dim=0, keepdim=True)
        xt = (z @ A).unsqueeze(-1) * self.t  # [V, B, slices, knots]
        err = (xt.cos().mean(-3) - self.phi).square() + xt.sin().mean(-3).square()
        return ((err @ self.w) * z.shape[-2]).mean()


def lejepa_loss(zg, zl, sigreg, lam):
    """Mean squared distance of every view to its image's mean global view, plus SIGReg with weight lam."""
    z = torch.cat([zg, zl], 0)  # [V, B, D]
    inv = (z - zg.mean(0, keepdim=True)).square().mean()
    sig = sigreg(z)
    return (1 - lam) * inv + lam * sig


class LARS(torch.optim.Optimizer):
    """Momentum SGD. In groups with lars=True the update is gradient + weight decay, scaled by eta |w| / |update|."""

    def __init__(self, params, lr, momentum=0.9, weight_decay=0.0, eta=0.02):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eta=eta, lars=True))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                d = p.grad
                if g["lars"]:
                    d = d.add(p, alpha=g["weight_decay"])
                    pn, dn = torch.norm(p), torch.norm(d)
                    q = torch.where((pn > 0) & (dn > 0), g["eta"] * pn / dn, torch.ones_like(pn))
                    d = d.mul(q)
                st = self.state[p]
                if "mu" not in st:
                    st["mu"] = torch.zeros_like(p)
                mu = st["mu"].mul_(g["momentum"]).add_(d)
                p.add_(mu, alpha=-g["lr"])


def make_optimizer(params, opt, lr, wd):
    """Weight decay and LARS scaling only for weight matrices and kernels, not for biases and BatchNorm."""
    decay = [p for p in params if p.ndim > 1]
    no_decay = [p for p in params if p.ndim <= 1]
    if opt == "adamw":
        return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
                                 lr=lr, betas=(0.9, 0.95))
    return LARS([{"params": decay, "weight_decay": wd, "lars": True},
                 {"params": no_decay, "weight_decay": 0.0, "lars": False}], lr=lr)


def lr_at(step, peak, total, warm):
    if step < warm:
        return peak * (step + 1) / warm
    return peak * (0.001 + 0.999 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))


@torch.no_grad()
def probe(backbone, X, XL, yl, bs=500):
    """Monitoring only: ridge leave-one-out accuracy on last-stage features of the labelled images XL, with BatchNorm
    re-estimated on X. The training BatchNorm state is put back afterwards."""
    bns = [m for m in backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    saved = [(m.momentum, m.running_mean.clone(), m.running_var.clone()) for m in bns]
    recalibrate(backbone, X)
    f = torch.cat([backbone(prep(XL[i:i + bs])).float().cpu() for i in range(0, len(XL), bs)]).numpy()
    for m, (mom, rm, rv) in zip(bns, saved):
        m.momentum = mom
        m.running_mean.copy_(rm)
        m.running_var.copy_(rv)
    backbone.train()
    return round(ridge_loo(f, yl), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="output folder runs/<name>")
    ap.add_argument("--method", default="simclr", choices=list(RECIPES))
    ap.add_argument("--epochs", type=int, help="default: 800 (simclr) or 100 (lejepa)")
    ap.add_argument("--eval-every", type=int, help="epochs between probes; default: 100 (simclr) or 20 (lejepa)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    # saved in args.json and in the checkpoint
    cfg = dict(name=a.name, method=a.method, seed=a.seed, **RECIPES[a.method], blocks=(2, 2, 2, 2), batch=BATCH,
               warmup=WARMUP)
    if a.epochs is not None:
        cfg["epochs"] = a.epochs
    if a.eval_every is not None:
        cfg["eval_every"] = a.eval_every

    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    out = RUNS / cfg["name"]
    if (out / "ckpt.pt").exists():
        raise SystemExit(f"{out} already holds a checkpoint: choose a new --name.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(cfg, indent=2))

    x, y = load_train()
    X = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(dev)  # uint8 [7500, 3, 96, 96] on the GPU
    lab = np.flatnonzero(y >= 0)
    XL, yl = X[lab], y[lab]  # the labelled images, for the probe
    dom = None
    if cfg["domain_aug"]:  # label-free domain cluster of every image
        dom = torch.from_numpy(np.load(CACHE / "domain_clusters.npy")).long().to(dev)
    print(f"training images: {len(X)}, labelled images for the monitoring probe: {len(XL)}")

    backbone = ResNet(cfg["widths"], cfg["blocks"]).to(dev).to(memory_format=torch.channels_last)
    proj = mlp(backbone.dim, 2048, 128).to(dev)  # projection head, only used by the loss
    print(f"encoder {sum(p.numel() for p in backbone.parameters()) / 1e6:.2f}M parameters, "
          f"projection head {sum(p.numel() for p in proj.parameters()) / 1e6:.2f}M")
    sigreg = SIGReg(cfg["slices"]).to(dev) if cfg["method"] == "lejepa" else None
    aug = MultiCropAug(domain=cfg["domain_aug"])
    peak = cfg["lr"]  # for batch 256
    opt = make_optimizer(list(backbone.parameters()) + list(proj.parameters()), cfg["opt"], peak, cfg["wd"])
    steps = len(X) // BATCH  # 29; the last 76 images of each shuffle are skipped
    total, warm = cfg["epochs"] * steps, WARMUP * steps
    bns = [m for m in backbone.modules() if isinstance(m, nn.BatchNorm2d)]

    log = out / "log.jsonl"
    log.write_text("")
    step, t0 = 0, time.time()
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(len(X), device=dev)
        te, losses = time.time(), []
        for it in range(steps):
            idx = perm[it * BATCH:(it + 1) * BATCH]
            g, loc = aug(X[idx].float() / 255, None if dom is None else dom[idx])
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step, peak, total, warm)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zg = proj(backbone(torch.cat(g).contiguous(memory_format=torch.channels_last))).float()
                zg = zg.view(2, BATCH, -1)
                for m in bns:  # local views: normalised by their batch statistics, kept out of the running ones
                    m.momentum = 0.0
                hl = backbone(torch.cat(loc).contiguous(memory_format=torch.channels_last))
                for m in bns:
                    m.momentum = 0.1
                zl = proj(hl).float().view(len(loc), BATCH, -1)
            if sigreg is None:
                loss = simclr_loss(zg, zl, cfg["temp"])
            else:
                loss = lejepa_loss(zg, zl, sigreg, cfg["lam"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            losses.append(loss.item())
        rec = {"epoch": ep + 1, "loss": round(float(np.mean(losses)), 5),
               "lr": round(lr_at(step - 1, peak, total, warm), 6), "sec": round(time.time() - te, 1)}
        if (ep + 1) % cfg["eval_every"] == 0 or ep + 1 == cfg["epochs"]:
            rec["probe"] = probe(backbone, X, XL, yl)
            torch.save({"backbone": backbone.state_dict(), "proj": proj.state_dict(), "args": cfg, "epoch": ep + 1},
                       out / "ckpt.pt")
            torch.cuda.empty_cache()  # free the probe's GPU memory
        print(json.dumps(rec), flush=True)
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
