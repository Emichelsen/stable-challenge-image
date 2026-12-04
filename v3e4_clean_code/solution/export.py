"""Export the encoder with readout E4 as one ONNX file with int8 weights, then check it.

    python export.py ../runs/final_simclr_w80_v3/ckpt.pt --out ../cache/REPRO_ONLY_V3E4.onnx

Readout E4, fitted on all 7,500 training images without labels: BatchNorm re-estimated at 112 px; average and max
pooling of the four stages over eight views (2,400 features); PCA per stage to 608 / 240 / 112 / 64 dimensions with
variance shares .50 / .28 / .14 / .08; a fixed random rotation. Everything after the encoder is one linear layer.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

from augment import MEAN, STD, normalize
from common import REPO, load_train
from models import load_backbone, recalibrate

DIM = 1024  # embedding size required by the challenge
RES = 112  # size of every view in px
# (x0, y0, side, flip): a crop of the 96 px input, flipped left-right if flip = 1
VIEWS = [(0, 0, 88, 0), (8, 8, 88, 1), (8, 0, 88, 1), (0, 8, 88, 0),
         (0, 0, 80, 0), (16, 16, 80, 1), (0, 0, 72, 0), (24, 24, 72, 1)]
# one block per stage (3 = last): (pooled features, PCA dimensions, share of the variance)
BLOCKS = [([(3, "avg"), (3, "max")], 608, 0.50), ([(2, "avg"), (2, "max")], 240, 0.28),
          ([(1, "avg"), (1, "max")], 112, 0.14), ([(0, "avg"), (0, "max")], 64, 0.08)]


def make_view(x, v):
    x0, y0, s, flip = v
    c = F.interpolate(x[:, :, y0:y0 + s, x0:x0 + s], size=(RES, RES), mode="bilinear", align_corners=False)
    return c.flip(3) if flip else c


def pool(m, kind):
    return m.mean((2, 3)) if kind == "avg" else m.amax((2, 3))


@torch.no_grad()
def pooled(bb, X, bs=250):
    """(stage, 'avg' | 'max') -> float64 [N, C]: pooled features of the uint8 images X, averaged over the views."""
    out = {}
    for i in range(0, len(X), bs):
        x = normalize(X[i:i + bs].float() / 255)
        acc = {}
        for v in VIEWS:
            maps = bb.forward_maps(make_view(x, v).contiguous(memory_format=torch.channels_last))
            for s, m in enumerate(maps):
                m = m.float()
                for p in ("avg", "max"):
                    acc[(s, p)] = acc.get((s, p), 0) + pool(m, p) / len(VIEWS)
        for k, val in acc.items():
            out.setdefault(k, []).append(val.cpu())
    return {k: torch.cat(v).numpy().astype(np.float64) for k, v in out.items()}


def fit_block(f, keys, k, share):
    """Per-feature scale, mean and projection [features, k] of one block."""
    parts = [f[key] for key in keys]
    w = [1.0 / np.sqrt(p.var(0).sum()) for p in parts]  # avg and max parts get the same total variance
    scale = np.concatenate([np.full(p.shape[1], wi) for p, wi in zip(parts, w)])
    z = np.concatenate(parts, 1) * scale
    mu = z.mean(0)
    e, U = np.linalg.eigh(np.cov((z - mu).T))
    k = min(k, z.shape[1])
    e, U = e[::-1][:k], U[:, ::-1][:, :k]  # the top k principal axes
    return scale, mu, U * np.sqrt(share / max(e.sum(), 1e-12))  # the block's variance becomes `share`


def linear_readout(f):
    """The PCA blocks and the rotation as one affine map: feature order, input scale, weight [1024, 2400], bias."""
    keys = [key for bkeys, _, _ in BLOCKS for key in bkeys]
    off, o = {}, 0
    for key in keys:
        off[key] = (o, o + f[key].shape[1])
        o += f[key].shape[1]
    in_scale = np.ones(o)
    cols, consts = [], []
    for bkeys, k, share in BLOCKS:
        scale, mu, U = fit_block(f, bkeys, k, share)
        Wb = np.zeros((o, U.shape[1]))
        r = 0
        for key in bkeys:
            d = f[key].shape[1]
            in_scale[off[key][0]:off[key][1]] = scale[r:r + d]
            Wb[off[key][0]:off[key][1]] = U[r:r + d]
            r += d
        cols.append(Wb)
        consts.append(mu @ U)
    W, c = np.concatenate(cols, 1), np.concatenate(consts)
    R = np.linalg.qr(np.random.default_rng(0).normal(size=(W.shape[1], W.shape[1])))[0]  # fixed random rotation
    return keys, in_scale, (W @ R.T).T, -(c @ R.T)


class Embedder(nn.Module):
    """The submitted model: normalised images [B, 3, 96, 96] -> embeddings [B, 1024]."""

    def __init__(self, backbone, keys, in_scale, weight, bias):
        super().__init__()
        self.backbone, self.keys = backbone, list(keys)
        self.register_buffer("in_scale", torch.tensor(in_scale, dtype=torch.float32))
        self.proj = nn.Linear(weight.shape[1], weight.shape[0])
        self.proj.weight.data = torch.tensor(weight, dtype=torch.float32).contiguous()
        self.proj.bias.data = torch.tensor(bias, dtype=torch.float32)

    def forward(self, x):
        acc = None
        for v in VIEWS:  # one view at a time, to save memory
            maps = self.backbone.forward_maps(make_view(x, v))
            f = torch.cat([pool(maps[s], p) for s, p in self.keys], 1)
            acc = f if acc is None else acc + f
        z = self.proj(acc / len(VIEWS) * self.in_scale)
        return F.pad(z, (0, DIM - z.shape[1]))  # pads nothing; kept so the file matches the online one byte for byte


def weight_usage(graph):
    """Initializer name -> axis of its output channels, for the weights of Conv, Gemm and MatMul nodes."""
    use = {}
    for n in graph.node:
        if n.op_type == "Conv" and len(n.input) > 1:
            use.setdefault(n.input[1], 0)
        elif n.op_type == "Gemm":
            tb = next((a.i for a in n.attribute if a.name == "transB"), 0)
            use.setdefault(n.input[1], 0 if tb else 1)
        elif n.op_type == "MatMul":
            use.setdefault(n.input[1], 1)
    return use


def compress_int8(src, dst, min_size=1024):
    """Store every large float32 weight as int8 with one scale per output channel, restored by Cast and Mul."""
    m = onnx.load(src)
    g = m.graph
    use = weight_usage(g)
    input_names = {i.name for i in g.input}
    new_nodes = []
    for init in list(g.initializer):
        if init.name not in use or init.name in input_names:
            continue
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.size < min_size:
            continue
        g.initializer.remove(init)
        axis = use[init.name]
        red = tuple(i for i in range(w.ndim) if i != axis)
        scale = (np.abs(w).max(axis=red) / 127.0).astype(np.float32)
        scale[scale == 0] = 1e-12
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
        g.initializer.extend([numpy_helper.from_array(q, init.name + "__q"),
                              numpy_helper.from_array(scale.reshape(shape), init.name + "__s")])
        new_nodes.append(helper.make_node("Cast", [init.name + "__q"], [init.name + "__qf"], to=TensorProto.FLOAT))
        new_nodes.append(helper.make_node("Mul", [init.name + "__qf", init.name + "__s"], [init.name]))
    for n in reversed(new_nodes):
        g.node.insert(0, n)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def onnx_embed(path, x_u8, batch=256):
    """Embeddings of uint8 images [N, 96, 96, 3] from an ONNX file, with onnxruntime on the CPU."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count()
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    x = x_u8.astype(np.float32) / 255.0
    x = ((x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)).astype(np.float32).transpose(0, 3, 1, 2)
    return np.concatenate([sess.run(None, {"image": x[i:i + batch]})[0] for i in range(0, len(x), batch)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="a train.py checkpoint, e.g. ../runs/final_simclr_w80_v3/ckpt.pt")
    ap.add_argument("--out", required=True, help="the ONNX file to write")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists: choose a new name.")

    x, _ = load_train()  # no labels
    X = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().cuda()
    bb = load_backbone(a.ckpt)
    recalibrate(bb, X, RES)
    keys, in_scale, weight, bias = linear_readout(pooled(bb, X))
    print(f"readout fitted on {len(X)} images: {weight.shape[1]} pooled features -> {weight.shape[0]} dimensions, "
          f"{len(VIEWS)} views at {RES} px")
    sample = np.arange(0, len(x), 10)  # 750 images for the checks
    f_s = pooled(bb, X[torch.from_numpy(sample).cuda()])
    z_ref = ((np.concatenate([f_s[k] for k in keys], 1) * in_scale) @ weight.T + bias).astype(np.float32)

    model = Embedder(bb.cpu().float().to(memory_format=torch.contiguous_format), keys, in_scale, weight, bias).eval()
    tmp = tempfile.mkdtemp()
    fp32 = os.path.join(tmp, "fp32.onnx")
    torch.onnx.export(model, (torch.randn(2, 3, 96, 96),), fp32, input_names=["image"], output_names=["embedding"],
                      dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17,
                      dynamo=False)  # the TorchScript exporter, as for the online file
    m = onnx.load(fp32)  # the Pad leaves the second output size open: declare [batch, 1024]
    d = m.graph.output[0].type.tensor_type.shape.dim[1]
    d.Clear()
    d.dim_value = DIM
    onnx.save(m, fp32)
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    compress_int8(fp32, out)
    size = os.path.getsize(out)
    print(f"wrote {out}: {size / 2**20:.2f} MiB, {20 * 2**20 - size:,} bytes under the 20 MiB limit")
    if size > 20 * 2**20:
        sys.exit("the file exceeds 20 MiB")

    z32 = onnx_embed(fp32, x[sample])
    shutil.rmtree(tmp, ignore_errors=True)
    zq = onnx_embed(out, x[sample])
    rel = lambda p, q: float(np.linalg.norm(p - q) / np.linalg.norm(q))  # noqa: E731
    print(f"relative difference on {len(sample)} images: ONNX fp32 vs GPU reference {rel(z32, z_ref):.2e}, "
          f"int8 file vs fp32 {rel(zq, z32):.2e}")
    print("\n=== test_submission.py ===", flush=True)
    sys.exit(subprocess.call([sys.executable, str(REPO / "test_submission.py"), out]))


if __name__ == "__main__":
    main()
