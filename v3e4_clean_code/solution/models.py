"""The encoder (ResNet-18 layout), the projection head and helpers for using a trained encoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from augment import normalize


def conv_bn_relu(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        nn.init.zeros_(self.bn2.weight)  # the residual branch starts at zero
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        idt = x if self.down is None else self.down(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + idt, inplace=True)


class ResNet(nn.Module):
    """Stem of three 3x3 convolutions (the first with stride 2), no max-pool, four stages of two basic blocks.
    A 96 px input gives stage outputs of 48, 24, 12 and 6 px."""

    def __init__(self, widths=(64, 128, 256, 512), blocks=(2, 2, 2, 2), stem=32):
        super().__init__()
        self.stem = nn.Sequential(conv_bn_relu(3, stem, 2), conv_bn_relu(stem, stem), conv_bn_relu(stem, widths[0]))
        layers, cin = [], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            blks = []
            for j in range(n):
                blks.append(BasicBlock(cin, w, 2 if (j == 0 and i > 0) else 1))
                cin = w
            layers.append(nn.Sequential(*blks))
        self.layers = nn.ModuleList(layers)
        self.dim = widths[-1]
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward_maps(self, x):
        x = self.stem(x)
        maps = []
        for layer in self.layers:
            x = layer(x)
            maps.append(x)
        return maps

    def forward(self, x):
        return self.forward_maps(x)[-1].mean((2, 3))  # last stage, average-pooled


def mlp(din, hidden, dout, layers=3):
    mods, d = [], din
    for _ in range(layers - 1):
        mods += [nn.Linear(d, hidden, bias=False), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True)]
        d = hidden
    mods.append(nn.Linear(d, dout))
    return nn.Sequential(*mods)


def load_backbone(path):
    """The encoder of a train.py checkpoint, on the GPU, in eval mode."""
    ck = torch.load(path, map_location="cuda", weights_only=False)
    a = ck["args"]
    bb = ResNet(tuple(a["widths"]), tuple(a["blocks"])).cuda().to(memory_format=torch.channels_last)
    bb.load_state_dict(ck["backbone"])
    return bb.eval()


def prep(xu8, res=96):
    """uint8 images [B, 3, 96, 96] -> normalised float images at res px."""
    x = normalize(xu8.float() / 255)
    if res != 96:
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
    return x.contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def recalibrate(bb, X, res=96, bs=500):
    """Re-estimate the BatchNorm statistics on the clean images X at res px; leaves bb in eval mode, momentum None."""
    bns = [m for m in bb.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # plain average over the chunks
    bb.train()
    for xb in X.tensor_split(-(-len(X) // bs)):  # equal chunks
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bb(prep(xb, res))
    bb.eval()
