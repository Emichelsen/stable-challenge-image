"""Batched data augmentation on the GPU: float images [B, 3, H, W] in [0, 1], random parameters per image.
Random numbers are drawn in the original code's order, some even when unused, so the random sequence is the same.
"""

import math

import torch
import torch.nn.functional as F

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # as in the evaluator
_MEAN = torch.tensor(MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(STD).view(1, 3, 1, 1)
_GRAY = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])

# Preset v3, per domain cluster: crop areas (global, local), colour jitter (brightness, contrast, saturation, hue),
# quarter turns and up-down flips, how far the crop centre may move (1 = anywhere), a random angle for the crop box.
DOMAIN_AUG = [
    # 0 natural photos
    dict(gscale=(0.25, 1.0), lscale=(0.05, 0.25), jitter=(0.4, 0.4, 0.2, 0.1), dihedral=False, shift=1.0, rot=False),
    # 1 galaxies
    dict(gscale=(0.35, 1.0), lscale=(0.08, 0.3), jitter=(0.4, 0.4, 0.1, 0.02), dihedral=True, shift=0.35, rot=True),
    # 2 satellite tiles
    dict(gscale=(0.25, 1.0), lscale=(0.05, 0.25), jitter=(0.4, 0.4, 0.2, 0.05), dihedral=True, shift=1.0, rot=False),
]


def uniform(n, lo, hi, dev):
    return torch.rand(n, device=dev) * (hi - lo) + lo


def normalize(x):
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


def gray(x):
    return (x * _GRAY.to(x.device)).sum(1, keepdim=True)


def random_resized_crop(x, size, scale, shift, angle, ratio=(3 / 4, 4 / 3)):
    """A random box resized to size px in one grid_sample: area in `scale`, aspect ratio in `ratio`, left-right
    flip, turned by `angle` (None or a tensor [B]), centre moved by up to `shift`; corners outside reflect."""
    B, dev = x.shape[0], x.device
    lo, hi = scale
    area = torch.rand(B, device=dev) * (hi - lo) + lo
    r = torch.exp(uniform(B, math.log(ratio[0]), math.log(ratio[1]), dev))
    w = torch.sqrt(area * r).clamp(max=1.0)
    h = torch.sqrt(area / r).clamp(max=1.0)
    if angle is None:
        ca, sa, ex, ey = 1.0, 0.0, w, h
    else:
        ca, sa = torch.cos(angle), torch.sin(angle)
        ex, ey = ca.abs() * w + sa.abs() * h, sa.abs() * w + ca.abs() * h  # half-extent of the turned box
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - ex).clamp(min=0) * shift
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - ey).clamp(min=0) * shift
    sx = torch.where(torch.rand(B, device=dev) < 0.5, -w, w)  # left-right flip
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = ca * sx, -sa * h, cx
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sa * sx, ca * h, cy
    grid = F.affine_grid(theta, (B, 3, size, size), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def random_dihedral(x, mask):
    """A random quarter turn, then an up-down flip with probability 0.5, where mask is True."""
    if mask is None or not bool(mask.any()):
        return x
    B, dev = x.shape[0], x.device
    k = torch.randint(0, 4, (B,), device=dev)
    flip = torch.rand(B, device=dev) < 0.5
    out = x.clone()
    for r in range(4):
        sel = mask & (k == r)
        if sel.any():
            out[sel] = torch.rot90(x[sel], r, dims=(2, 3))
    sel = mask & flip
    if sel.any():
        out[sel] = out[sel].flip(2)
    return out


def hue_shift(x, shift):
    """Turn the hue by `shift` (a fraction of a full turn, per image) in YIQ space."""
    T = _YIQ.to(x.device)
    yiq = torch.einsum("ij,bjhw->bihw", T, x)
    a = (shift * 2 * math.pi).view(-1, 1, 1)
    c, s = torch.cos(a), torch.sin(a)
    i = yiq[:, 1] * c - yiq[:, 2] * s
    q = yiq[:, 1] * s + yiq[:, 2] * c
    yiq = torch.stack([yiq[:, 0], i, q], 1)
    return torch.einsum("ij,bjhw->bihw", torch.linalg.inv(T), yiq)


def color_jitter(x, p, b, c, s, h):
    """With probability p: brightness, contrast, saturation and hue jitter of strength b, c, s, h."""
    B, dev = x.shape[0], x.device
    apply = (torch.rand(B, 1, 1, 1, device=dev) < p).to(x.dtype)
    col = lambda m: m.view(B, 1, 1, 1) if torch.is_tensor(m) else m  # noqa: E731
    factor = lambda m: 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * col(m)  # noqa: E731
    y = (x * factor(b)).clamp(0, 1)
    m = gray(y).mean((2, 3), keepdim=True)
    y = ((y - m) * factor(c) + m).clamp(0, 1)
    g = gray(y)
    y = ((y - g) * factor(s) + g).clamp(0, 1)
    y = hue_shift(y, (torch.rand(B, device=dev) * 2 - 1) * h).clamp(0, 1)
    return apply * y + (1 - apply) * x


def random_grayscale(x, p):
    m = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) < p).to(x.dtype)
    return m * gray(x).expand_as(x) + (1 - m) * x


def gaussian_blur(x, p, sigma, k):
    """With probability p: Gaussian blur with kernel size k and sigma drawn from the range `sigma`."""
    B, C, H, W = x.shape
    apply = torch.rand(B, device=x.device) < p
    if p <= 0 or not bool(apply.any()):
        return x
    sig = uniform(B, *sigma, x.device)
    r = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    ker = torch.exp(-(r[None] ** 2) / (2 * sig[:, None] ** 2))
    ker = (ker / ker.sum(1, keepdim=True)).repeat_interleave(C, 0)
    y = x.reshape(1, B * C, H, W)
    y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode="reflect"), ker.view(B * C, 1, 1, k), groups=B * C)
    y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), ker.view(B * C, 1, k, 1), groups=B * C)
    return torch.where(apply.view(B, 1, 1, 1), y.view(B, C, H, W), x)


def solarize(x, p):
    """With probability p: invert the pixels >= 0.5."""
    m = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < p
    return torch.where(m & (x >= 0.5), 1 - x, x)


class MultiCropAug:
    """2 global views (96 px) and 6 local views (48 px) of every image. domain=True: settings per image from
    DOMAIN_AUG and the image's cluster; domain=False: DOMAIN_AUG[0] for every image."""

    def __init__(self, domain, device="cuda"):
        self.tab = None
        if domain:
            t = lambda key, i: torch.tensor([c[key][i] for c in DOMAIN_AUG], dtype=torch.float32,  # noqa: E731
                                            device=device)
            self.tab = dict(gscale=(t("gscale", 0), t("gscale", 1)), lscale=(t("lscale", 0), t("lscale", 1)),
                            jitter=[t("jitter", i) for i in range(4)],
                            shift=torch.tensor([c["shift"] for c in DOMAIN_AUG], dtype=torch.float32, device=device),
                            dihedral=torch.tensor([c["dihedral"] for c in DOMAIN_AUG], dtype=torch.bool,
                                                  device=device),
                            rot=torch.tensor([c["rot"] for c in DOMAIN_AUG], dtype=torch.bool, device=device))

    def view(self, x, size, scale, jitter, shift, dihedral, rot, blur_p, solarize_p):
        angle = None
        if rot is not None:  # a random angle where rot is set, 0 elsewhere
            angle = torch.rand(x.shape[0], device=x.device) * (2 * math.pi) * rot
        v = random_resized_crop(x, size, scale, shift, angle)
        v = random_dihedral(v, dihedral)
        v = color_jitter(v, 0.8, *jitter)
        v = random_grayscale(v, 0.2)
        f = size / 96
        v = gaussian_blur(v, blur_p, (0.1 * f, 2.0 * f), 9 if size >= 80 else 5)
        v = solarize(v, solarize_p)
        return normalize(v)

    def __call__(self, x, dom=None):
        """x: float images [B, 3, 96, 96]; dom: their clusters [B]. Returns the global views and the local views."""
        if self.tab is None:
            p = DOMAIN_AUG[0]
            gscale, lscale, jitter, shift = p["gscale"], p["lscale"], p["jitter"], p["shift"]
            dihedral = rot = None  # no turns or flips, and no random draws for them
        else:
            t = self.tab
            gscale, lscale = tuple(s[dom] for s in t["gscale"]), tuple(s[dom] for s in t["lscale"])
            jitter, shift = [j[dom] for j in t["jitter"]], t["shift"][dom]
            dihedral, rot = t["dihedral"][dom], t["rot"][dom]
        g = [self.view(x, 96, gscale, jitter, shift, dihedral, rot, 1.0, 0.0),
             self.view(x, 96, gscale, jitter, shift, dihedral, rot, 0.1, 0.2)]
        loc = [self.view(x, 48, lscale, jitter, shift, dihedral, rot, 0.5, 0.0) for _ in range(6)]
        return g, loc
