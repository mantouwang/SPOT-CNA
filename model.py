"""The SPOT-CNA neural network, with feature tables stored as buffers.

Forward takes standardized panel RNA and cancer codes. During a cold fit only,
row indices select the training rows' out-of-fold statistics. Inference needs
neither those rows nor measured DNA. Tensor names match the original checkpoint.
"""
from contextlib import nullcontext
import os
import random

import numpy as np
import torch
from torch import nn

from data import PANEL_HASH, panel


def precision(tensor, enabled):
    if tensor.is_cuda:
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)
    if tensor.device.type == "cpu":
        # Use the same autocast boundaries as CUDA. Different reduction kernels
        # can still change the last bits and occasionally a threshold decision.
        return torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled)
    return nullcontext()


def neighbor(chrom, step):
    centers = np.arange(len(chrom), dtype=np.int32)
    shifted = np.clip(centers + step, 0, len(chrom) - 1)
    return torch.from_numpy(np.where(chrom[centers] == chrom[shifted], shifted, centers))


def membership(chrom, radius):
    centers = np.arange(len(chrom), dtype=np.int32)
    nearby = centers[:, None] + np.arange(-radius, radius + 1, dtype=np.int32)
    index = nearby.clip(0, len(chrom) - 1)
    valid = (chrom[index] == chrom[:, None]) & (nearby == index)
    return torch.from_numpy(index), torch.from_numpy(valid)


class Block(nn.Module):
    """Dilated three-tap residual block. Cross-chromosome taps use the center."""

    def __init__(self, chrom, dilation, width=32):
        super().__init__()
        self.register_buffer("lo", neighbor(chrom, -dilation))
        self.register_buffer("hi", neighbor(chrom, dilation))
        self.conv = nn.Linear(3 * width, width)
        self.local = nn.Sequential(nn.SiLU(), nn.Linear(width, width))

    def forward(self, h):
        taps = torch.cat((h.index_select(1, self.lo), h, h.index_select(1, self.hi)), 2)
        return h + self.local(self.conv(taps)) * 0.5


class Stack(nn.Module):
    def __init__(self, chrom):
        super().__init__()
        self.inp = nn.Linear(10, 32)
        self.body = nn.Sequential(*(Block(chrom, d) for d in (1, 2, 4, 8, 16)))
        self.last = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))


class SpotCNA(nn.Module):
    """SPOT-CNA with one continuous output and the published tensor layout."""

    table_names = ("mu", "beta", "loadings", "project", "risk", "resp")
    train_names = ("held0", "held1", "heldfreq", "heldresp")

    def __init__(self, real, chrom, tables, brier_scale):
        super().__init__()
        self.register_buffer("valid", torch.as_tensor(real, dtype=torch.bool))
        self.slot = nn.Parameter(torch.zeros(real.shape))
        self.types = nn.Embedding(32, 4)
        self.net = Stack(chrom)
        for name in self.table_names:
            self.register_buffer(name, torch.as_tensor(tables[name]))
        for name in self.train_names:
            data = torch.as_tensor(tables[name]) if name in tables else None
            self.register_buffer(name, data, persistent=False)
        self.scale = float(brier_scale)
        self.linmu = nn.Parameter(torch.zeros(32))
        self.info = nn.Parameter(torch.zeros(2, 32))
        self.hint = nn.Parameter(torch.zeros(3, 32))
        # Structural buffers preserve the exact serialized window geometry.
        for r in (1, 3, 7):
            idx, mask = membership(chrom, r)
            self.register_buffer("index" + str(r), idx)
            self.register_buffer("mask" + str(r), mask)
        self.pair = nn.Sequential(nn.Linear(7, 12), nn.SiLU(), nn.Linear(12, 1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)
        self.register_buffer("distance", torch.arange(-7, 8, dtype=torch.float).abs() / 7)
        self.predict = nn.Sequential(nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 64))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)
        if sum(p.numel() for p in self.parameters()) != 55566:
            raise RuntimeError("Parameter count mismatch.")

    def drop_training_rows(self):
        for name in self.train_names:
            setattr(self, name, None)
        return self.eval()

    def product(self, x, c, ids):
        if self.training:
            if ids is None or self.held0 is None:
                raise ValueError("A cold fit requires row indices and cross-fitted channels.")
            off, dose = self.held0[ids], self.held1[ids]
            risk, quality = self.heldfreq[ids], self.heldresp[ids]
        else:
            if ids is not None:
                raise ValueError("Do not supply fitting row indices for deployment.")
            off = self.mu[c]
            dose = (x * self.beta).sum(-1)
            with precision(x, False):
                dose = dose - (x.flatten(1) @ self.loadings) @ self.project
            risk, quality = self.risk[c], self.resp[c]

        # A trainable gene-weighted representation plus a sample-wide reference.
        w = self.slot.masked_fill(~self.valid, -1e4).softmax(-1)
        avg = (x * w).sum(-1)
        raw = x.sum(-1) / self.valid.sum(-1)
        second = (x.square() * w).sum(-1)
        global_mean = raw.mean(1, keepdim=True).expand_as(raw)
        evidence = torch.stack([avg, 3.0 * dose, second, global_mean], -1)
        kind = self.types(c)[:, None, :].expand(-1, len(w), -1)
        channels = torch.cat([evidence, kind], 2)
        return off, dose, torch.cat([channels, risk], 2), quality

    def windows(self, dose, off, quality):
        """Local RNA evidence, compatibility weights and 3/7/15-bin pooling."""
        b = (quality[:, :, 0] / 3.0 + 0.695).clamp(0.2, 1.0)
        noise = (quality[:, :, 1] / 20.0 + 0.1).clamp(0.06, 0.3)
        signal = off + dose / b
        w = (b / noise).square()
        idx = self.index7
        adjacent = signal[:, idx]
        u = quality.expand(len(signal), -1, -1)
        delta = ((adjacent - signal.unsqueeze(2)) / 0.2).clamp(-4.0, 4.0)
        features = torch.stack([
            self.distance.expand_as(delta),
            u[:, :, 0, None].expand_as(delta), u[:, :, 1, None].expand_as(delta),
            u[:, :, 0][:, idx], u[:, :, 1][:, idx], delta.abs(), delta.square() * 0.5,
        ], -1)
        with precision(dose, True):
            gamma = self.pair(features).squeeze(-1).float()
        weights = (w[:, idx] * self.mask7) * torch.exp(2.0 * torch.tanh(gamma))
        numerator = adjacent * weights
        design = []
        for radius in (1, 3, 7):
            section = slice(7 - radius, 8 + radius)
            total = numerator[:, :, section].sum(-1)
            denominator = weights[:, :, section].sum(-1).clamp_min(0.0001)
            design.append(total / denominator)
        return torch.stack(design, -1)

    def forward(self, x, c, ids=None):
        """Return one continuous log2-ratio track per sample, shape [B,1514]."""
        off, dose, a, u = self.product(x, c, ids)
        h = self.net.inp(a)
        h = h + (3.0 * off[:, :, None] * self.linmu).to(h.dtype) + (u @ self.info).to(h.dtype)
        with precision(x, False):
            pooled = self.windows(dose, off, u)
        h = self.net.body(h + (pooled * 3.0 @ self.hint).to(h.dtype))

        # Keep the checkpoint's 64-wide projections. Only the 32 mean inputs
        # and the first 32 outputs are active in this parameterization.
        mean = h.float().mean(1)
        context = torch.cat((mean, torch.zeros_like(mean)), dim=1)
        gain = self.predict(context)[:, :32]
        h = h * (1.0 + gain[:, None, :].tanh())
        return off + self.net.last(h).squeeze(-1).float()


def seed_all(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if torch.device(device).type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def save_checkpoint(path, net, norm, fold, seed):
    """Store one trained fold without its per-row statistics or optimizer state."""
    state = {f"net.{k}": t.detach().cpu().numpy() for k, t in net.state_dict().items()}
    if any(k.startswith("net.held") for k in state):
        raise RuntimeError("Training-only buffers must not be saved.")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **state, center=norm[0], scale=norm[1], fold=fold,
                            seed=seed, brier_scale=net.scale, panel_sha256=PANEL_HASH)
    tmp.replace(path)


def load_checkpoint(path, fold, seed, device):
    real, chrom, _, _ = panel()
    with np.load(path, allow_pickle=False) as src:
        if (src["panel_sha256"].item(), int(src["fold"]), int(src["seed"])) != (PANEL_HASH, fold, seed):
            raise ValueError(f"Incorrect panel, fold or seed in {path}")
        state = {k[4:]: torch.from_numpy(src[k]) for k in src.files if k.startswith("net.")}
        center, scale = src["center"], src["scale"]
        multiplier = float(src["brier_scale"])
    if (center.shape != (32, 1514, 20) or scale.shape != center.shape
            or not np.isfinite(center).all() or not np.isfinite(scale).all()
            or (scale <= 0).any() or not np.isfinite(multiplier) or multiplier <= 0):
        raise ValueError("Invalid checkpoint statistics.")
    tables = {k: state[k] for k in SpotCNA.table_names}
    net = SpotCNA(real, chrom, tables, multiplier)
    for k, v in net.named_buffers():
        if k not in tables and not torch.equal(state[k], v):
            raise ValueError("Wrong panel geometry.")
    if any(not torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Non-finite model state.")
    net.load_state_dict(state, strict=True)
    return net.to(device).eval(), (center, scale, real)
