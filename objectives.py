"""Original SPOT-CNA objectives. All terms supervise one continuous track."""
import numpy as np
import torch


def targets(y, chrom):
    good = np.isfinite(y)
    use = (good[:, :-2] & good[:, 1:-1] & good[:, 2:]
           & (chrom[:-2] == chrom[1:-1]) & (chrom[2:] == chrom[1:-1]))
    calls = (y > 0.25).astype("i1") - (y < -0.20).astype("i1")
    sign = (use & (calls[:, :-2] == 0) & (calls[:, 2:] == 0)).astype("i1") * calls[:, 1:-1]
    return dict(valid=use, sign=sign)


def regression(pred, y):
    valid = y.isfinite()
    error = torch.where(valid, pred.float() - y.nan_to_num(), 0)
    return (error.square().sum() + 0.075 * error.abs().sum()) / valid.sum() * 80.0


def shape(p, extra):
    """Soft signed isolated F1, including both flanks and all valid triplets."""
    lo, hi = ((-0.20 - p) / 0.012).sigmoid(), ((p - 0.25) / 0.012).sigmoid()
    neutral = 1.0 - lo - hi
    flank = (neutral[:, :-2] * neutral[:, 2:]) * extra["valid"]
    conf = torch.stack([lo[:, 1:-1], hi[:, 1:-1]], 2) * flank[:, :, None]
    t = extra["sign"]
    target = torch.stack([t == -1, t == 1], 2)
    soft_hits = (conf * target).sum()
    return 1.0 - 2.0 * soft_hits / (conf.sum() + target.sum()).clamp_min(1.0)


def signed_margin(p):
    neutral = torch.minimum(0.25 - p, 0.20 + p)
    center = torch.stack([-0.20 - p[:, 1:-1], p[:, 1:-1] - 0.25], -1)
    flank = torch.logaddexp(-neutral[:, :-2] / 0.025, -neutral[:, 2:] / 0.025)
    return -0.025 * torch.logaddexp(-center / 0.025, flank.unsqueeze(-1))


def list_loss(p, extra):
    """Within-sample log likelihood over signed candidate bins."""
    score = signed_margin(p) / 0.032
    good = extra["valid"].unsqueeze(-1)
    t = extra["sign"]
    pos = torch.stack([t == -1, t == 1], 2)
    n = pos.sum((1, 2))
    log_prob = score.masked_fill(~good, -1e4).flatten(1).log_softmax(-1).view_as(score)
    return -((log_prob * pos).sum((1, 2)) / n.clamp_min(1)).sum() / (n > 0).sum().clamp_min(1)


def brier(p, y):
    valid = y.isfinite()
    a = ((-0.2 - p) / 0.02).sigmoid() - (y < -0.2).float()
    b = ((p - 0.25) / 0.02).sigmoid() - (y > 0.25).float()
    return ((a.square() + b.square()) * valid).sum() / valid.sum().clamp_min(1)


def balance(oof, y):
    """Estimate the fixed Brier multiplier using training-only cross-fitted scores."""
    z = torch.as_tensor(oof).detach().cpu()
    u = torch.as_tensor(y, dtype=torch.float32)
    ids = np.random.default_rng(441109).permutation(len(z))[:512]
    ratios = []
    with torch.enable_grad():
        for start in range(0, len(ids), 64):
            subset = ids[start:start + 64]
            if len(subset) < 16:
                continue
            p = z[subset].clone().requires_grad_()
            g = torch.autograd.grad(regression(p, u[subset]), p)[0].norm()
            h = torch.autograd.grad(brier(p, u[subset]), p)[0].norm()
            if h > 1e-8:
                ratios.append(float(g / h))
    if not ratios or not np.isfinite(ratios).all():
        raise ValueError("Cannot estimate a training-only Brier weight.")
    return float(np.median(ratios))


def joint_loss(pred, y, extra, scale):
    """Regression, Shape, List and Brier with the released coefficients."""
    p = pred.float()
    # Match the source graph construction order. In mixed precision, changing
    # the backward accumulation order can alter later optimization steps.
    base = regression(p, y)
    calibration = scale * brier(p, y)
    return base + 0.65 * shape(p, extra) + 0.1 * list_loss(p, extra) + calibration
