"""SPOT-CNA statistical inputs. All fits take the current training partition only.

There is no gradient through these estimates. Dose, offset and site frequency use
3-way cross-fitting; reliability uses another 3-way split inside each fitting set.
Full-training tables are used for new RNA and saved with the neural parameters.
"""
import numpy as np


def stats(x, c, real):
    """Cancer-specific location and scale shrunk toward pan-cancer estimates."""
    mu = x.mean(0, dtype="d")
    m2 = np.square(x).mean(0, dtype="d")
    means, scales = [], []
    for k in range(32):
        a = x[c == k]
        m = (a.sum(0, dtype="d") + 8 * mu) / (len(a) + 8)
        q = (np.square(a).sum(0, dtype="d") + 8 * m2) / (len(a) + 8)
        means.append(m)
        scales.append(np.sqrt(np.maximum(q - m * m, 0) + 0.16))
    return np.asarray(means, "f"), np.asarray(scales, "f"), real


def standard(x, c, norm):
    mean, sd, real = norm
    z = np.empty_like(x)
    for start in range(0, len(x), 64):
        sl = slice(start, start + 64)
        z[sl] = np.clip((x[sl] - mean[c[sl]]) / sd[c[sl]], -5, 5) * real
    if not np.isfinite(z).all():
        raise ValueError("Non-finite RNA after standardization.")
    return z


def inner(c, require_all=True):
    """Patient rows must be unique before this cancer-stratified split."""
    split = np.full(len(c), -1)
    rng = np.random.default_rng(430026)
    for k in range(32):
        ix = rng.permutation(np.flatnonzero(c == k))
        if require_all and len(ix) < 3:
            raise ValueError(f"Cancer code {k} needs >=3 independent patients in a cold fit.")
        split[ix] = (np.arange(len(ix)) + k) % 3
    if (split < 0).any():
        raise ValueError("Cancer outside the 32 defined codes.")
    return [(np.flatnonzero(split != k), np.flatnonzero(split == k)) for k in range(3)]


def offset(y, c):
    average = np.nansum(y, 0) / np.isfinite(y).sum(0).clip(1)
    rows = []
    for k in range(32):
        a = y[c == k]
        rows.append((np.nansum(a, 0) + 8 * average) / (np.isfinite(a).sum(0) + 8))
    return np.array(rows, "f")


def solve_factor(z, c, y):
    """Fit 32 global RNA factors, partialling out local DNA when estimating loadings."""
    x = z.reshape(len(c), -1)
    gram = (x @ x.T).astype("d")
    eig, u = np.linalg.eigh(gram)
    s = eig[-32:].clip(1e-8) ** 0.5
    load = ((x.T @ u[:, -32:].astype("f")) / s**2 * np.sqrt(len(c))).astype("f")
    r = u[:, -32:] * np.sqrt(len(c))
    residual = np.nan_to_num(y - offset(y, c)[c])
    cross = r.T @ residual
    q = (r.T.astype("f") @ x).reshape(32, -1, 20).astype("d")
    proj = (residual[:, :, None] * z).sum(0)
    v = (residual**2).sum(0) + 0.1
    denom = len(c) + 20.0
    adj = q - cross[:, :, None] * (proj / v[:, None])[None]
    t = (adj * cross[:, :, None]).sum(0) / (denom * v - np.square(cross).sum(0))[:, None]
    adj = (adj + cross[:, :, None] * t) / denom
    return load, adj.astype("f")


def fit_project(x, c, y):
    """One regularized linear dosage projection per genomic bin."""
    mu = offset(y, c)
    w = np.empty((y.shape[1], x.shape[-1]), "f")
    residual = y - mu[c]
    for left in range(0, len(w), 32):
        sl = slice(left, left + 32)
        valid = np.isfinite(residual[:, sl])
        a = (x[:, sl] * valid[:, :, None]).transpose(1, 0, 2).astype("d")
        gram = a.transpose(0, 2, 1) @ a
        cross = a.transpose(0, 2, 1) @ np.nan_to_num(residual[:, sl].T[..., None])
        strength = 0.05 * np.diagonal(gram, axis1=1, axis2=2) + 4.0
        lhs = gram + np.eye(gram.shape[1]) * strength[:, None, :]
        w[sl] = np.linalg.solve(lhs, cross)[:, :, 0]
    return mu, w


def fit_correct(z, c, y):
    load, adj = solve_factor(z, c, y)
    removed = ((z.reshape(len(z), -1) @ load) @ adj.reshape(len(adj), -1)).reshape(z.shape)
    mu, w = fit_project(z - removed, c, y)
    return mu, w, load, (adj * w).sum(-1)


def frequency(y, c, chrom):
    """Smoothed signed isolation frequencies; use only complete intrachromosomal triplets."""
    t = (y > 0.25).astype("i1") - (y < -0.20).astype("i1")
    good = np.isfinite(y)
    use = np.zeros_like(good)
    use[:, 1:-1] = (good[:, :-2] & good[:, 1:-1] & good[:, 2:]
                    & (chrom[:-2] == chrom[1:-1]) & (chrom[2:] == chrom[1:-1]))
    iso = use & (np.roll(t, 1, 1) == 0) & (np.roll(t, -1, 1) == 0)
    truth = np.stack([iso & (t == -1), iso & (t == 1)], 2)
    rate = (truth.sum(0) + 0.5) / (use.sum(0)[:, None] + 500.0)
    result = []
    for k in range(32):
        take = c == k
        a = (truth[take].sum(0) + 40 * rate) / (use[take].sum(0)[:, None] + 40)
        result.append(np.log(a / 0.001).clip(-4.0, 6.0) * 0.5)
    return np.asarray(result, "f")


def empirical(y, mu, p):
    valid = np.isfinite(y)
    res = np.where(valid, y - mu, 0.0)
    p = np.where(valid, p, 0.0)
    n = valid.sum(0)
    sy, sx, cov = (res**2).sum(0), (p.astype("d")**2).sum(0), (res * p).sum(0)
    slope = (cov + 20 * 0.04 * 0.695) / (sy + 20 * 0.04)
    noise = np.sqrt(((sx - cov**2 / (sy + 1e-6)).clip(min=0) + 20 * 0.01) / (n + 20))
    return np.stack([(slope - 0.695) * 3, (noise - 0.1) * 20], 1).clip(-3, 3)


def mapstats(y, c, mu, p):
    """Within-cancer deviations in responsiveness and noise, with shrinkage."""
    valid = np.isfinite(y)
    a, p = np.where(valid, y - mu, 0.0), np.where(valid, p, 0.0)
    n = valid.sum(0)
    xx, xy, yy = (a**2).sum(0), (a * p).sum(0), (p**2).sum(0)
    X = (xx + 20 * 0.04) / (n + 20)
    Y = (xy + 20 * 0.04 * 0.695) / (n + 20)
    P = (yy + 20 * (0.01 + 0.04 * 0.695**2)) / (n + 20)
    global_b = Y / X
    global_s = np.sqrt((P - Y**2 / X).clip(min=1e-6))
    out = []
    for k in range(32):
        ix = c == k
        u, w = a[ix], p[ix]
        x = (u**2).sum(0) + 40 * X
        z = (u * w).sum(0) + 40 * Y
        r = (w**2).sum(0) + 40 * P
        b = z / x
        s = np.sqrt(((r - z**2 / x) / (valid[ix].sum(0) + 40)).clip(min=1e-6))
        out.append(np.stack([b - global_b, s - global_s], -1))
    return np.array(out, "f")


def combine(y, c, mu, p):
    baseline = empirical(y, mu, p)
    delta = mapstats(y, c, mu, p)
    return (baseline[None, :, :] + delta * np.array([3.0, 20.0])).clip(-3, 3).astype("f")


def held_projection(x, c, y, real, train, hold):
    st = stats(x[train], c[train], real)
    z = standard(x[train], c[train], st)
    mu, beta, load, d = fit_correct(z, c[train], y[train])
    u = standard(x[hold], c[hold], st)
    return mu[c[hold]], (u * beta).sum(2) - (u.reshape(len(hold), -1) @ load) @ d


def nested(x, c, y, real):
    # Historical nested arrays use the DNA dtype. This matters for exact replay.
    signal, mu = np.empty_like(y), np.empty_like(y)
    for train, hold in inner(c, require_all=False):
        mu[hold], signal[hold] = held_projection(x, c, y, real, train, hold)
    return combine(y, c, mu, signal)


def fit_tables(x, c, y, real, chrom):
    """Fit features using only supplied training patients. No precomputed predictions."""
    groups = inner(c)
    norm = stats(x, c, real)
    z = standard(x, c, norm)
    held0, held1 = np.empty_like(y, "f"), np.empty_like(y, "f")
    freq, resp = np.empty((*y.shape, 2), "f"), np.empty((*y.shape, 2), "f")
    for train, hold in groups:
        held0[hold], held1[hold] = held_projection(x, c, y, real, train, hold)
        freq[hold] = frequency(y[train], c[train], chrom)[c[hold]]
        resp[hold] = nested(x[train], c[train], y[train], real)[c[hold]]
    mu, beta, load, project = fit_correct(z, c, y)
    tables = dict(held0=held0, held1=held1, heldfreq=freq, heldresp=resp, mu=mu,
                  beta=beta, loadings=load, project=project, risk=frequency(y, c, chrom),
                  resp=combine(y, c, held0, held1))
    if not all(np.isfinite(a).all() for a in tables.values()):
        raise ValueError("Non-finite training statistic.")
    return norm, z, tables
