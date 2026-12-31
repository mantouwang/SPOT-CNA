"""Evaluate the two sets of held-out TCGA predictions on the ordinary SNP6 domain."""
import argparse
import csv
import os
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

from data import FIT, FOLDS, SEEDS, WEIGHTS, array, layout, panel
from predict import run_fold


def states(values):
    return (values > .25).astype("i1") - (values < -.20).astype("i1")


def triples(y, chrom):
    v = np.isfinite(y)
    keep = np.zeros_like(v)
    keep[:, 1:-1] = (v[:, :-2] & v[:, 1:-1] & v[:, 2:] &
                     (chrom[:-2] == chrom[1:-1]) & (chrom[2:] == chrom[1:-1]))
    return keep


def isolated(calls, eligible):
    keep = eligible & (np.roll(calls, 1, 1) == 0) & (np.roll(calls, -1, 1) == 0)
    return np.where(keep, calls, 0)


def ranking(pred):
    p = pred.astype("f8")
    gain, loss = p - .25, -.20 - p
    margin = np.maximum(gain, loss)
    direction = np.where(gain >= loss, 1, -1).astype("i1")
    score = np.minimum(margin, -np.maximum(np.roll(margin, 1, 1), np.roll(margin, -1, 1)))
    return score, direction


def precision_at_five(score, direction, eligible, truth):
    if np.any(eligible.sum(1) < 5):
        raise ValueError("The reference endpoint requires five eligible centres per patient.")
    indices = np.argsort(-np.where(eligible, score, -np.inf), axis=1, kind="stable")[:, :5]
    return float(np.mean(np.take_along_axis(direction, indices, 1) ==
                         np.take_along_axis(truth, indices, 1)))


def f1(hits, observed, called):
    den = np.count_nonzero(observed) + np.count_nonzero(called)
    if not den:
        raise ValueError("F1 is undefined for this reference.")
    return 2 * np.count_nonzero(hits) / den


def score_seed(y, pred, chrom):
    if y.shape != pred.shape or not np.isfinite(pred).all() or np.isinf(y).any():
        raise ValueError("Invalid aligned data.")
    if (y.ndim != 2 or chrom.shape != (y.shape[1],)
            or not np.isfinite(y).any()):
        raise ValueError("Wrong panel or patient layout.")
    valid = np.isfinite(y)
    t, c = states(y), states(pred)
    eligible = triples(y, chrom)
    true_iso, pred_iso = isolated(t, eligible), isolated(c, eligible)
    score, direction = ranking(pred)
    event = [f1(valid & (c == side) & (t == side), valid & (t == side), valid & (c == side))
             for side in (-1, 1)]
    return {
        "MAE": float(np.nansum(np.abs(y - pred), axis=1).sum() / valid.sum()),
        "F1": sum(event) / 2,
        "P5": precision_at_five(score, direction, eligible, true_iso),
        "strictF1": f1((true_iso != 0) & (true_iso == pred_iso), true_iso, pred_iso),
        "fp": int(np.count_nonzero(valid & (t == 0) & (c != 0))) / len(y),
    }


def held_out(device, fit_dir=FIT, weights=WEIGHTS):
    """Build all out-of-fold scores without reading DNA or applying a label mask."""
    cancer, fold, _ = layout(fit_dir)
    rna = array("rna.npy", fit_dir)
    tracks = {}
    for seed in SEEDS:
        out = np.full(rna.shape[:2], np.nan, dtype="f4")
        for f in FOLDS:
            ix = np.flatnonzero(fold == f)
            out[ix] = run_fold(rna[ix], cancer[ix], f, seed, device, weights)
        if not np.isfinite(out).all():
            raise ValueError("Missing held-out predictions.")
        tracks[seed] = out
    return tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    tracks = held_out(args.device)
    _, chrom, _, _ = panel()
    y = array("dna.npy")
    rows = [score_seed(y, tracks[s], chrom) for s in SEEDS]
    mean = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
    output = csv.DictWriter(sys.stdout, fieldnames=["seed", *mean.keys()], lineterminator="\n")
    output.writeheader()
    for seed, row in zip((*SEEDS, "mean"), [*rows, mean]):
        output.writerow(dict(seed=seed, **row))


if __name__ == "__main__":
    main()
