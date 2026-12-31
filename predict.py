"""Predict a new sample from a STAR file and its cancer type."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

from data import CANCERS, FOLDS, SEEDS, WEIGHTS, expression, panel
from features import standard
from model import load_checkpoint, precision, seed_all


@torch.inference_mode()
def predict(net, norm, x, c, batch_size=32):
    if batch_size < 1 or not len(x) or len(x) != len(c):
        raise ValueError("Invalid batch or row count.")
    net.eval()
    device = next(net.parameters()).device
    rows = []
    for left in range(0, len(x), batch_size):
        sl = slice(left, left + batch_size)
        z = standard(x[sl], c[sl], norm)
        inp = torch.as_tensor(z, dtype=torch.float16, device=device).float()
        ca = torch.as_tensor(c[sl], dtype=torch.long, device=device)
        with precision(inp, True):
            prediction = net(inp, ca)
        rows.append(prediction.float().cpu().numpy())
    pred = np.concatenate(rows, axis=0)
    if pred.shape != (len(x), 1514) or not np.isfinite(pred).all():
        raise ValueError("Invalid model output.")
    return pred


def run_fold(x, c, fold, seed, device, weights=WEIGHTS):
    seed_all(seed, device)
    path = weights / f"fold{fold}_{seed}.npz"
    net, norm = load_checkpoint(path, fold, seed, device)
    return predict(net, norm, x, c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rna", required=True, type=Path, help="One uncompressed GDC STAR counts TSV")
    parser.add_argument("--cancer", required=True, type=str.upper, choices=CANCERS)
    parser.add_argument("--output", required=True, type=Path, help="New tab-separated prediction file")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path.")
    real, chrom, genes, _ = panel()
    x = expression(args.rna.read_bytes(), genes, real)[None]
    c = np.array([CANCERS.index(args.cancer)], dtype=np.int64)
    # Use the ensemble only for new participants.
    means = []
    for seed in SEEDS:
        rows = [run_fold(x, c, f, seed, args.device) for f in FOLDS]
        means.append(np.mean(rows, axis=0, dtype=np.float64).astype("f4"))
    pred = np.mean(means, axis=0, dtype=np.float64).astype("f4")[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        print("bin", "chromosome", "predicted_log2_ratio", sep="\t", file=stream)
        for i, (k, value) in enumerate(zip(chrom, pred), 1):
            print(i, "X" if k == 23 else k, float(value), sep="\t", file=stream)


if __name__ == "__main__":
    main()
