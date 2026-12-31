"""Cold fit of the released SPOT-CNA, including all statistical tables, from training rows only."""
import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import time
import numpy as np
import torch

from data import FIT, FOLDS, SEEDS, WEIGHTS, array, layout, panel
from features import fit_tables
from model import SpotCNA, precision, seed_all, save_checkpoint, load_checkpoint
from objectives import balance, joint_loss, targets


def fit(x, c, y, seed):
    """For reproducibility the cold training path follows the original CUDA implementation."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Cold training requires CUDA with bfloat16 support. CPU inference is supported.")
    if not np.isfinite(x).all():
        raise ValueError("Cold training requires finite panel RNA.")
    start = time.monotonic()
    seed_all(seed, "cuda")
    real, chrom, _, _ = panel()
    print(f"Building cross-fitted channels on {len(x)} patients.", flush=True)
    norm, z, tab = fit_tables(x, c, y, real, chrom)
    scale = balance(torch.from_numpy(tab["held0"]) + torch.from_numpy(tab["held1"]), y)
    net = SpotCNA(real, chrom, tab, scale).cuda()
    extra = {key: torch.as_tensor(np.ascontiguousarray(a), device="cuda")
             for key, a in targets(y, chrom).items()}
    labels = torch.as_tensor(np.ascontiguousarray(y), device="cuda", dtype=torch.float32)
    cancer = torch.as_tensor(np.ascontiguousarray(c), device="cuda", dtype=torch.long)
    z = torch.as_tensor(z, device="cuda", dtype=torch.float16)
    n, batch, epochs = len(z), 64, 36
    print(f"Channels ready. Brier scale {scale:.9f}.", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, epochs=epochs, steps_per_epoch=(n + 63) // 64,
        pct_start=0.1, div_factor=8.0, final_div_factor=20.0)
    schedule_rng = torch.Generator(device="cuda").manual_seed(seed + 600)
    for epoch in range(1, epochs + 1):
        net.train()
        errors = []
        for ids in torch.randperm(n, device="cuda", generator=schedule_rng).split(batch):
            opt.zero_grad(set_to_none=True)
            with precision(z, True):
                pred = net(z[ids].float(), cancer[ids], ids)
            target = {k: v[ids] for k, v in extra.items()}
            loss = joint_loss(pred, labels[ids], target, scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            errors.append(loss.detach())
        value = float(torch.stack(errors).mean())
        if not np.isfinite(value):
            raise FloatingPointError(f"Invalid loss at epoch {epoch}")
        print(f"Epoch {epoch:02d}  loss {value:.9f}  elapsed {time.monotonic()-start:.1f}s", flush=True)
    return net.drop_training_rows(), norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=FOLDS, help="Run one fold only")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Run one seed only")
    args = parser.parse_args()
    if not FIT.is_dir():
        parser.error("Prepare the reference data with data.py first.")
    cancer, _, orders = layout()
    rna, dna = array("rna.npy"), array("dna.npy")
    WEIGHTS.mkdir(exist_ok=True)
    folds = FOLDS if args.fold is None else (args.fold,)
    seeds = SEEDS if args.seed is None else (args.seed,)
    for fold in folds:
        # The original training order affects both cross-fitting and batches.
        idx = orders[fold]
        for seed in seeds:
            path = WEIGHTS / f"fold{fold}_{seed}.npz"
            if path.exists():
                load_checkpoint(path, fold, seed, "cpu")
                print(f"Already complete: {path.name}")
                continue
            print(f"Fold {fold}, seed {seed}", flush=True)
            net, norm = fit(rna[idx], cancer[idx], dna[idx], seed)
            save_checkpoint(path, net, norm, fold, seed)
            del net, norm


if __name__ == "__main__":
    main()
