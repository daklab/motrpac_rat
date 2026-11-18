"""Permutation null for model training effects (partial VAE or tMCFA): training-group labels are permuted among animals within sex
(sex and the multi-view structure preserved), the model refit, and per view the sum of squared training effects
through each block type recorded. Compared with the observed fit (effect_partition.tsv of 03_fit_motrpac.py).
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.data import design_matrix, load_processed
from tmcfa.metrics import contrast_matrix
from tmcfa.model_em import TMCFA
from tmcfa.pvae import fit_pvae

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n_perm", type=int, default=20)
ap.add_argument("--model", default="pvae", choices=["pvae", "tmcfa"])
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--out", default="results/fit_pvae/permutation_null.tsv")
args = ap.parse_args()

d = load_processed(args.root)
if "SPLICE" in d.ome:  # depth-aware encoder precision of intron usage ratios, as in 03_fit_motrpac.py
    from tmcfa.splice import add_splice_depth
    d = add_splice_depth(d, args.root)
rats = d.extra["rats"]
C, cnames = contrast_matrix(d.covariate_names)
Ct = torch.tensor(C, dtype=torch.float32 if args.model == "pvae" else torch.float64, device="cuda")
coef = list(range(d.X.shape[1]))
rows = pd.read_csv(args.out, sep="\t").to_dict("records") if os.path.exists(args.out) else []
start = max([r["perm"] for r in rows], default=-1) + 1
for b in range(start, args.n_perm):
    rng = np.random.default_rng(b)
    r = rats.copy()
    for sex, idx in r.groupby("sex").groups.items():
        r.loc[idx, "group"] = rng.permutation(r.loc[idx, "group"].values)
    d.X = torch.tensor(design_matrix(r).values, dtype=torch.float32)
    if args.model == "pvae":
        m = fit_pvae(d, n_steps=args.steps, seed=0, k_shared=10, k_ome=5, k_tissue=5, k_view=5, pool="ppca")
    else:
        m = TMCFA(10, 5, 5, 5, seed=0).fit(d, n_iter=500)
    be = m.block_effects(coef)
    for v in range(d.V):
        row = dict(perm=b, view=d.view_names[v])
        for t in "SOTV":
            row[t] = ((be[t][v] @ Ct) ** 2).sum().item() / d.p[v]
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)
    print("perm", b, flush=True)
    del m
    torch.cuda.empty_cache()
