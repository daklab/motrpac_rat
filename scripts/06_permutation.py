"""Permutation null for tMCFA training effects: training-group labels are permuted among animals within sex
(sex and the multi-view structure preserved), the model refit, and per view the sum of squared training effects
through each block type recorded. Compared with the observed fit (results/fit/effect_partition.tsv).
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

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n_perm", type=int, default=50)
ap.add_argument("--out", default="results/fit/permutation_null.tsv")
args = ap.parse_args()

d = load_processed("data/processed")
rats = d.extra["rats"]
C, cnames = contrast_matrix(d.covariate_names)
Ct = torch.tensor(C, dtype=torch.float64, device="cuda")
coef = list(range(d.X.shape[1]))
rows = pd.read_csv(args.out, sep="\t").to_dict("records") if os.path.exists(args.out) else []
start = max([r["perm"] for r in rows], default=-1) + 1
for b in range(start, args.n_perm):
    rng = np.random.default_rng(b)
    r = rats.copy()
    for sex, idx in r.groupby("sex").groups.items():
        r.loc[idx, "group"] = rng.permutation(r.loc[idx, "group"].values)
    d.X = torch.tensor(design_matrix(r).values, dtype=torch.float32)
    m = TMCFA(10, 5, 5, 5, seed=0).fit(d, n_iter=500)
    be = m.block_effects(coef)
    for v in range(d.V):
        row = dict(perm=b, view=d.view_names[v])
        for t in "SOTV":
            row[t] = ((be[t][v] @ Ct) ** 2).sum().item() / d.p[v]
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)
    print("perm", b, flush=True)
