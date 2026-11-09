"""Correlation-adjusted competitive gene set tests (tmcfa/camera.py) of 8-week training effects (averaged over sexes)
for the partial VAE and per-feature regression.

Partial VAE: factors are re-inferred by the exact Gaussian posterior under the fitted linear decoder with prior
N(0, I), without the design (the encoder's factor means are pulled towards the design-dependent prior mean, which
would understate the uncertainty of the factor effects). The 8-week effect on the factors, beta, and its covariance
come from regressing these factor means on the design; all measured RNA, protein and phospho features are projected
onto the factors (MOFA-style ARD projection with the fitted precisions). Set tests use the exact variance under the
low-rank covariance, plus a permutation p-value from within-sex label permutations of the design (factors and
loadings fixed). Per-feature regression: CAMERA with residual correlations.

Output: <fit>/camera/camera.tsv (camera_perm<b>.tsv with --perm b); component: total, or the partial VAE effect through
one block type (S, O, T, V; factors of that type only). (method, view, library, term, n, delta, z, pval, pval_perm, fdr).
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.camera import camera_lowrank, camera_ols, exact_factor_posterior, membership, two_stage_effect
from tmcfa.data import design_matrix, load_processed
from tmcfa.enrich import load_gene_sets, ortholog_mapper
from tmcfa.metrics import contrast_matrix
from tmcfa.mofa import project_loadings
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--fit", default="results/fit_pvae")
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--full", default="data/processed/full")
ap.add_argument("--n_perm", type=int, default=2000)
ap.add_argument("--omes", default="TRNSCRPT,PROT,PHOSPHO")
ap.add_argument("--perm", type=int, default=-1, help="evaluate a refit on permuted labels (12_gsea_null.py --save_model)")
ap.add_argument("--libs", default="MSigDB_Hallmark_2020,Reactome_2022,KEGG_2021_Human")
ap.add_argument("--contrast", default="avg", help="avg (8 weeks, mean of sexes), female_8w or male_8w")
ap.add_argument("--no_components", action="store_true", help="total effect only")
args = ap.parse_args()
OUT = f"{args.fit}/camera"
model_f = f"{args.fit}/model.safetensors" if args.perm < 0 else f"{args.fit}/gsea_null/model_perm{args.perm}.safetensors"
out_f = f"{OUT}/camera.tsv" if args.perm < 0 else f"{OUT}/camera_perm{args.perm}.tsv"
if args.contrast != "avg":
    out_f = out_f.replace(".tsv", f"_{args.contrast}.tsv")
os.makedirs(OUT, exist_ok=True)

d = load_processed(args.root)
rats = d.extra["rats"]
if args.perm >= 0:  # same within-sex permutation as 06_permutation.py / 12_gsea_null.py
    rng0 = np.random.default_rng(args.perm)
    rats = rats.copy()
    for sex, idx in rats.groupby("sex").groups.items():
        rats.loc[idx, "group"] = rng0.permutation(rats.loc[idx, "group"].values)
    d.X = torch.tensor(design_matrix(rats).values, dtype=torch.float32)
sd = load_file(model_f)
K = sd["B"].shape[0]
off = np.cumsum([0] + list(d.p))
cols = [sd[f"cols{v}"].numpy() for v in range(d.V)]
W = sd["W"].numpy()
L = [W[off[v]:off[v + 1], :len(cols[v])].astype(np.float64) for v in range(d.V)]
mu = [sd["mu"].numpy()[off[v]:off[v + 1]] for v in range(d.V)]
psi = [np.exp(sd["log_psi"].numpy()[off[v]:off[v + 1]]).astype(np.float64) for v in range(d.V)]
alpha = sd["alpha"].numpy()
# block type (S, O, T, V) of each factor
btype = {int(b): t for t in "SOTV" for b in sd[f"type_idx_{t}"].tolist()}
ktype = np.array([btype[int(b)] for b in sd["blk_k"].tolist()])
F, S = exact_factor_posterior([y.numpy() for y in d.Y], [m.numpy() for m in d.M], L, cols, mu, psi, K)
print("posterior done", flush=True)

C, cnames = contrast_matrix(d.covariate_names)
c = C[:, [cnames.index("female_8w"), cnames.index("male_8w")]].mean(1) if args.contrast == "avg" else C[:, cnames.index(args.contrast)]
X = d.X.numpy().astype(np.float64)
beta, Sigma = two_stage_effect(F, X, c)
rng = np.random.default_rng(0)
XtXi = np.linalg.inv(X.T @ X)
bperm = []
for b in range(args.n_perm):
    r = rats.copy()
    for sex, idx in r.groupby("sex").groups.items():
        r.loc[idx, "group"] = rng.permutation(r.loc[idx, "group"].values)
    Xp = design_matrix(r).values.astype(np.float64)
    bperm.append(c @ np.linalg.inv(Xp.T @ Xp) @ Xp.T @ F)
bperm = np.array(bperm)
z_null = bperm / np.sqrt(np.diag(Sigma))
print("factor-level null z sd (should be ~1): median %.2f" % np.median(z_null.std(0)), flush=True)

genes_of = ortholog_mapper("data/MotrpacRatTraining6moData/data")
libs = load_gene_sets("data/genesets", args.libs.split(","))
omes = args.omes.split(",")
res = []
for v in range(d.V):
    name = d.view_names[v]
    f = f"{args.full}/Y_{name}.parquet"
    if d.ome[v] not in omes or not os.path.exists(f):
        continue
    Fv = pd.read_parquet(f).reindex(d.sample_ids)
    a = Fv.values.astype(np.float64)
    msk = ~np.isnan(a)
    mu_f = np.where(msk, a, 0).sum(0) / np.maximum(msk.sum(0), 1)
    cv = cols[v]
    Lf = project_loadings(torch.tensor(np.where(msk, a, 0.0)), torch.tensor(msk.astype(np.float32)), mu_f,
                          F[:, cv], np.diagonal(S[:, cv][:, :, cv], axis1=1, axis2=2), np.zeros((0, len(cv))),
                          np.zeros(0, dtype=int), alpha[cv], np.ones(1), "cpu").astype(np.float64)
    genes = genes_of(name, Fv.columns.values)
    rows = msk.any(1)
    for lib, gs in libs.items():
        sets = membership(genes, gs)
        r1 = camera_lowrank(Lf, beta[cv], Sigma[np.ix_(cv, cv)], sets, beta_perm=bperm[:, cv])
        r1.insert(0, "method", "Partial VAE")
        r1.insert(1, "component", "total")
        r2 = camera_ols(a, X, c, sets, rows=rows)
        r2.insert(0, "method", "Per-feature regression")
        r2.insert(1, "component", "total")
        parts = [r1, r2]
        for t in ("" if args.no_components else "SOTV"):  # effect through one block type: factors of that type only
            ct = cv[ktype[cv] == t]
            if len(ct) == 0:
                continue
            j = ktype[cv] == t
            rt = camera_lowrank(Lf[:, j], beta[ct], Sigma[np.ix_(ct, ct)], sets, beta_perm=bperm[:, ct])
            rt.insert(0, "method", "Partial VAE")
            rt.insert(1, "component", t)
            parts.append(rt)
        for r in parts:
            r.insert(2, "view", name)
            r.insert(3, "library", lib)
            r["fdr"] = multipletests(r["pval"], method="fdr_bh")[1]
            res.append(r)
        print(name, lib, "pVAE", (r1["fdr"] < 0.05).sum(), "OLS", (r2["fdr"] < 0.05).sum(), flush=True)
    pd.concat(res).to_csv(out_f, sep="\t", index=False)
