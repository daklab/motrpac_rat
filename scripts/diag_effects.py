"""Diagnostic: why partial VAE training effects match held-out OLS effects poorly (effect benchmark of 04, one target
ome and split). Compares several ways of reading effects from the same fit:
  prior   L B C (as in the benchmark; B fitted through the KL term against encoder means)
  enc2s   L (OLS of encoder means on X) C
  exact2s L (OLS of exact Gaussian posterior means under the decoder, prior N(0, I)) C
  recon   OLS on X of the reconstruction mu + L f_enc, rows with the view observed (as Convex / BIDIFAC+)
  recon_all  same, all animals
plus per-feature OLS on the observed half, and the agreement between each pair.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.camera import exact_factor_posterior
from tmcfa.data import load_processed
from tmcfa.metrics import contrast_matrix, ols_effects
from tmcfa.pvae import fit_pvae

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="PROT")
ap.add_argument("--split", type=int, default=0)
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--out", default="results/diag_effects")
ap.add_argument("--b_update", default="final")
ap.add_argument("--b_prior", type=float, default=0.0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

d = load_processed(args.root)
C, cnames = contrast_matrix(d.covariate_names)
rats = d.extra["rats"]
tv = [v for v in range(d.V) if d.ome[v] == args.target]
rng = np.random.default_rng(500 + args.split)
hide = np.zeros(d.N, dtype=bool)
for _, idx in rats.reset_index().groupby(["sex", "group"]).groups.items():
    idx = rng.permutation(np.asarray(idx))
    hide[idx[: len(idx) // 2 + rng.integers(0, 2) * (len(idx) % 2)]] = True
hide = torch.tensor(hide)
masks = [m * (~hide)[:, None].float() if v in tv else m for v, m in enumerate(d.M)]
dsub = d.with_masks(masks)
hmask = [m * hide[:, None].float() for m in d.M]
ref = [e @ C for e in ols_effects([y * m for y, m in zip(d.Y, hmask)], hmask, d.X)]
X = d.X.numpy().astype(float)

m = fit_pvae(dsub, n_steps=args.steps, k_shared=10, k_ome=5, k_tissue=5, k_view=5, pool="ppca", ppca_iters=None,
             b_update=args.b_update, b_prior=args.b_prior)
mod = m.model
fenc, _ = m.posterior(dsub)
fenc = fenc.cpu().double().numpy()
K = fenc.shape[1]
L = [l.detach().cpu().double().numpy() for l in mod.L]
cols = [m.bs.cols[v].numpy() for v in range(d.V)]
mu_all = mod.mu.detach().cpu().double().numpy()
psi_all = np.exp(mod.log_psi.detach().cpu().double().numpy())
off = mod.offsets
mus = [mu_all[off[v]:off[v + 1]] for v in range(d.V)]
psis = [psi_all[off[v]:off[v + 1]] for v in range(d.V)]
Y = [y.numpy().astype(float) for y in dsub.Y]
M = [mm.numpy().astype(float) for mm in dsub.M]
fex, _ = exact_factor_posterior(Y, M, L, cols, mus, psis, K)
B = mod.B.detach().cpu().double().numpy()  # K x d


def ols(F):
    return np.linalg.lstsq(X, F, rcond=None)[0].T  # K x d


Benc, Bex = ols(fenc), ols(fex)
est = {"prior": {}, "enc2s": {}, "exact2s": {}, "recon": {}, "recon_all": {}, "ols_obs": {}}
ols_obs = [e @ C for e in ols_effects(dsub.Y, dsub.M, dsub.X)]
for v in tv:
    c = cols[v]
    est["prior"][v] = L[v] @ B[c] @ C
    est["enc2s"][v] = L[v] @ Benc[c] @ C
    est["exact2s"][v] = L[v] @ Bex[c] @ C
    R = mus[v] + fenc[:, c] @ L[v].T
    rows = M[v].sum(1) > 0
    est["recon"][v] = np.linalg.lstsq(X[rows], R[rows], rcond=None)[0].T @ C
    est["recon_all"][v] = np.linalg.lstsq(X, R, rcond=None)[0].T @ C
    est["ols_obs"][v] = ols_obs[v]

res = []
for k, e in est.items():
    for v in tv:
        a, b = e[v].ravel(), ref[v].ravel()
        res.append(dict(estimator=k, view=d.view_names[v], corr=np.corrcoef(a, b)[0, 1],
                        corr_ols_obs=np.corrcoef(a, ols_obs[v].ravel())[0, 1],
                        scale=np.linalg.norm(a) / np.linalg.norm(ols_obs[v].ravel())))
res = pd.DataFrame(res)
print("alpha range", mod.alpha.min().item(), mod.alpha.max().item(), "|L|^2", sum((l ** 2).sum() for l in L))
res.to_csv(f"{args.out}/{args.target}_{args.split}_{args.b_update}_b{args.b_prior}.tsv", sep="\t", index=False)
print(res.groupby("estimator")[["corr", "corr_ols_obs", "scale"]].mean().round(3))
# factor-level: how much of the encoder means does X explain, vs the exact posterior
r2 = lambda F: 1 - ((F - X @ np.linalg.lstsq(X, F, rcond=None)[0]) ** 2).sum(0) / ((F - F.mean(0)) ** 2).sum(0)
print("R2 of factors on X: encoder median", np.median(r2(fenc)).round(3), "exact", np.median(r2(fex)).round(3))
print("corr(B, Benc) over training cols:", np.corrcoef(B[:, 1:].ravel(), Benc[:, 1:].ravel())[0, 1].round(3))
