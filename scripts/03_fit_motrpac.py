"""Fit tMCFA or the partial VAE (PPCA pooling, linear decoder) to the MoTrPAC PASS1B multi-view data and export
interpretable summaries. For the partial VAE, the factor posterior is the encoder output given all observed data.

Outputs (--out):
  model.safetensors           fitted parameters
  variance_explained.tsv      per view fraction of variance by block type
  factors.tsv                 per factor: block, activity, sex-specific training trajectories, training F-test
  factor_view_loading.tsv     per factor x view: mean squared loading (which views load on each factor)
  effects.parquet             per feature model-implied training effects (8 contrasts), total and by block type
  effect_partition.tsv        per view, fraction of training-effect sum of squares through each block type
  full_loadings.parquet       loadings / effects projected onto all measured genes (RNA, protein, phospho)
  da_comparison.tsv           correlation of model effects with published differential analysis per view
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.data import load_processed
from tmcfa.metrics import contrast_matrix, ols_effects
from tmcfa.model_em import TMCFA
from tmcfa.pvae import fit_pvae
from tmcfa.mofa import fit_mofa

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="pvae", choices=["pvae", "tmcfa", "mofa"])
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--full", default="data/processed/full", help="all measured features (RNA, protein, phospho)")
ap.add_argument("--out", default="results/fit_pvae")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--own_view", action="store_true", help="view dropout hides a view only from the cross-view blocks")
args = ap.parse_args()
OUT = args.out
os.makedirs(OUT, exist_ok=True)
d = load_processed(args.root)
ft = d.extra["features"].set_index(["view", "feature_ID"])
C, cnames = contrast_matrix(d.covariate_names)
coef = list(range(d.X.shape[1]))

if args.model == "pvae":
    if "SPLICE" in d.ome:  # encoder precision of intron usage ratios scaled by cluster read depth
        from tmcfa.splice import add_splice_depth
        d = add_splice_depth(d, args.root)
    m = fit_pvae(d, n_steps=args.steps, seed=args.seed, verbose=True, k_shared=10, k_ome=5, k_tissue=5, k_view=5,
                 pool="ppca", own_view=args.own_view)
    m.posterior(d)
    Ct = torch.tensor(C, dtype=torch.float32, device="cuda")
elif args.model == "mofa":
    m = fit_mofa(d, n_factors=50, seed=args.seed, gpu=True, verbose=True)
    Ct = torch.tensor(C, dtype=torch.float32, device="cuda")
else:
    m = TMCFA(10, 5, 5, 5, seed=args.seed).fit(d, n_iter=500, verbose=True)
    Ct = torch.tensor(C, dtype=torch.float64, device="cuda")
save_file(m.state_dict(), f"{OUT}/model.safetensors")
ve = m.variance_explained(d)
ve.to_csv(f"{OUT}/variance_explained.tsv", sep="\t", index=False)
print(ve[["S", "O", "T", "V"]].mean())

# ---------------------------------------------------------------- factors
mean = m.mean.cpu().numpy()
X = d.X.numpy().astype(float)
Xr = X[:, [d.covariate_names.index("intercept"), d.covariate_names.index("male")]]


def ftest(y):
    rss = lambda A: np.sum((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2)
    r1, r0 = rss(X), rss(Xr)
    df1, df2 = X.shape[1] - Xr.shape[1], len(y) - X.shape[1]
    F = ((r0 - r1) / df1) / (r1 / df2)
    return F, stats.f.sf(F, df1, df2), 1 - r1 / r0


rows, vl_rows = [], []
blocks = m.bs.blocks if hasattr(m, "bs") else []
if args.model == "mofa":  # factors typed post hoc from the views in which they explain variance
    for k, typ in enumerate(m.factor_type):
        F, p, pr2 = ftest(mean[:, k])
        r = dict(factor=f"F{k}", block=typ, type=typ, index=k, activity=float(m.r2[:, k].sum()), train_F=F, train_p=p,
                 train_partial_r2=pr2, male_coef=m.B[k, d.covariate_names.index("male")].item())
        r.update({c: t for c, t in zip(cnames, m.B[k].cpu().numpy() @ C)})
        rows.append(r)
        vl_rows += [dict(factor=f"F{k}", view=d.view_names[v], ome=d.ome[v], tissue=d.tissue[v], r2=m.r2[v, k])
                    for v in range(d.V)]
for name, typ, s, k in blocks:
    for j in range(k):
        g = s + j
        act = 0.0
        for v in range(d.V):
            if name in m.bs.view_block_pos[v]:
                pos = m.bs.view_block_pos[v][name][j].item()
                msl = (m.L[v][:, pos] ** 2).mean().item()
                act += msl * d.p[v]
                vl_rows.append(dict(factor=f"{name}.{j}", view=d.view_names[v], ome=d.ome[v], tissue=d.tissue[v], msl=msl))
        traj = (m.B[g].cpu().numpy() @ C)
        F, p, pr2 = ftest(mean[:, g])
        r = dict(factor=f"{name}.{j}", block=name, type=typ, index=g, activity=act, train_F=F, train_p=p, train_partial_r2=pr2,
                 male_coef=m.B[g, d.covariate_names.index("male")].item())
        r.update({c: t for c, t in zip(cnames, traj)})
        rows.append(r)
fac = pd.DataFrame(rows)
fac["active"] = fac["activity"] > 1e-3 * fac["activity"].max()
fac["train_q"] = np.nan
a = fac["active"]
from statsmodels.stats.multitest import multipletests

fac.loc[a, "train_q"] = multipletests(fac.loc[a, "train_p"], method="fdr_bh")[1]
fac.to_csv(f"{OUT}/factors.tsv", sep="\t", index=False)
pd.DataFrame(vl_rows).to_csv(f"{OUT}/factor_view_loading.tsv", sep="\t", index=False)
print(fac[a].sort_values("train_p").head(20)[["factor", "activity", "train_F", "train_p", "train_q", "male_coef"]])
np.save(f"{OUT}/posterior_mean.npy", mean)
pd.DataFrame(mean, index=d.sample_ids).to_csv(f"{OUT}/posterior_mean.tsv.gz", sep="\t")

# ---------------------------------------------------------------- effects by block
be = m.block_effects(coef)
tot = m.effects(coef)
eff_rows, part_rows = [], []
for v in range(d.V):
    sd = ft.loc[d.view_names[v]].reindex(d.feature_ids[v])["sd"].values
    T = (tot[v] @ Ct).cpu().numpy()
    df = pd.DataFrame(T, columns=cnames)
    df.insert(0, "feature_ID", d.feature_ids[v])
    df.insert(0, "view", d.view_names[v])
    df["sd"] = sd
    pr = dict(view=d.view_names[v], ome=d.ome[v], tissue=d.tissue[v])
    ss = {}
    for t in "SOTV":
        E = (be[t][v] @ Ct).cpu().numpy()
        for j, c in enumerate(cnames):
            df[f"{c}_{t}"] = E[:, j]
        ss[t] = (E ** 2).sum()
    tot_ss = sum(ss.values())
    pr.update({t: ss[t] / max(tot_ss, 1e-12) for t in "SOTV"})
    pr.update({f"ss_{t}": ss[t] / d.p[v] for t in "SOTV"})
    pr["effect_ss"] = (T ** 2).sum() / d.p[v]
    part_rows.append(pr)
    eff_rows.append(df)
pd.concat(eff_rows).to_parquet(f"{OUT}/effects.parquet")
pd.DataFrame(part_rows).to_csv(f"{OUT}/effect_partition.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- comparison with published DA
da = pd.read_parquet(f"{args.root}/da.parquet")
da["contrast"] = da["sex"] + "_" + da["comparison_group"]
effs = pd.concat(eff_rows)
ols = ols_effects(d.Y, d.M, d.X)
comp_rows = []
for v in range(d.V):
    name = d.view_names[v]
    sub = da[da["view"] == name]
    if len(sub) == 0:
        continue
    piv = sub.pivot_table(index="feature_ID", columns="contrast", values="logFC")
    e = effs[effs["view"] == name].set_index("feature_ID")
    o = pd.DataFrame(ols[v] @ C, index=d.feature_ids[v], columns=cnames)
    common = piv.index.intersection(e.index)
    cols = [c for c in cnames if c in piv.columns]
    a = piv.loc[common, cols].values.ravel()
    b = (e.loc[common, cols].values * e.loc[common, ["sd"]].values).ravel()
    c_ = (o.loc[common, cols].values * e.loc[common, ["sd"]].values).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    comp_rows.append(dict(view=name, ome=d.ome[v], tissue=d.tissue[v], n=int(ok.sum()),
                          corr_model_da=np.corrcoef(a[ok], b[ok])[0, 1], corr_ols_da=np.corrcoef(a[ok], c_[ok])[0, 1]))
pd.DataFrame(comp_rows).to_csv(f"{OUT}/da_comparison.tsv", sep="\t", index=False)
print(pd.DataFrame(comp_rows).groupby("ome")[["corr_model_da", "corr_ols_da"]].median())

if args.model == "mofa":
    sys.exit(0)
# ---------------------------------------------------------------- projection to all measured features
full_dir = args.full
proj_rows = []
for v in range(d.V):
    f = f"{full_dir}/Y_{d.view_names[v]}.parquet"
    if not os.path.exists(f):
        continue
    F = pd.read_parquet(f).reindex(d.sample_ids)
    a = F.values
    msk = ~np.isnan(a)
    mu, L, psi = m.project_features(v, torch.tensor(np.where(msk, a, 0.0)), torch.tensor(msk.astype(float)))
    c = m.bs.cols[v].cuda()
    E = (L @ m.B[c] @ Ct).cpu().numpy()
    df = pd.DataFrame(E, columns=cnames)
    for t in "SOTV":
        keep = torch.zeros(len(c), dtype=torch.bool, device="cuda")
        for nm, pos in m.bs.view_block_pos[v].items():
            if m.bs.block_type_of(nm) == t:
                keep[pos.cuda()] = True
        Et = ((L * keep) @ m.B[c] @ Ct).cpu().numpy()
        for j, cn in enumerate(cnames):
            df[f"{cn}_{t}"] = Et[:, j]
    # loadings on shared factors (for factor-level enrichment)
    pos_s = m.bs.view_block_pos[v].get("S")
    if pos_s is not None:
        for j, pp in enumerate(pos_s.tolist()):
            df[f"load_S.{j}"] = L[:, pp].cpu().numpy()
    tname = f"T:{d.tissue[v]}"
    if tname in m.bs.view_block_pos[v]:
        for j, pp in enumerate(m.bs.view_block_pos[v][tname].tolist()):
            df[f"load_T.{j}"] = L[:, pp].cpu().numpy()
    df.insert(0, "feature_ID", F.columns)
    df.insert(0, "view", d.view_names[v])
    df["psi"] = psi.cpu().numpy()
    proj_rows.append(df)
    print("projected", d.view_names[v], df.shape, flush=True)
pd.concat(proj_rows).to_parquet(f"{OUT}/full_loadings.parquet")
