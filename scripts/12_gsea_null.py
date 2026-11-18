"""Empirical null for GSEA of model training effects. Training-group labels are permuted among animals within sex (same
permutations as 06_permutation.py), the partial VAE refit and its 8-week effect (averaged over sexes) projected onto
all measured RNA, protein and phospho features. The per-feature OLS effect under the same permuted design is the
baseline. Preranked GSEA is then run on both rankings, as in 05_gsea.py.

Gene-set counts at FDR < 0.05 under permuted labels show how far each ranking's GSEA is miscalibrated. For the model,
correlation between genes through shared loadings is retained under permutation, but GSEA's gene-set permutation
does not account for it.

--stage fit (GPU): writes <out>/effects_perm<b>.parquet (and model_perm<b>.safetensors with --save_model)
--stage gsea (CPU): writes <out>/gsea_null.tsv (view, ranking, perm, library, term, nes, pval, fdr)
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import pyreadr
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.data import design_matrix, load_processed
from tmcfa.enrich import collapse_to_genes, load_gene_sets, prerank_all
from tmcfa.metrics import contrast_matrix, ols_effects
from tmcfa.pvae import fit_pvae

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["fit", "gsea"], required=True)
ap.add_argument("--n_perm", type=int, default=5)
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--full", default="data/processed/full")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--perm_gsea", type=int, default=1000)
ap.add_argument("--omes", default="TRNSCRPT,PROT,PHOSPHO")
ap.add_argument("--libs", default="MSigDB_Hallmark_2020,Reactome_2022,KEGG_2021_Human")
ap.add_argument("--out", default="results/fit_pvae/gsea_null")
ap.add_argument("--save_model", action="store_true", help="also save each permuted fit (for 13_camera.py --perm)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
omes = args.omes.split(",")

d = load_processed(args.root)
if "SPLICE" in d.ome:  # depth-aware encoder precision of intron usage ratios, as in 03_fit_motrpac.py
    from tmcfa.splice import add_splice_depth
    d = add_splice_depth(d, args.root)
rats = d.extra["rats"]
C, cnames = contrast_matrix(d.covariate_names)
i8 = [cnames.index("female_8w"), cnames.index("male_8w")]
views = [v for v in range(d.V) if d.ome[v] in omes and os.path.exists(f"{args.full}/Y_{d.view_names[v]}.parquet")]


def permuted_design(b):
    rng = np.random.default_rng(b)
    r = rats.copy()
    for sex, idx in r.groupby("sex").groups.items():
        r.loc[idx, "group"] = rng.permutation(r.loc[idx, "group"].values)
    return design_matrix(r).values.astype(np.float32)


def full_view(v):
    return pd.read_parquet(f"{args.full}/Y_{d.view_names[v]}.parquet").reindex(d.sample_ids)


if args.stage == "fit":
    Ct = torch.tensor(C[:, i8], dtype=torch.float32, device="cuda")
    for b in range(args.n_perm):
        f_out = f"{args.out}/effects_perm{b}.parquet"
        f_model = f"{args.out}/model_perm{b}.safetensors"
        if os.path.exists(f_out) and (not args.save_model or os.path.exists(f_model)):
            continue
        d.X = torch.tensor(permuted_design(b))
        m = fit_pvae(d, n_steps=args.steps, seed=0, k_shared=10, k_ome=5, k_tissue=5, k_view=5, pool="ppca")
        m.posterior(d)
        if args.save_model:
            save_file(m.state_dict(), f_model)
        rows = []
        for v in views:
            F = full_view(v)
            a = F.values
            msk = ~np.isnan(a)
            mu, L, psi = m.project_features(v, torch.tensor(np.where(msk, a, 0.0)), torch.tensor(msk.astype(float)))
            c = m.bs.cols[v].cuda()
            E = (L @ m.B[c] @ Ct).mean(1).cpu().numpy()
            rows.append(pd.DataFrame({"view": d.view_names[v], "feature_ID": F.columns, "total": E}))
        pd.concat(rows).to_parquet(f_out)
        print("perm", b, flush=True)
        del m
        torch.cuda.empty_cache()
    sys.exit(0)

# ---------------------------------------------------------------- GSEA stage (CPU)
D = "data/MotrpacRatTraining6moData/data"
f2g = next(iter(pyreadr.read_r(f"{D}/FEATURE_TO_GENE.rda").values()))
r2h = next(iter(pyreadr.read_r(f"{D}/RAT_TO_HUMAN_GENE.rda").values())).drop_duplicates("RAT_SYMBOL").set_index("RAT_SYMBOL")["HUMAN_ORTHOLOG_SYMBOL"]
fid2sym = f2g.dropna(subset=["feature_ID", "gene_symbol"]).drop_duplicates("feature_ID").set_index("feature_ID")["gene_symbol"]
ens2sym = f2g.dropna(subset=["ensembl_gene", "gene_symbol"]).drop_duplicates("ensembl_gene").set_index("ensembl_gene")["gene_symbol"]


def human_genes(view, fids):
    fids = pd.Series(fids)
    if view.startswith("TRNSCRPT"):
        sym = fids.map(ens2sym)
    else:
        base = fids.where(fids.isin(fid2sym.index), fids.str.replace(r"_[A-Za-z0-9]+$", "", regex=True))
        sym = base.map(fid2sym)
    return sym.map(r2h).values


libs = load_gene_sets("data/genesets", args.libs.split(","))
out_f = f"{args.out}/gsea_null.tsv"
res, done = [], set()
if os.path.exists(out_f):
    prev = pd.read_csv(out_f, sep="\t")
    res, done = [prev], set(zip(prev["perm"], prev["view"], prev["ranking"]))
fulls = {v: full_view(v) for v in views}
for b in range(args.n_perm):
    f_eff = f"{args.out}/effects_perm{b}.parquet"
    eff = pd.read_parquet(f_eff) if os.path.exists(f_eff) else None
    Xd = permuted_design(b).astype(float)
    for v in views:
        name = d.view_names[v]
        F = fulls[v]
        a = F.values
        E = ols_effects([np.nan_to_num(a)], [(~np.isnan(a)).astype(float)], Xd)[0] @ C
        rankings = {"ols": E[:, i8].mean(1)}
        if eff is not None:
            rankings["total"] = eff.loc[eff["view"] == name, "total"].values
        genes = human_genes(name, F.columns.values)
        for rk, sc in rankings.items():
            if (b, name, rk) in done:
                continue
            r = prerank_all(collapse_to_genes(sc, genes), libs, permutations=args.perm_gsea)
            r = r[["library", "term", "nes", "pval", "fdr"]]
            r.insert(0, "ranking", rk)
            r.insert(0, "view", name)
            r.insert(0, "perm", b)
            res.append(r)
            print(b, name, rk, (r["fdr"] < 0.05).sum(), flush=True)
            pd.concat(res).to_csv(out_f, sep="\t", index=False)
