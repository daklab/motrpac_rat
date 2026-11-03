"""Preranked GSEA of model (partial VAE or tMCFA) training effects (8-week, averaged over sexes) projected onto all measured genes,
for the total effect and its shared (S), ome (O), tissue (T) and view-private (V) components; and of loadings of
the shared and tissue factors.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import pyreadr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.data import design_matrix
from tmcfa.enrich import collapse_to_genes, load_gene_sets, prerank_all
from tmcfa.metrics import contrast_matrix, ols_effects

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--fit", default="results/fit_pvae")
ap.add_argument("--perm", type=int, default=1000)
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--full", default="data/processed/full")
ap.add_argument("--omes", default="TRNSCRPT,PROT,PHOSPHO")
ap.add_argument("--libs", default="MSigDB_Hallmark_2020,Reactome_2022,KEGG_2021_Human")
args = ap.parse_args()
OUT = f"{args.fit}/gsea"
os.makedirs(OUT, exist_ok=True)

D = "data/MotrpacRatTraining6moData/data"
f2g = next(iter(pyreadr.read_r(f"{D}/FEATURE_TO_GENE.rda").values()))
r2h = next(iter(pyreadr.read_r(f"{D}/RAT_TO_HUMAN_GENE.rda").values())).drop_duplicates("RAT_SYMBOL").set_index("RAT_SYMBOL")["HUMAN_ORTHOLOG_SYMBOL"]
fid2sym = f2g.dropna(subset=["feature_ID", "gene_symbol"]).drop_duplicates("feature_ID").set_index("feature_ID")["gene_symbol"]
ens2sym = f2g.dropna(subset=["ensembl_gene", "gene_symbol"]).drop_duplicates("ensembl_gene").set_index("ensembl_gene")["gene_symbol"]

rats = pd.read_csv(f"{args.root}/rats.tsv.gz", sep="\t", dtype={"pid": str}).set_index("pid")
Xdf = design_matrix(rats.reset_index())
Xd = Xdf.values.astype(float)
Cm, cn = contrast_matrix(list(Xdf.columns))
libs = load_gene_sets("data/genesets", args.libs.split(","))
full = pd.read_parquet(f"{args.fit}/full_loadings.parquet")
omes = args.omes.split(",")
fac = pd.read_csv(f"{args.fit}/factors.tsv", sep="\t")
active = set(fac.loc[fac["active"], "factor"])


def human_genes(view, fids):
    fids = pd.Series(fids)
    if view.startswith("TRNSCRPT"):
        sym = fids.map(ens2sym)
    else:
        base = fids.where(fids.isin(fid2sym.index), fids.str.replace(r"_[A-Za-z0-9]+$", "", regex=True))
        sym = base.map(fid2sym)
    return sym.map(r2h).values


out_f = f"{OUT}/gsea_effects.tsv"
done = set()
res = []
if os.path.exists(out_f):
    prev = pd.read_csv(out_f, sep="\t")
    res = [prev]
    done = set(zip(prev["view"], prev["ranking"]))
for view, sub in full.groupby("view", sort=False):
    if view.split("_")[0] not in omes:
        continue
    genes = human_genes(view, sub["feature_ID"].values)
    rankings = {"total": (sub["female_8w"] + sub["male_8w"]) / 2}
    # baseline: per-feature least-squares 8-week effect (averaged over sexes) on all measured features
    F = pd.read_parquet(f"{args.full}/Y_{view}.parquet").reindex(rats.index)[sub["feature_ID"].values]
    a = F.values
    E = ols_effects([np.nan_to_num(a)], [(~np.isnan(a)).astype(float)], Xd)[0] @ Cm
    rankings["ols"] = pd.Series((E[:, cn.index("female_8w")] + E[:, cn.index("male_8w")]) / 2, index=sub.index)
    for t in "SOTV":
        rankings[t] = (sub[f"female_8w_{t}"] + sub[f"male_8w_{t}"]) / 2
    for c in sub.columns:
        if c.startswith("load_"):
            blk = c[5:].split(".")[0]
            fname = ("S" if blk == "S" else f"T:{view.split('_', 1)[1]}") + "." + c.split(".")[-1]
            if fname in active:
                rankings[c] = sub[c]
    for name, sc in rankings.items():
        if (view, name) in done or np.nanstd(sc.values) < 1e-10:
            continue
        g = collapse_to_genes(sc.values, genes)
        r = prerank_all(g, libs, permutations=args.perm)
        r.insert(0, "ranking", name)
        r.insert(0, "view", view)
        res.append(r)
        print(view, name, (r["fdr"] < 0.05).sum(), flush=True)
        pd.concat(res).to_csv(out_f, sep="\t", index=False)
