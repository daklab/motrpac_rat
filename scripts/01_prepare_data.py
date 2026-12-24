"""Assemble MoTrPAC PASS1B (6-month rat endurance training) data into a set of
(ome, tissue) views aligned on animal ID (pid).

Output (in data/processed):
  rats.tsv.gz              pid, sex, group, weeks
  features.tsv.gz          view, ome, tissue, feature_ID, gene_symbol, ensembl_gene, human_symbol, atac_annot
  Y_<OME>_<TISSUE>.parquet rats x features (standardized, NaN = missing)
  da.parquet               published per-sex/time-point differential analysis for selected features
"""
import argparse
import os
import re
import warnings

import numpy as np
import pandas as pd
import pyreadr

warnings.filterwarnings("ignore")

p = argparse.ArgumentParser()
p.add_argument("--root", default="data")
p.add_argument("--n_rna", type=int, default=2000)
p.add_argument("--n_prot", type=int, default=2000)
p.add_argument("--n_ptm", type=int, default=1500)
p.add_argument("--n_atac", type=int, default=2000)
p.add_argument("--max_missing", type=float, default=0.2)
p.add_argument("--select", default="variance", choices=["variance", "communality"],
               help="variance: top-n most variable features; communality: label-free selection of features that "
                    "participate in low-rank structure (MP rank + permutation null, FDR 5%%), no cap")
p.add_argument("--out", default="processed")
p.add_argument("--skip_tissues", default="TESTES,OVARY")
args = p.parse_args()

D = os.path.join(args.root, "MotrpacRatTraining6moData", "data")
X = os.path.join(args.root, "extdata")
OUT = os.path.join(args.root, args.out)
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmcfa.select import select_features
SKIP = set(args.skip_tissues.split(",")) if args.skip_tissues else set()
view_info = []
os.makedirs(OUT, exist_ok=True)


def rr(path):
    r = pyreadr.read_r(path)
    return next(iter(r.values()))


pheno = rr(f"{D}/PHENO.rda")
pheno["pid"] = pheno["pid"].astype(int).astype(str)
pheno["viallabel"] = pheno["viallabel"].astype(str)
vial2pid = dict(zip(pheno["viallabel"], pheno["pid"]))
rats = pheno[["pid", "sex", "group"]].drop_duplicates().set_index("pid")
rats["weeks"] = rats["group"].map({"control": 0, "1w": 1, "2w": 2, "4w": 4, "8w": 8})
outliers = rr(f"{D}/OUTLIERS.rda")
outlier_vials = set(outliers["viallabel"].astype(str))
outlier_pid_tissue = set(zip(outliers["pid"].astype(int).astype(str), outliers["tissue"], outliers["assay"]))

f2g = rr(f"{D}/FEATURE_TO_GENE.rda")
f2g = f2g.dropna(subset=["feature_ID"]).drop_duplicates("feature_ID").set_index("feature_ID")
r2h = rr(f"{D}/RAT_TO_HUMAN_GENE.rda").drop_duplicates("RAT_SYMBOL").set_index("RAT_SYMBOL")["HUMAN_ORTHOLOG_SYMBOL"]
ens2sym = (
    f2g.dropna(subset=["ensembl_gene", "gene_symbol"]).drop_duplicates("ensembl_gene").set_index("ensembl_gene")["gene_symbol"]
)

meta_cols = {"feature", "feature_ID", "tissue", "assay", "dataset"}


def to_matrix(df, by_vial):
    cols = [c for c in df.columns if c not in meta_cols]
    M = df[cols].T
    M.columns = df["feature_ID"].values
    if by_vial:
        M = M.loc[[c not in outlier_vials for c in M.index]]
        M.index = [vial2pid[c] for c in M.index]
    M = M.loc[~M.index.duplicated()]
    M = M.loc[:, ~M.columns.duplicated()]
    return M.astype(float)


def select(M, n_top):
    M = M.loc[M.notna().mean(1) > 0.3]
    keep = M.isna().mean(0) <= args.max_missing
    M = M.loc[:, keep]
    M = M.loc[:, M.std(0) > 1e-8]
    if args.select == "variance" and n_top is not None and M.shape[1] > n_top:
        v = M.var(0).sort_values(ascending=False)
        M = M[v.index[:n_top]]
    return M


views = {}
ft_rows = []


full_views = {}


def add_view(ome, tissue, M, n_top):
    tissue = tissue.replace("-", "")
    if tissue in SKIP:
        return
    if ome in ("TRNSCRPT", "PROT", "PHOSPHO") and args.select == "variance":
        F = select(M, None)
        full_views[f"{ome}_{tissue}"] = (F - F.mean(0)) / F.std(0)
    M = select(M, n_top)
    # drop animals flagged as outliers for this (tissue, assay) when indexed by pid
    bad = [pid for pid in M.index if (pid, tissue, ome) in outlier_pid_tissue]
    M = M.drop(index=bad)
    M = M.loc[M.notna().mean(1) > 0.5]
    if args.select == "communality":
        sel = select_features(M.values)
        view_info.append(dict(view=f"{ome}_{tissue}", n_qc=M.shape[1], rank=sel["rank"], n_kept=int(sel["keep"].sum()),
                              n_samples=M.shape[0]))
        print(view_info[-1], flush=True)
        if sel["keep"].sum() == 0:
            return
        M = M.loc[:, sel["keep"]]
    mu, sd = M.mean(0), M.std(0)
    Z = (M - mu) / sd
    name = f"{ome}_{tissue}"
    views[name] = Z
    for fid in Z.columns:
        sym = None
        ens = None
        if ome == "TRNSCRPT":
            ens = fid
            sym = ens2sym.get(fid)
        elif ome in ("PROT", "PHOSPHO", "ACETYL", "UBIQ"):
            base = fid if fid in f2g.index else re.sub(r"_[A-Za-z0-9]+$", "", fid)
            if base in f2g.index:
                sym = f2g.loc[base, "gene_symbol"]
                ens = f2g.loc[base, "ensembl_gene"]
        ft_rows.append(dict(view=name, ome=ome, tissue=tissue, feature_ID=fid, gene_symbol=sym, ensembl_gene=ens, mean=mu[fid], sd=sd[fid]))
    print(name, Z.shape, flush=True)


files = sorted(os.listdir(D))
for f in files:
    m = re.match(r"(TRNSCRPT|PROT|PHOSPHO|ACETYL|UBIQ)_([A-Z]+)_NORM_DATA\.rda", f)
    if not m:
        continue
    ome, tissue = m.groups()
    df = rr(f"{D}/{f}")
    n_top = {"TRNSCRPT": args.n_rna, "PROT": args.n_prot}.get(ome, args.n_ptm)
    add_view(ome, tissue, to_matrix(df, by_vial=True), n_top)

for flat, ome in [("METAB_NORM_DATA_FLAT", "METAB"), ("IMMUNO_NORM_DATA_FLAT", "IMMUNO")]:
    df = rr(f"{D}/{flat}.rda")
    if ome == "METAB":
        df = df[df["feature"].notna()]  # non-redundant features used for DA
    else:
        df["feature_ID"] = df["dataset"].astype(str) + ":" + df["feature_ID"].astype(str)
    for tissue, sub in df.groupby("tissue"):
        add_view(ome, tissue, to_matrix(sub, by_vial=False), None)

# full ATAC data come from the package's external bucket; skipped when not downloaded
HAS_ATAC = os.path.exists(f"{X}/ATAC_FEATURE_ANNOT.rda")
if not HAS_ATAC:
    print("no ATAC extdata found; ATAC views skipped", flush=True)
atac_annot = (rr(f"{X}/ATAC_FEATURE_ANNOT.rda").set_index("feature_ID") if HAS_ATAC
              else pd.DataFrame(columns=["ensembl_gene", "custom_annotation"]))
for f in (sorted(os.listdir(X)) if HAS_ATAC else []):
    m = re.match(r"ATAC_([A-Z]+)_NORM_DATA\.rda", f)
    if not m:
        continue
    df = rr(f"{X}/{f}")
    add_view("ATAC", m.group(1), to_matrix(df, by_vial=True), args.n_atac)

ft = pd.DataFrame(ft_rows)
is_atac = ft["ome"] == "ATAC"
ft.loc[is_atac, "ensembl_gene"] = ft.loc[is_atac, "feature_ID"].map(atac_annot["ensembl_gene"])
ft.loc[is_atac, "gene_symbol"] = ft.loc[is_atac, "ensembl_gene"].map(ens2sym)
ft["atac_annot"] = ft["feature_ID"].map(atac_annot["custom_annotation"]).where(is_atac)
ft["human_symbol"] = ft["gene_symbol"].map(r2h)

all_pids = sorted(set().union(*[set(v.index) for v in views.values()]))
rats = rats.loc[all_pids]
rats.reset_index().to_csv(f"{OUT}/rats.tsv.gz", sep="\t", index=False)
ft.to_csv(f"{OUT}/features.tsv.gz", sep="\t", index=False)
for name, Z in views.items():
    Z.reindex(all_pids).to_parquet(f"{OUT}/Y_{name}.parquet")
if view_info:
    pd.DataFrame(view_info).to_csv(f"{OUT}/view_info.tsv", sep="\t", index=False)
os.makedirs(f"{OUT}/full", exist_ok=True)
for name, F in full_views.items():
    F.reindex(all_pids).to_parquet(f"{OUT}/full/Y_{name}.parquet")

# published differential analysis for selected features (non-ATAC/METHYL views)
da_rows = []
sel = set(zip(ft["view"], ft["feature_ID"]))
for f in files:
    m = re.match(r"(TRNSCRPT|PROT|PHOSPHO|ACETYL|UBIQ|METAB|IMMUNO)_([A-Z]+)_DA\.rda", f)
    if not m:
        continue
    ome, tissue = m.groups()
    da = rr(f"{D}/{f}")
    if ome == "IMMUNO" and "dataset" in da.columns:
        da["feature_ID"] = da["dataset"].astype(str) + ":" + da["feature_ID"].astype(str)
    da["view"] = f"{ome}_{tissue}"
    da = da[[(v, fi) in sel for v, fi in zip(da["view"], da["feature_ID"])]]
    cols = [c for c in ["view", "feature_ID", "sex", "comparison_group", "logFC", "logFC_se", "tscore", "p_value", "selection_fdr"] if c in da.columns]
    da_rows.append(da[cols])
da = pd.concat(da_rows)
trf = rr(f"{D}/TRAINING_REGULATED_FEATURES.rda")
trf["view"] = trf["assay"] + "_" + trf["tissue"].str.replace("-", "")
reg = set(zip(trf["view"], trf["feature_ID"]))
da["training_regulated"] = [(v, fi) in reg for v, fi in zip(da["view"], da["feature_ID"])]
da.to_parquet(f"{OUT}/da.parquet")
tr = trf[["view", "feature_ID", "training_p_value", "training_q"]].drop_duplicates()
tr.to_csv(f"{OUT}/training_regulated.tsv.gz", sep="\t", index=False)
print("rats", rats.shape, "views", len(views), "features", len(ft))
