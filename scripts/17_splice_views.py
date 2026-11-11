"""Add LeafCutter intron-usage views (ome SPLICE) to a processed data directory.

For each tissue clustered by scripts/16_leafcutter_cluster.py: intron usage ratios (intron reads / cluster reads;
NaN when the cluster has < --min_den reads in a vial), vials mapped to animals, RNA-seq outlier vials and
(animal, tissue) pairs flagged for TRNSCRPT removed, then the same QC, label-free communality selection and
standardization as the other omes (scripts/01_prepare_data.py). Introns are identified by chr:start:end:strand so
that they match across tissues, and assigned to genes by annotated splice sites (Ensembl Rnor_6.0 release 96).

The output directory links every file of --src and appends the SPLICE views at the end of features.tsv.gz, so the
original views keep their order (and their held-out masks in scripts/04_benchmark_real.py).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyreadr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmcfa.select import select_features
from tmcfa.splice import assign_genes, gtf_genes, intron_feature_id, intron_ratios, read_numers

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
ap.add_argument("--src", default="processed_sel")
ap.add_argument("--out", default="processed_splice")
ap.add_argument("--min_den", type=int, default=10)
ap.add_argument("--max_missing", type=float, default=0.2)
ap.add_argument("--skip_tissues", default="TESTES,OVARY")
args = ap.parse_args()

D = os.path.join(args.root, "MotrpacRatTraining6moData", "data")
L = os.path.join(args.root, "leafcutter")
SRC, OUT = os.path.join(args.root, args.src), os.path.join(args.root, args.out)
os.makedirs(OUT, exist_ok=True)


def rr(path):
    return next(iter(pyreadr.read_r(path).values()))


pheno = rr(f"{D}/PHENO.rda")
vial2pid = dict(zip(pheno["viallabel"].astype(str), pheno["pid"].astype(int).astype(str)))
outliers = rr(f"{D}/OUTLIERS.rda")
outlier_vials = set(outliers["viallabel"].astype(str))
outlier_pid = set(zip(outliers["pid"].astype(int).astype(str), outliers["tissue"].str.replace("-", ""), outliers["assay"]))
f2g = rr(f"{D}/FEATURE_TO_GENE.rda")
ens2sym = f2g.dropna(subset=["ensembl_gene", "gene_symbol"]).drop_duplicates("ensembl_gene").set_index("ensembl_gene")["gene_symbol"]
r2h = rr(f"{D}/RAT_TO_HUMAN_GENE.rda").drop_duplicates("RAT_SYMBOL").set_index("RAT_SYMBOL")["HUMAN_ORTHOLOG_SYMBOL"]
ss, bodies = gtf_genes(os.path.join(L, "Rattus_norvegicus.Rnor_6.0.96.gtf.gz"))

rats = pd.read_csv(f"{SRC}/rats.tsv.gz", sep="\t", dtype={"pid": str}).set_index("pid")
skip = set(args.skip_tissues.split(","))
vi_rows, ft_rows = [], []
for tissue in sorted(os.listdir(L)):
    f = os.path.join(L, tissue, "leafcutter_perind_numers.counts.gz")
    if tissue in skip or not os.path.exists(f):
        continue
    numers = read_numers(f)
    R, clu = intron_ratios(numers, args.min_den)
    R = R.T
    R = R.loc[[v not in outlier_vials and v in vial2pid for v in R.index]]
    R.index = [vial2pid[v] for v in R.index]
    R = R.loc[~R.index.duplicated()]
    R = R.drop(index=[p for p in R.index if (p, tissue, "TRNSCRPT") in outlier_pid])
    R = R.loc[R.index.isin(rats.index)]
    n_raw = R.shape[1]
    # same QC as scripts/01_prepare_data.py
    R = R.loc[:, R.isna().mean(0) <= args.max_missing]
    R = R.loc[:, R.std(0) > 1e-8]
    R = R.loc[R.notna().mean(1) > 0.5]
    sel = select_features(R.values)
    vi_rows.append(dict(view=f"SPLICE_{tissue}", n_qc=R.shape[1], rank=sel["rank"], n_kept=int(sel["keep"].sum()),
                        n_samples=R.shape[0]))
    print(tissue, "introns", n_raw, "clusters", clu.nunique(), vi_rows[-1], flush=True)
    if sel["keep"].sum() == 0:
        continue
    R = R.loc[:, sel["keep"]]
    mu, sd = R.mean(0), R.std(0)
    Z = (R - mu) / sd
    fids = intron_feature_id(Z.columns)
    genes = assign_genes(fids, ss, bodies)
    Z.columns = fids
    name = f"SPLICE_{tissue}"
    Z.reindex(rats.index).to_parquet(f"{OUT}/Y_{name}.parquet")
    for fid, g, m_, s_ in zip(fids, genes, mu.values, sd.values):
        sym = ens2sym.get(g) if g else None
        ft_rows.append(dict(view=name, ome="SPLICE", tissue=tissue, feature_ID=fid, gene_symbol=sym, ensembl_gene=g,
                            mean=m_, sd=s_, atac_annot=None, human_symbol=r2h.get(sym) if sym else None))

# link the source directory, then write the extended feature table and view info
for f in os.listdir(SRC):
    if f in ("features.tsv.gz", "view_info.tsv"):
        continue
    dst = os.path.join(OUT, f)
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(os.path.join(SRC, f)), dst)
ft = pd.concat([pd.read_csv(f"{SRC}/features.tsv.gz", sep="\t", low_memory=False), pd.DataFrame(ft_rows)])
ft.to_csv(f"{OUT}/features.tsv.gz", sep="\t", index=False)
vi = pd.concat([pd.read_csv(f"{SRC}/view_info.tsv", sep="\t"), pd.DataFrame(vi_rows)])
vi.to_csv(f"{OUT}/view_info.tsv", sep="\t", index=False)
sp = pd.DataFrame(ft_rows)
print("SPLICE views", sp["view"].nunique(), "features", len(sp), "with gene", sp["ensembl_gene"].notna().mean().round(3))
