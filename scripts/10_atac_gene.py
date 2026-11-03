"""Gene-level chromatin accessibility from ATAC-seq peaks, for tensor models that need features matched across
tissues (BMTF). Each peak is assigned to its nearest gene (ChIPseeker annotation); peaks within the gene body or
up to --tss_up bp upstream of the TSS (strand-aware) are summed on the linear scale (normalized log2 counts) and the
gene-level value is log2(1 + sum). Genes with too few observed animals are dropped; values are standardized per gene.

Outputs (<root>/<out>/): Y_ATAC_<tissue>.parquet (animals x Ensembl genes), genes.tsv.gz (peaks per gene and tissue).
"""
import argparse
import os
import re
import warnings

import numpy as np
import pandas as pd
import pyreadr

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
ap.add_argument("--out", default="processed_sel/atac_gene")
ap.add_argument("--tss_up", type=int, default=1000)
ap.add_argument("--min_peaks", type=int, default=1)
args = ap.parse_args()
D = os.path.join(args.root, "MotrpacRatTraining6moData", "data")
X = os.path.join(args.root, "extdata")
OUT = os.path.join(args.root, args.out)
os.makedirs(OUT, exist_ok=True)
rr = lambda p: next(iter(pyreadr.read_r(p).values()))

pheno = rr(f"{D}/PHENO.rda")
vial2pid = dict(zip(pheno["viallabel"].astype(str), pheno["pid"].astype(int).astype(str)))
outlier_vials = set(rr(f"{D}/OUTLIERS.rda")["viallabel"].astype(str))
keep_pids = set(pd.read_csv(os.path.join(args.root, "processed_sel", "rats.tsv.gz"), sep="\t", dtype={"pid": str})["pid"])

a = rr(f"{X}/ATAC_FEATURE_ANNOT.rda").set_index("feature_ID")
plus = a["geneStrand"].astype(str).isin(["1", "+"])
lo = np.where(plus, a["geneStart"] - args.tss_up, a["geneStart"])
hi = np.where(plus, a["geneEnd"], a["geneEnd"] + args.tss_up)
in_gene = (a["end"] >= lo) & (a["start"] <= hi)
peak2gene = a.loc[in_gene & a["ensembl_gene"].notna(), "ensembl_gene"]
print("peaks in TSS + body of their nearest gene:", len(peak2gene), "of", len(a), flush=True)

stats = []
for f in sorted(os.listdir(X)):
    m = re.match(r"ATAC_([A-Z]+)_NORM_DATA\.rda", f)
    if not m:
        continue
    tissue = m.group(1)
    df = rr(f"{X}/{f}").set_index("feature_ID")
    cols = [c for c in df.columns if c not in {"feature", "tissue", "assay", "dataset"}]
    df = df[cols]
    df = df.loc[df.index.intersection(peak2gene.index)]
    lin = np.exp2(df.astype(float))
    g = lin.groupby(peak2gene.reindex(lin.index).values)
    agg, npk = g.sum(min_count=1), g.size()
    agg = agg.loc[npk[npk >= args.min_peaks].index]
    Y = np.log2(1 + agg).T
    Y = Y.loc[[c not in outlier_vials for c in Y.index]]
    Y.index = [vial2pid[c] for c in Y.index]
    Y = Y.loc[~Y.index.duplicated()]
    Y = Y.loc[[p for p in Y.index if p in keep_pids]]
    Y = Y.loc[:, (Y.notna().mean(0) >= 0.8) & (Y.std(0) > 1e-8)]
    Y = (Y - Y.mean(0)) / Y.std(0)
    Y.to_parquet(f"{OUT}/Y_ATAC_{tissue}.parquet")
    stats.append(pd.DataFrame({"tissue": tissue, "ensembl_gene": npk.index, "n_peaks": npk.values}))
    print(tissue, Y.shape, flush=True)
pd.concat(stats).to_csv(f"{OUT}/genes.tsv.gz", sep="\t", index=False)
