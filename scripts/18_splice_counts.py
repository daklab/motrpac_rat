"""Junction counts for the selected SPLICE introns (scripts/17_splice_views.py), for the Dirichlet-multinomial
likelihood in TOPAZ.

For each SPLICE view: an animals x (p_v + C_v) count matrix, whose first p_v columns are the selected introns (in the
order of Y_SPLICE_<tissue>.parquet) and whose last C_v columns hold, per cluster with a selected intron, the reads of
its other introns (omitted when no animal has any). Vials and outliers are handled as in scripts/17_splice_views.py.
Written to <root>/<out>/splice_counts/<view>.parquet, with the cluster of every column in <view>_clusters.tsv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyreadr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmcfa.splice import intron_feature_id, read_numers

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
ap.add_argument("--out", default="processed_splice")
args = ap.parse_args()

D = os.path.join(args.root, "MotrpacRatTraining6moData", "data")
L = os.path.join(args.root, "leafcutter")
OUT = os.path.join(args.root, args.out)
os.makedirs(f"{OUT}/splice_counts", exist_ok=True)
rr = lambda p: next(iter(pyreadr.read_r(p).values()))
pheno = rr(f"{D}/PHENO.rda")
vial2pid = dict(zip(pheno["viallabel"].astype(str), pheno["pid"].astype(int).astype(str)))
outliers = rr(f"{D}/OUTLIERS.rda")
outlier_vials = set(outliers["viallabel"].astype(str))
outlier_pid = set(zip(outliers["pid"].astype(int).astype(str), outliers["tissue"].str.replace("-", ""), outliers["assay"]))
rats = pd.read_csv(f"{OUT}/rats.tsv.gz", sep="\t", dtype={"pid": str}).set_index("pid")
ft = pd.read_csv(f"{OUT}/features.tsv.gz", sep="\t", low_memory=False)

for view in dict.fromkeys(ft.loc[ft["ome"] == "SPLICE", "view"]):
    tissue = view.split("_", 1)[1]
    sel = list(pd.read_parquet(f"{OUT}/Y_{view}.parquet").columns)
    numers = read_numers(os.path.join(L, tissue, "leafcutter_perind_numers.counts.gz"))
    fid = pd.Series(intron_feature_id(numers.index), index=numers.index)
    clu = pd.Series(numers.index.str.rsplit(":", n=1).str[1], index=numers.index)
    numers.index = fid.values
    clu.index = fid.values
    C = numers.T
    C = C.loc[[v not in outlier_vials and v in vial2pid for v in C.index]]
    C.index = [vial2pid[v] for v in C.index]
    C = C.loc[~C.index.duplicated()]
    C = C.drop(index=[p for p in C.index if (p, tissue, "TRNSCRPT") in outlier_pid])
    C = C.reindex(rats.index).fillna(0)
    clus = list(dict.fromkeys(clu[sel]))
    total = C.T.groupby(clu.values).sum().T[clus]
    selsum = C[sel].T.groupby(clu[sel].values).sum().T[clus]
    other = (total - selsum)
    other = other.loc[:, other.sum(0) > 0]
    other.columns = [f"other:{c}" for c in other.columns]
    out = pd.concat([C[sel], other], axis=1).astype(np.int32)
    out.to_parquet(f"{OUT}/splice_counts/{view}.parquet")
    pd.DataFrame({"column": out.columns, "cluster": list(clu[sel].values) + [c[6:] for c in other.columns]}).to_csv(
        f"{OUT}/splice_counts/{view}_clusters.tsv", sep="\t", index=False)
    print(view, "introns", len(sel), "clusters", len(clus), "other columns", other.shape[1],
          "median cluster reads", float(np.median(total.values[total.values > 0])), flush=True)
