"""Two-sample Mendelian randomization of gene expression on 87 GWAS traits, using independent fine-mapped GTEx v8 eQTL
signals as instruments (the variants of the GTEx v8 MASHR expression models: one variant per DAP-G signal cluster, with
its MASHR effect size) and the GWAS
summary statistics harmonized and imputed to GTEx v8 variants (the 87 traits of the colocalization analysis plus any
other trait files present, flagged as the extended set). Per (trait, GTEx tissue, gene), inverse-variance weighted
(IVW) z-score and Cochran's Q heterogeneity test (functions in tmcfa/genetics.py).

Output: --out (parquet) with trait, gtex_tissue, gene, n_iv, mr_z, mr_p, Q, Q_p; instruments cached next to it.
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmcfa.genetics import RAT_TO_GTEX, ivw_mr, mashr_instruments, strip_version  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True, help="GTEx v8 MASHR expression models (mashr_<tissue>.db)")
ap.add_argument("--gwas", required=True, help="directory of harmonized imputed GWAS (imputed_<trait>.txt.gz)")
ap.add_argument("--enloc", required=True, help="ENLOC results, used only to flag the 87 traits analysed elsewhere; other "
                "traits in --gwas (excluded by GTEx for deflated imputed associations) are flagged 'extended'")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--out", default="results/gwas/mr_results.parquet")
args = ap.parse_args()

ifile = os.path.join(os.path.dirname(args.out), "mr_instruments.parquet")
if os.path.exists(ifile):
    iv = pd.read_parquet(ifile)
else:
    rows = []
    for tis in sorted(set(RAT_TO_GTEX.values())):
        d = mashr_instruments(f"{args.models}/mashr_{tis}.db")
        d.insert(0, "gtex_tissue", tis)
        rows.append(d)
        print(tis, len(d), "instruments", d["gene"].nunique(), "genes", flush=True)
    iv = pd.concat(rows, ignore_index=True)
    iv["gene"] = strip_version(iv["gene"])
    iv.to_parquet(ifile)
variants = set(iv["variant_id"])
core = {os.path.basename(f).split("__PM__")[0] for f in glob.glob(f"{args.enloc}/*.enloc.rst.gz")}
traits = sorted(os.path.basename(f)[len("imputed_"):-len(".txt.gz")] for f in glob.glob(f"{args.gwas}/imputed_*.txt.gz"))


def run(trait):
    f = f"{args.gwas}/imputed_{trait}.txt.gz"
    if not os.path.exists(f):
        return None
    g = pd.read_csv(f, sep="\t", usecols=["panel_variant_id", "effect_allele", "non_effect_allele", "zscore"])
    g = g[g["panel_variant_id"].isin(variants)]
    r = ivw_mr(iv, g)
    r.insert(0, "trait_set", "gtex87" if trait in core else "extended")
    r.insert(0, "trait", trait)
    print(trait, len(r), flush=True)
    return r


with Pool(args.threads) as pool:
    res = [r for r in pool.map(run, traits) if r is not None]
out = pd.concat(res, ignore_index=True)
out.to_parquet(args.out)
print(out.groupby("trait").size().describe())
