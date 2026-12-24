"""Overlap of rat training effects with human complex-trait genetics through GTEx v8 eQTLs.

Inputs are the GTEx GWAS subgroup results (Barbeira et al. 2021, Genome Biol): ENLOC regional colocalization
probabilities, coloc posterior probabilities (computed with ENLOC-derived priors) and S-PrediXcan (MASHR models) z-scores,
for 87 traits x 49 tissues. Rat genes are mapped to human genes through one-to-one orthologs.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

# rat MoTrPAC tissue -> closest GTEx v8 tissue. BAT (no GTEx counterpart) -> visceral adipose; vena cava -> aorta.
RAT_TO_GTEX = {
    "ADRNL": "Adrenal_Gland", "BAT": "Adipose_Visceral_Omentum", "BLOOD": "Whole_Blood", "COLON": "Colon_Transverse",
    "CORTEX": "Brain_Cortex", "HEART": "Heart_Left_Ventricle", "HIPPOC": "Brain_Hippocampus",
    "HYPOTH": "Brain_Hypothalamus", "KIDNEY": "Kidney_Cortex", "LIVER": "Liver", "LUNG": "Lung",
    "SKMGN": "Muscle_Skeletal", "SKMVL": "Muscle_Skeletal", "SMLINT": "Small_Intestine_Terminal_Ileum",
    "SPLEEN": "Spleen", "VENACV": "Artery_Aorta", "WATSC": "Adipose_Subcutaneous",
}


def strip_version(ids):
    return pd.Series(ids).astype(str).str.replace(r"\.\d+$", "", regex=True).values


def one_to_one_orthologs(pkg_data_dir):
    """Rat Ensembl gene -> human Ensembl gene (unversioned) and symbol, keeping pairs that are one-to-one."""
    import pyreadr
    r2h = next(iter(pyreadr.read_r(os.path.join(pkg_data_dir, "RAT_TO_HUMAN_GENE.rda")).values()))
    r2h = r2h.dropna(subset=["RAT_ENSEMBL_ID", "HUMAN_ORTHOLOG_ENSEMBL_ID"])
    r2h = r2h.assign(human_gene=strip_version(r2h["HUMAN_ORTHOLOG_ENSEMBL_ID"]))
    r2h = r2h[["RAT_ENSEMBL_ID", "human_gene", "HUMAN_ORTHOLOG_SYMBOL"]].drop_duplicates(["RAT_ENSEMBL_ID", "human_gene"])
    r2h = r2h[~r2h["RAT_ENSEMBL_ID"].duplicated(keep=False) & ~r2h["human_gene"].duplicated(keep=False)]
    return r2h.rename(columns={"RAT_ENSEMBL_ID": "rat_gene", "HUMAN_ORTHOLOG_SYMBOL": "human_symbol"}).reset_index(drop=True)


def _parse_name(path, prefix):
    base = os.path.basename(path)
    base = re.sub(r"\.(enloc\.rst\.gz|csv|txt\.gz|tsv\.gz|txt)$", "", base)
    base = base[len(prefix):] if base.startswith(prefix) else base
    trait, tissue = base.split("__PM__")
    return trait, tissue


def read_enloc(path):
    """Max regional colocalization probability per gene over GWAS loci."""
    d = pd.read_csv(path, sep=r"\s+")
    d["gene"] = strip_version(d["molecular_qtl_trait"])
    return d.groupby("gene")["locus_rcp"].max()


def read_spredixcan(path):
    d = pd.read_csv(path, usecols=["gene", "zscore"])
    d["gene"] = strip_version(d["gene"])
    return d.dropna().drop_duplicates("gene").set_index("gene")["zscore"]


def load_genetics(enloc_dir, spredixcan_dir, tissues, coloc_dir=None, traits=None):
    """Long table (trait, gtex_tissue, gene, rcp, z[, pp4]) for the requested GTEx tissues. Genes absent from the ENLOC
    file of a trait-tissue pair (not near a GWAS locus with eQTL data) get rcp NaN."""
    rows = []
    for f in sorted(glob.glob(os.path.join(enloc_dir, "*.enloc.rst.gz"))):
        trait, tissue = _parse_name(f, "")
        if tissue not in tissues or (traits is not None and trait not in traits):
            continue
        rcp = read_enloc(f)
        sp = os.path.join(spredixcan_dir, f"spredixcan_igwas_gtexmashrv8_{trait}__PM__{tissue}.csv")
        z = read_spredixcan(sp) if os.path.exists(sp) else pd.Series(dtype=float)
        d = pd.concat([rcp.rename("rcp"), z.rename("z")], axis=1)
        if coloc_dir is not None:
            cf = os.path.join(coloc_dir, f"{trait}__PM__{tissue}.txt.gz")
            if os.path.exists(cf):
                d = d.join(read_coloc(cf).rename("pp4"), how="left")
        d.index.name = "gene"
        d = d.reset_index()
        d.insert(0, "gtex_tissue", tissue)
        d.insert(0, "trait", trait)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def read_coloc(path):
    """Max coloc PP4 (shared causal variant) per gene."""
    d = pd.read_csv(path, sep=r"\s+")
    gcol = [c for c in d.columns if c.lower() in ("gene_id", "gene", "molecular_qtl_trait")][0]
    pcol = [c for c in d.columns if c.lower() in ("p4", "pp4", "pp.h4.abf", "pp_h4")][0]
    d["gene"] = strip_version(d[gcol])
    return d.groupby("gene")[pcol].max()


def auc(score, case):
    """Mann-Whitney AUC of score for cases vs controls, with two-sided p-value."""
    score, case = np.asarray(score, float), np.asarray(case, bool)
    ok = np.isfinite(score)
    a, b = score[ok & case], score[ok & ~case]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, len(a)
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return u / (len(a) * len(b)), p, len(a)


def adjusted_enrichment(score, case, covar):
    """Logistic regression of colocalization status on the rank-normalized score, adjusting for a rank-normalized
    covariate (e.g. communality). Returns (coefficient, z, p) for the score."""
    import statsmodels.api as sm
    d = pd.DataFrame(dict(s=score, c=covar, y=case)).dropna()
    if d["y"].sum() < 5:
        return np.nan, np.nan, np.nan
    X = sm.add_constant(np.column_stack([stats.rankdata(d["s"]) / len(d), stats.rankdata(d["c"]) / len(d)]))
    try:
        f = sm.Logit(d["y"].astype(float).values, X).fit(disp=0)
    except Exception:
        return np.nan, np.nan, np.nan
    return f.params[1], f.tvalues[1], f.pvalues[1]


def quantile_within(df, col, by):
    """Rank-normalize a column to (0, 1) within groups."""
    return df.groupby(by)[col].rank(pct=True)


def direction_permutation(pairs, effect, n_perm=10000, seed=0):
    """Concordance between rat training effect and genetically predicted trait effect of expression.

    pairs: DataFrame with columns gene, tissue (rat), sign_z (sign of S-PrediXcan z: +1 if higher predicted expression
    raises the trait). effect: DataFrame genes x rat tissues of training effects (rank-normalized to [-1, 1] within
    tissue). Statistic: mean over pairs of effect[gene, tissue] * sign_z. Null: permute gene labels of the effect
    matrix jointly across tissues (keeps cross-tissue correlation of a gene's effects and the per-tissue distribution).
    Returns (statistic, two-sided permutation p, null mean, null sd, number of pairs with a measured effect)."""
    genes = effect.index.values
    gi = pd.Index(genes).get_indexer(pairs["gene"].values)
    ti = pd.Index(effect.columns).get_indexer(pairs["tissue"].values)
    ok = (gi >= 0) & (ti >= 0)
    gi, ti, s = gi[ok], ti[ok], pairs["sign_z"].values[ok].astype(float)
    E = effect.values
    with np.errstate(all="ignore"):
        obs = np.nanmean(E[gi, ti] * s)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for b in range(n_perm):
        perm = rng.permutation(len(genes))
        v = E[perm[gi], ti] * s
        null[b] = v[np.isfinite(v)].mean() if np.isfinite(v).any() else np.nan
    null = null[np.isfinite(null)]  # draws where no permuted gene is measured in the paired tissue
    n_obs = int(np.isfinite(E[gi, ti]).sum())
    if n_obs == 0 or len(null) < n_perm // 2:
        return obs, np.nan, np.nan, np.nan, n_obs
    p = (np.sum(np.abs(null - null.mean()) >= abs(obs - null.mean())) + 1) / (len(null) + 1)
    return obs, p, null.mean(), null.std(), n_obs


def mashr_instruments(db):
    """Independent cis-eQTL instruments from a GTEx v8 MASHR expression model (SQLite): one fine-mapped variant per DAP-G
    signal cluster, with its MASHR effect (slope) of eff_allele on normalized expression."""
    import sqlite3
    with sqlite3.connect(db) as c:
        w = pd.read_sql("select gene, varID as variant_id, ref_allele, eff_allele, weight as slope from weights", c)
    return w


def ivw_mr(iv, gwas):
    """Inverse-variance weighted MR on the z scale. iv: instruments (gtex_tissue, gene, variant_id, ref_allele, eff_allele,
    slope), slope the effect of eff_allele on expression. gwas: panel_variant_id, effect_allele, zscore. With b_k the
    eQTL effect and z_k the GWAS z-score of instrument k (aligned to the same allele), the IVW z-score is
    Z = sum_k b_k z_k / sqrt(sum_k b_k^2) and Cochran's Q = sum_k z_k^2 - Z^2 on K - 1 degrees of freedom.
    Uncertainty in b_k and LD between instruments are ignored."""
    d = iv.merge(gwas, left_on="variant_id", right_on="panel_variant_id")
    sgn = np.where(d["effect_allele"] == d["eff_allele"], 1.0, np.where(d["effect_allele"] == d["ref_allele"], -1.0, np.nan))
    d["z"] = d["zscore"] * sgn
    d = d.dropna(subset=["z"])
    d["bz"], d["bb"], d["zz"] = d["slope"] * d["z"], d["slope"] ** 2, d["z"] ** 2
    a = d.groupby(["gtex_tissue", "gene"]).agg(n_iv=("z", "size"), bz=("bz", "sum"), bb=("bb", "sum"),
                                               zz=("zz", "sum")).reset_index()
    a["mr_z"] = a["bz"] / np.sqrt(a["bb"])
    a["mr_p"] = 2 * stats.norm.sf(np.abs(a["mr_z"]))
    a["Q"] = (a["zz"] - a["mr_z"] ** 2).clip(lower=0)
    a["Q_p"] = np.where(a["n_iv"] > 1, stats.chi2.sf(a["Q"], (a["n_iv"] - 1).clip(lower=1)), np.nan)
    return a.drop(columns=["bz", "bb", "zz"])
