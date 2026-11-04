"""Gene set enrichment of feature-level scores (factor loadings, model-implied effects) via preranked GSEA."""
import json
import os

import numpy as np
import pandas as pd

LIBRARIES = ["MSigDB_Hallmark_2020", "GO_Biological_Process_2023", "Reactome_2022", "KEGG_2021_Human"]


def load_gene_sets(cache_dir, libraries=LIBRARIES):
    import gseapy

    os.makedirs(cache_dir, exist_ok=True)
    out = {}
    for lib in libraries:
        f = os.path.join(cache_dir, f"{lib}.json")
        if not os.path.exists(f):
            json.dump(gseapy.get_library(lib), open(f, "w"))
        out[lib] = json.load(open(f))
    return out


def collapse_to_genes(scores, genes, how="maxabs"):
    """scores, genes: aligned arrays (features). Returns pd.Series indexed by gene."""
    df = pd.DataFrame({"s": np.asarray(scores, dtype=float), "g": genes}).dropna()
    if how == "mean":
        return df.groupby("g")["s"].mean()
    idx = df.groupby("g")["s"].apply(lambda x: x.abs().idxmax())
    return df.loc[idx.values].set_index("g")["s"]


def prerank(scores, gene_sets, min_size=15, max_size=500, permutations=2000, seed=0, threads=8):
    """scores: pd.Series gene -> score. gene_sets: dict name -> list of genes. Returns tidy results table."""
    import gseapy

    rnk = scores.sort_values(ascending=False)
    rnk = rnk[~rnk.index.duplicated()]
    res = gseapy.prerank(rnk=rnk, gene_sets=gene_sets, min_size=min_size, max_size=max_size,
                         permutation_num=permutations, seed=seed, threads=threads, outdir=None, verbose=False)
    df = res.res2d.copy()
    df = df.rename(columns={"Term": "term", "NES": "nes", "NOM p-val": "pval", "FDR q-val": "fdr", "Lead_genes": "leading_edge"})
    for c in ["nes", "pval", "fdr", "ES"]:
        if c in df:
            df[c] = df[c].astype(float)
    return df[["term", "ES", "nes", "pval", "fdr", "leading_edge"]].sort_values("pval")


def prerank_all(scores, libraries, **kw):
    rows = []
    for lib, gs in libraries.items():
        r = prerank(scores, gs, **kw)
        r.insert(0, "library", lib)
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def ortholog_mapper(pkg_data_dir):
    """Returns f(view, feature_ids) -> array of human ortholog symbols (NaN if unmapped), using the MoTrPAC feature-to-gene
    and rat-to-human maps. RNA features are Ensembl genes; protein/PTM feature IDs fall back to their accession without
    the site suffix."""
    import pyreadr
    rd = lambda f: next(iter(pyreadr.read_r(os.path.join(pkg_data_dir, f)).values()))
    f2g = rd("FEATURE_TO_GENE.rda")
    r2h = rd("RAT_TO_HUMAN_GENE.rda").drop_duplicates("RAT_SYMBOL").set_index("RAT_SYMBOL")["HUMAN_ORTHOLOG_SYMBOL"]
    fid2sym = f2g.dropna(subset=["feature_ID", "gene_symbol"]).drop_duplicates("feature_ID").set_index("feature_ID")["gene_symbol"]
    ens2sym = f2g.dropna(subset=["ensembl_gene", "gene_symbol"]).drop_duplicates("ensembl_gene").set_index("ensembl_gene")["gene_symbol"]

    def f(view, fids):
        fids = pd.Series(fids)
        if view.startswith("TRNSCRPT"):
            sym = fids.map(ens2sym)
        else:
            base = fids.where(fids.isin(fid2sym.index), fids.str.replace(r"_[A-Za-z0-9]+$", "", regex=True))
            sym = base.map(fid2sym)
        return sym.map(r2h).values
    return f
