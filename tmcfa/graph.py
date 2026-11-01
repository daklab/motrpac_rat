"""Guidance graph linking features of different omes measured in the same tissue that map to the same gene."""
import numpy as np
import pandas as pd

DEFAULT_PAIRS = [("TRNSCRPT", "PROT"), ("TRNSCRPT", "ATAC"), ("PROT", "PHOSPHO"), ("PROT", "ACETYL"), ("PROT", "UBIQ")]


def build_edges(features, view_names, feature_ids, pairs=DEFAULT_PAIRS, atac_promoter_only=True, max_per_gene=5):
    """Returns array (E, 3) of (global index i, global index j, sign=+1).

    features: table with columns view, feature_ID, gene_symbol, atac_annot
    feature_ids: list over views of feature ID lists in model order."""
    off = np.cumsum([0] + [len(f) for f in feature_ids])
    ft = features.set_index(["view", "feature_ID"])
    tabs = {}
    for v, name in enumerate(view_names):
        sub = ft.loc[name].reindex(feature_ids[v])
        df = pd.DataFrame({"g": sub["gene_symbol"].values, "idx": off[v] + np.arange(len(feature_ids[v]))})
        if name.startswith("ATAC") and atac_promoter_only:
            df = df[sub["atac_annot"].astype(str).str.startswith("Promoter").values]
        tabs[name] = df.dropna(subset=["g"])
    edges = []
    for a, b in pairs:
        for name_a in view_names:
            o, t = name_a.split("_", 1)
            if o != a or f"{b}_{t}" not in tabs:
                continue
            ga = tabs[name_a].groupby("g").head(max_per_gene)
            gb = tabs[f"{b}_{t}"].groupby("g").head(max_per_gene)
            m = ga.merge(gb, on="g")
            edges.append(np.stack([m["idx_x"].values, m["idx_y"].values, np.ones(len(m))], 1))
    return np.concatenate(edges) if edges else np.zeros((0, 3))
