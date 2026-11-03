"""Container for multi-view tensor-structured data with (ome, tissue) views."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch


@dataclass
class MultiViewData:
    """Views indexed v=1..V, each an N x p_v matrix aligned on the same N samples.

    Y      : list of float tensors (N, p_v), missing entries set to 0
    M      : list of float tensors (N, p_v), 1 = observed
    ome    : list of ome labels per view
    tissue : list of tissue labels per view
    X      : (N, d) covariate matrix (first column intercept)
    """

    Y: list
    M: list
    ome: list
    tissue: list
    X: torch.Tensor
    view_names: list = None
    sample_ids: list = None
    feature_ids: list = None
    covariate_names: list = None
    extra: dict = field(default_factory=dict)

    @property
    def N(self):
        return self.X.shape[0]

    @property
    def V(self):
        return len(self.Y)

    @property
    def p(self):
        return [y.shape[1] for y in self.Y]

    @property
    def omes(self):
        return sorted(set(self.ome), key=self.ome.index)

    @property
    def tissues(self):
        return sorted(set(self.tissue), key=self.tissue.index)

    def to(self, device, dtype=torch.float32):
        f = lambda t: t.to(device=device, dtype=dtype)
        return MultiViewData([f(y) for y in self.Y], [f(m) for m in self.M], self.ome, self.tissue, f(self.X),
                             self.view_names, self.sample_ids, self.feature_ids, self.covariate_names, self.extra)

    def with_masks(self, masks):
        """Copy with replaced observation masks (data zeroed where unobserved)."""
        return MultiViewData([y * m for y, m in zip(self.Y, masks)], masks, self.ome, self.tissue, self.X,
                             self.view_names, self.sample_ids, self.feature_ids, self.covariate_names, self.extra)

    def concat(self):
        return torch.cat(self.Y, 1), torch.cat(self.M, 1)

    def view_index(self):
        """Global feature -> view index (LongTensor of length sum p_v)."""
        return torch.cat([torch.full((p,), v, dtype=torch.long) for v, p in enumerate(self.p)])


def design_matrix(rats, interaction=True):
    """Covariates chi_n: intercept, male, training group dummies (1w,2w,4w,8w), and male x group."""
    groups = ["1w", "2w", "4w", "8w"]
    cols = {"intercept": np.ones(len(rats)), "male": (rats["sex"].values == "male").astype(float)}
    for g in groups:
        cols[g] = (rats["group"].values == g).astype(float)
    if interaction:
        for g in groups:
            cols[f"male:{g}"] = cols["male"] * cols[g]
    return pd.DataFrame(cols, index=rats.index)


SEX_SPECIFIC = ("TESTES", "OVARY")


def load_processed(root, views=None, interaction=True, exclude_tissues=SEX_SPECIFIC):
    """Load output of scripts/01_prepare_data.py. Sex-specific tissues are excluded by default
    (sex is collinear with the intercept within them)."""
    import os

    rats = pd.read_csv(os.path.join(root, "rats.tsv.gz"), sep="\t", dtype={"pid": str}).set_index("pid")
    ft = pd.read_csv(os.path.join(root, "features.tsv.gz"), sep="\t", low_memory=False)
    names = list(dict.fromkeys(ft["view"])) if views is None else views
    names = [v for v in names if v.split("_", 1)[1] not in exclude_tissues]
    Y, M, ome, tissue, fids = [], [], [], [], []
    for v in names:
        df = pd.read_parquet(os.path.join(root, f"Y_{v}.parquet")).reindex(rats.index)
        a = df.values.astype(np.float32)
        m = ~np.isnan(a)
        Y.append(torch.from_numpy(np.where(m, a, 0.0)))
        M.append(torch.from_numpy(m.astype(np.float32)))
        o, t = v.split("_", 1)
        ome.append(o)
        tissue.append(t)
        fids.append(list(df.columns))
    Xd = design_matrix(rats, interaction)
    data = MultiViewData(Y, M, ome, tissue, torch.tensor(Xd.values, dtype=torch.float32), names, list(rats.index),
                         fids, list(Xd.columns))
    data.extra["rats"] = rats
    data.extra["features"] = ft[ft["view"].isin(names)]
    return data


def holdout_masks(data, frac_views=0.1, frac_entries=0.0, seed=0):
    """Split observed entries into train/test masks.

    frac_views   : fraction of observed (sample, view) pairs held out entirely (structured missingness)
    frac_entries : fraction of remaining observed entries held out at random
    """
    g = torch.Generator().manual_seed(seed)
    train, test = [], []
    for m in data.M:
        obs_rows = (m.sum(1) > 0)
        hold_row = (torch.rand(m.shape[0], generator=g) < frac_views) & obs_rows
        te = m * hold_row[:, None].float()
        if frac_entries > 0:
            r = (torch.rand(m.shape, generator=g) < frac_entries).float()
            te = torch.maximum(te, m * r)
        train.append(m - te)
        test.append(te)
    return train, test


def replace_views(data, frames, ref_masks=None):
    """Copy of data with some views replaced by other feature sets for the same animals (e.g. gene-level ATAC).

    frames    : dict view index -> DataFrame (animals x features), aligned to data.sample_ids by index
    ref_masks : optional list of masks in the original feature space; a replaced view keeps only the animals with any
                observed entry there (so held-out animal-view pairs carry over)
    """
    ref = data.M if ref_masks is None else ref_masks
    Y, M, fids = list(data.Y), list(data.M), list(data.feature_ids)
    for v, df in frames.items():
        a = df.reindex(data.sample_ids).values.astype(np.float32)
        m = ~np.isnan(a) & (ref[v].sum(1) > 0).cpu().numpy()[:, None]
        Y[v] = torch.from_numpy(np.where(m, a, 0.0))
        M[v] = torch.from_numpy(m.astype(np.float32))
        fids[v] = list(df.columns)
    return MultiViewData(Y, M, data.ome, data.tissue, data.X, data.view_names, data.sample_ids, fids,
                         data.covariate_names, data.extra)


def load_atac_gene(data, root):
    """Gene-level ATAC frames (scripts/10_atac_gene.py) for the ATAC views of data: dict view index -> DataFrame."""
    import os
    out = {}
    for v, name in enumerate(data.view_names):
        f = os.path.join(root, "atac_gene", f"Y_{name}.parquet")
        if data.ome[v] == "ATAC" and os.path.exists(f):
            out[v] = pd.read_parquet(f)
    return out
