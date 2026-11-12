"""LeafCutter intron usage: ratios from cluster counts, and intron-to-gene assignment from a GTF."""
import gzip
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


def read_numers(path):
    """Read leafcutter_perind_numers.counts.gz: rows chr:start:end:clu_<k>_<strand>, columns samples."""
    with gzip.open(path, "rt") as f:
        header = f.readline().split()
    df = pd.read_csv(path, sep=" ", skiprows=1, header=None, index_col=0)
    if len(header) == df.shape[1] + 1:  # header with a leading label for the intron column
        header = header[1:]
    df.columns = header
    df.columns = [re.sub(r"\.junc(\.gz)?$", "", c) for c in df.columns]
    return df


def intron_ratios(numers, min_den=10):
    """Intron usage ratio = intron reads / reads of all introns in its cluster, per sample.

    numers  : DataFrame (introns x samples) of junction read counts from LeafCutter.
    min_den : ratios with fewer than min_den cluster reads are set to NaN.
    Returns (ratios, cluster id per intron); ratios has the same shape as numers.
    """
    clu = numers.index.str.rsplit(":", n=1).str[1]
    den = numers.groupby(clu).transform("sum")
    R = numers / den.where(den >= min_den)
    return R, pd.Series(clu, index=numers.index)


def intron_feature_id(intron_ids):
    """chr:start:end:clu_k_<strand> -> chr:start:end:<strand> (comparable across tissues clustered separately)."""
    out = []
    for s in intron_ids:
        c, a, b, clu = s.split(":")
        out.append(f"{c}:{a}:{b}:{clu.rsplit('_', 1)[1]}")
    return out


def gtf_genes(gtf, chr_prefix="chr"):
    """Exon boundaries and gene bodies from an Ensembl GTF (1-based coordinates).

    Returns (ss, bodies): ss maps (chrom, strand, position) -> set of gene_ids for exon starts and ends;
    bodies maps (chrom, strand) -> DataFrame(start, end, gene_id, gene_name)."""
    ss = defaultdict(set)
    rows = []
    with gzip.open(gtf, "rt") as f:
        for ln in f:
            if ln[0] == "#":
                continue
            x = ln.rstrip("\n").split("\t")
            if x[2] not in ("exon", "gene"):
                continue
            chrom, a, b, strand = chr_prefix + x[0], int(x[3]), int(x[4]), x[6]
            gid = re.search(r'gene_id "([^"]+)"', x[8]).group(1)
            if x[2] == "exon":
                ss[(chrom, strand, a)].add(gid)
                ss[(chrom, strand, b)].add(gid)
            else:
                m = re.search(r'gene_name "([^"]+)"', x[8])
                rows.append((chrom, strand, a, b, gid, m.group(1) if m else None))
    g = pd.DataFrame(rows, columns=["chrom", "strand", "start", "end", "gene_id", "gene_name"])
    bodies = {k: v.reset_index(drop=True) for k, v in g.groupby(["chrom", "strand"])}
    return ss, bodies


def assign_genes(feature_ids, ss, bodies, tol=1):
    """Assign each intron (chr:start:end:strand, LeafCutter coordinates) to a gene.

    An intron's start is matched to annotated exon ends and its end to exon starts (within tol bp) on the same
    strand; the gene with most matched sites is used. Introns with no annotated splice site are assigned to the
    gene whose body contains them, if exactly one does. Returns a list of gene_ids (None if unassigned)."""
    out = []
    for fid in feature_ids:
        c, a, b, s = fid.split(":")
        a, b = int(a), int(b)
        hits = Counter()
        for pos in (a, b):
            genes = set()
            for d in range(-tol, tol + 1):
                genes |= ss.get((c, s, pos + d), set())
            hits.update(genes)
        if hits:
            out.append(hits.most_common(1)[0][0])
            continue
        g = bodies.get((c, s))
        if g is None:
            out.append(None)
            continue
        inside = g[(g["start"] <= a) & (g["end"] >= b)]
        out.append(inside["gene_id"].iloc[0] if len(inside) == 1 else None)
    return out


def add_splice_counts(data, root):
    """Copy of data for the Dirichlet-multinomial likelihood: each SPLICE view is extended by its 'other' columns
    (scripts/18_splice_counts.py; Y = 0 and M = 0 there, so they never enter the encoder or Gaussian scores), and
    data.extra["dm"] holds, per view (None for non-SPLICE views): counts (N x p_v' tensor), clu (p_v' cluster index),
    n_sel (number of selected introns, the first columns), psi_mean / psi_sd (n_sel, the standardization of Y)."""
    import os

    import torch

    from .data import MultiViewData

    ft = data.extra["features"].set_index(["view", "feature_ID"])
    Y, M, fids, dm = list(data.Y), list(data.M), list(data.feature_ids), []
    for v, name in enumerate(data.view_names):
        if data.ome[v] != "SPLICE":
            dm.append(None)
            continue
        C = pd.read_parquet(os.path.join(root, "splice_counts", f"{name}.parquet")).reindex(data.sample_ids).fillna(0)
        cl = pd.read_csv(os.path.join(root, "splice_counts", f"{name}_clusters.tsv"), sep="\t")
        p = data.p[v]
        assert list(C.columns[:p]) == list(data.feature_ids[v])
        extra = C.shape[1] - p
        Y[v] = torch.cat([data.Y[v], torch.zeros(data.N, extra)], 1)
        M[v] = torch.cat([data.M[v], torch.zeros(data.N, extra)], 1)
        fids[v] = list(C.columns)
        st = ft.loc[[(name, f) for f in data.feature_ids[v]]]
        dm.append(dict(counts=torch.tensor(C.values, dtype=torch.float32),
                       clu=torch.tensor(pd.factorize(cl["cluster"])[0], dtype=torch.long), n_sel=p,
                       psi_mean=torch.tensor(st["mean"].values, dtype=torch.float32),
                       psi_sd=torch.tensor(st["sd"].values, dtype=torch.float32)))
    out = MultiViewData(Y, M, data.ome, data.tissue, data.X, data.view_names, data.sample_ids, fids,
                        data.covariate_names, dict(data.extra))
    out.extra["dm"] = dm
    return out


def extend_masks(masks, data_dm):
    """Masks of the original views padded with zeros for the 'other' columns of the DM data."""
    import torch
    return [torch.cat([m, torch.zeros(m.shape[0], data_dm.p[v] - m.shape[1])], 1) if data_dm.p[v] > m.shape[1] else m
            for v, m in enumerate(masks)]


def add_splice_depth(data, root):
    """Copy of data with data.extra["depth"]: per view (None for non-SPLICE views) an N x p_v tensor holding, for every
    column, the junction reads of its cluster in each animal (n_nc), from scripts/18_splice_counts.py. Works for the
    standardized-ratio data and for the count data of add_splice_counts (columns matched by name). Used by TOPAZ to
    scale the encoder precision of each entry by n_nc / (n_nc + c)."""
    import os

    import torch

    from .data import MultiViewData

    depth = []
    for v, name in enumerate(data.view_names):
        if data.ome[v] != "SPLICE":
            depth.append(None)
            continue
        C = pd.read_parquet(os.path.join(root, "splice_counts", f"{name}.parquet")).reindex(data.sample_ids).fillna(0)
        cl = pd.read_csv(os.path.join(root, "splice_counts", f"{name}_clusters.tsv"), sep="\t")
        tot = C.T.groupby(cl["cluster"].values).sum().T  # N x clusters
        col_clu = dict(zip(cl["column"], cl["cluster"]))
        n = tot[[col_clu[f] for f in data.feature_ids[v]]].values
        depth.append(torch.tensor(n, dtype=torch.float32))
    out = MultiViewData(data.Y, data.M, data.ome, data.tissue, data.X, data.view_names, data.sample_ids,
                        data.feature_ids, data.covariate_names, dict(data.extra))
    out.extra["depth"] = depth
    return out
