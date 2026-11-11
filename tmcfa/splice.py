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
