"""Smoke test and timing of BMTF on the real data (gene-level ATAC)."""
import os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.bmtf import BMTF
from tmcfa.data import load_atac_gene, load_processed, replace_views
d = load_processed("data/processed_sel")
dg = replace_views(d, load_atac_gene(d, "data/processed_sel"))
t0 = time.time()
m = BMTF(K=50, burnin=60, n_samples=20, z_start=40, verbose=True)
m.fit(dg)
print("tensors", [tuple(y.shape) for y in m.Y], "time per iter", (time.time() - t0) / 80,
      "max mem GB", torch.cuda.max_memory_allocated() / 1e9, flush=True)
