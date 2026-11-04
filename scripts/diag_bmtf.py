"""BMTF held-out diagnostics on real split 0 (gene-level ATAC): trace of scales and per-ome held-out R^2."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.bmtf import BMTF
from tmcfa.data import holdout_masks, load_atac_gene, load_processed, replace_views
from tmcfa.metrics import heldout_r2

dtype = torch.float64 if "--f64" in sys.argv else torch.float32
d = load_processed("data/processed_sel")
ag = load_atac_gene(d, "data/processed_sel")
dg = replace_views(d, ag)
tr, te = holdout_masks(d, frac_views=0.15, seed=0)
gm = lambda masks: [(masks[v].sum(1) > 0).float()[:, None] * dg.M[v] if v in ag else masks[v] for v in range(d.V)]
trs, tes = gm(tr), gm(te)
m = BMTF(K=50, burnin=600, n_samples=100, z_start=300, verbose=True, dtype=dtype).fit(dg.with_masks(trs))
pred = m.predict()
r2 = heldout_r2(pred, dg.Y, trs, tes, per_view=True)
print("mean per-view", np.nanmean(r2))
print("per ome", {o: round(float(np.nanmean([r for r, oo in zip(r2, d.ome) if oo == o])), 3) for o in dict.fromkeys(d.ome)})
worst = np.argsort(r2)[:5]
print("worst views", [(d.view_names[v], round(float(r2[v]), 1)) for v in worst])
