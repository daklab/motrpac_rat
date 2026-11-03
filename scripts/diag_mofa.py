"""MOFA+ held-out diagnostics on split 0 (CPU): held-out R^2 on the fitted (top-variance) features vs all features
(projected under the ARD prior)."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.data import holdout_masks, load_processed
from tmcfa.metrics import heldout_r2
from tmcfa.mofa import fit_mofa

d = load_processed("data/processed_sel")
tr, te = holdout_masks(d, frac_views=0.15, seed=0)
dtr = d.with_masks(tr)
for maxf in [2000]:
    m = fit_mofa(dtr, n_factors=50, gpu=False, device="cpu", max_features=maxf, verbose=False)
    pred = m.predict()
    r2 = heldout_r2(pred, d.Y, tr, te, per_view=True)
    print("all features: mean per-view", np.nanmean(r2), flush=True)
    # top-variance features only (those MOFA+ was fitted on)
    r2s = []
    for v in range(d.V):
        y = d.Y[v]; mtr = tr[v] > 0
        var = ((y * tr[v]) ** 2).sum(0) / tr[v].sum(0).clamp(min=1)
        s = torch.argsort(-var)[:maxf]
        r2s.append(heldout_r2([pred[v][:, s].cpu()], [y[:, s]], [tr[v][:, s]], [te[v][:, s]]))
    print("fitted features: mean per-view", np.nanmean(r2s), flush=True)
    print("per ome", {o: round(float(np.nanmean([r for r, oo in zip(r2, d.ome) if oo == o])), 3) for o in dict.fromkeys(d.ome)})
