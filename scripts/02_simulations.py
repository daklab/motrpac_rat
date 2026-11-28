"""Simulation study: data simulated from the tMCFA generative model using the MoTrPAC view structure,
sample sizes, covariates and view-level missingness pattern. Compares tMCFA (EM), flat MCFA (shared + view-private),
per-view factor analysis, the convex overlapping nuclear-norm model, the tensor partial VAE, and a covariate-only baseline.
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.convex import ConvexTMCFA
from tmcfa.data import holdout_masks, load_processed
from tmcfa.metrics import block_rel_err, contrast_matrix, covariate_predict, effect_corr, heldout_r2, ols_effects
from tmcfa.model_em import TMCFA
from tmcfa.pvae import fit_pvae
from tmcfa.hvae import fit_hvae
from tmcfa.mofa import fit_mofa
from tmcfa.bidifac import BIDIFACPlus
from tmcfa.bmtf import BMTF
from tmcfa.select import view_ranks
from tmcfa.simulate import simulate

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--p", type=int, default=150)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--out", default="results/simulations.tsv")
ap.add_argument("--mofa_k", type=int, default=50)
ap.add_argument("--mofa_gpu", action="store_true")
ap.add_argument("--bidifac_device", default="cpu")
ap.add_argument("--bmtf_k", type=int, default=50)
ap.add_argument("--bmtf_burnin", type=int, default=3000)
ap.add_argument("--bmtf_samples", type=int, default=1000)
ap.add_argument("--c_grid", default="0.1,0.25,0.5")
args = ap.parse_args()

real = load_processed("data/processed")
V = real.V
masks = [(m.sum(1) > 0).float()[:, None].repeat(1, args.p) for m in real.M]
C, cnames = contrast_matrix(real.covariate_names)
Ct = torch.tensor(C)
settings = [dict(noise=n, nonlinear=0.0) for n in (0.5, 1.0, 2.0)] + [dict(noise=1.0, nonlinear=0.5)]
c_grid = [float(c) for c in args.c_grid.split(",")]

done = set()
rows = []
if os.path.exists(args.out):
    prev = pd.read_csv(args.out, sep="\t")
    rows = prev.to_dict("records")
    done = set(zip(prev.noise, prev.nonlinear, prev.seed, prev.method))


def record(method, s, seed, comps, pred, eff, dt, data, truth, tr, te, contrasted=False):
    r = dict(method=method, seed=seed, time=dt, **s)
    if comps is not None:
        r.update({f"err_{k}": v for k, v in block_rel_err(comps, truth["comp"], masks).items()})
        tot_hat = [sum(comps[t][v] for t in "SOTV") for v in range(V)]
        r["err_signal"] = sum((((tot_hat[v].cpu().numpy() if torch.is_tensor(tot_hat[v]) else tot_hat[v])
                                - (truth["Ytrue"][v] - truth["Ytrue"][v].mean(0))) ** 2 * masks[v].numpy()).sum() for v in range(V)) / \
            sum((((truth["Ytrue"][v] - truth["Ytrue"][v].mean(0)) ** 2) * masks[v].numpy()).sum() for v in range(V))
    r["heldout_r2"] = heldout_r2(pred, data.Y, tr, te)
    true_eff = [truth["L"][v] @ truth["B"][truth["bs"].cols[v].numpy()] @ C for v in range(V)]
    est = [(e.detach().cpu().double().numpy() if torch.is_tensor(e) else e) for e in eff]
    est = est if contrasted else [e @ C for e in est]
    r["effect_corr"] = effect_corr(est, true_eff)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    rows.append(r)
    pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)


all_coef = list(range(real.X.shape[1]))
for s in settings:
    for seed in range(args.seeds):
        data, truth = simulate(real.ome, real.tissue, [args.p] * V, real.X, masks, k_shared=3, k_ome=2, k_tissue=2,
                               k_view=2, view_dropout=0.3, seed=100 + seed, **s)
        tr, te = holdout_masks(data, frac_views=0.15, seed=seed)
        dtr = data.with_masks(tr)
        key = lambda m: (s["noise"], s["nonlinear"], seed, m) in done

        for name, dims in [("tMCFA", (6, 3, 3, 3)), ("MCFA", (10, 0, 0, 3)), ("FA per view", (0, 0, 0, 6))]:
            if key(name):
                continue
            t0 = time.time()
            m = TMCFA(*dims).fit(dtr)
            record(name, s, seed, m.block_components(dtr) if name == "tMCFA" else None, m.predict(dtr),
                   m.effects(all_coef), time.time() - t0, data, truth, tr, te)

        if not key("Convex"):
            t0 = time.time()
            # choose c on an inner validation split of the training data
            tr2, va = holdout_masks(dtr, frac_views=0.15, seed=1000 + seed)
            d2 = data.with_masks(tr2)
            if len(c_grid) > 1:
                scores = [heldout_r2(ConvexTMCFA(c=c).fit(d2, n_iter=300).predict(), data.Y, tr2, va) for c in c_grid]
                cbest = c_grid[int(np.argmax(scores))]
            else:
                cbest = c_grid[0]
            cv = ConvexTMCFA(c=cbest).fit(dtr, n_iter=300)
            record("Convex", s, seed, cv.block_components(), cv.predict(), cv.effects(dtr, all_coef),
                   time.time() - t0, data, truth, tr, te)
            rows[-1]["c"] = cbest

        if not key("Partial VAE"):
            t0 = time.time()
            pv = fit_pvae(dtr, n_steps=4000, k_shared=6, k_ome=3, k_tissue=3, k_view=3, seed=seed, pool="ppca")
            record("Partial VAE", s, seed, pv.block_components(dtr), pv.predict(dtr), pv.effects(all_coef),
                   time.time() - t0, data, truth, tr, te)

        if not key("Partial VAE (mean pool)"):
            t0 = time.time()
            pv = fit_pvae(dtr, n_steps=4000, k_shared=6, k_ome=3, k_tissue=3, k_view=3, seed=seed, pool="mean")
            record("Partial VAE (mean pool)", s, seed, pv.block_components(dtr), pv.predict(dtr), pv.effects(all_coef),
                   time.time() - t0, data, truth, tr, te)

        if not key("Hierarchical VAE"):
            t0 = time.time()
            q = view_ranks(dtr)
            hv = fit_hvae(dtr, q, n_steps=4000, k_shared=6, k_ome=3, k_tissue=3, k_view=3, seed=seed, decoder="mlp")
            record("Hierarchical VAE", s, seed, hv.block_components(dtr), hv.predict(dtr),
                   hv.group_effects(real.covariate_names), time.time() - t0, data, truth, tr, te, contrasted=True)

        if not key("MOFA+"):
            t0 = time.time()
            mo = fit_mofa(dtr, n_factors=args.mofa_k, seed=seed, gpu=args.mofa_gpu, device="cpu")
            record("MOFA+", s, seed, mo.block_components(), mo.predict(), mo.effects(all_coef), time.time() - t0,
                   data, truth, tr, te)

        for name, mode in [("BIDIFAC+", "search"), ("BIDIFAC+ (fixed modules)", "fixed")]:
            if key(name):
                continue
            t0 = time.time()
            bd = BIDIFACPlus(modules=mode, device=args.bidifac_device).fit(dtr)
            record(name, s, seed, bd.block_components(), bd.predict(), bd.effects(dtr, all_coef), time.time() - t0,
                   data, truth, tr, te)

        if not key("BMTF"):
            # simulated views have no shared features: feature j of every view in an ome is treated as the same
            # feature, so BMTF's tissue x feature CP structure is misspecified (loadings independent across tissues)
            t0 = time.time()
            dtr.feature_ids = [[f"f{j}" for j in range(args.p)] for _ in range(V)]
            bm = BMTF(K=args.bmtf_k, burnin=args.bmtf_burnin, n_samples=args.bmtf_samples, seed=seed).fit(dtr)
            record("BMTF", s, seed, None, bm.predict(), bm.effects(all_coef), time.time() - t0, data, truth, tr, te)
            del bm
            torch.cuda.empty_cache()

        if not key("Covariates only"):
            t0 = time.time()
            pred = covariate_predict(dtr.Y, dtr.M, dtr.X)
            record("Covariates only", s, seed, None, pred, ols_effects(dtr.Y, dtr.M, dtr.X), time.time() - t0,
                   data, truth, tr, te)
