"""Diagnose the hierarchical VAE on one held-out split: active factors, share of view-embedding variance carried by
the factors (Lambda_v Lambda_v^T vs D_v), held-out and in-sample R^2, for training variants."""
import argparse, os, sys, time, warnings
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.data import holdout_masks, load_processed
from tmcfa.hvae import fit_hvae
from tmcfa.pvae import fit_pvae
from tmcfa.metrics import heldout_r2
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--variants", default="base,ard_warmup,noard")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
d = load_processed(args.root)
vi = pd.read_csv(os.path.join(args.root, "view_info.tsv"), sep="\t").set_index("view")
q = [max(1, int(vi.loc[v, "rank"])) for v in d.view_names]
tr, te = holdout_masks(d, frac_views=0.15, seed=args.seed)
dtr = d.with_masks(tr)
VARIANTS = {
    "base": dict(),
    "ard_warmup": dict(ard_start=1500),
    "noard": dict(ard=False),
    "lam_init1": dict(ard_start=1500, lam_init=1.0),
    "vdrop0.2": dict(view_drop=0.2),
    "vdrop0.2_dprior": dict(view_drop=0.2, d_prior=(2.0, 0.05)),
    "vdrop0.2_dfix0.1": dict(view_drop=0.2, d_fixed=0.1),
    "amort": dict(encoder="ppca", view_drop=0.2, elem_drop=0.2),
    "amort_ufull": dict(encoder="ppca", view_drop=0.2, elem_drop=0.2, u_mask="full"),
    "amort_nodrop": dict(encoder="ppca"),
    "hier": dict(encoder="hier", view_drop=0.2, elem_drop=0.2),
    "hier_ufull": dict(encoder="hier", view_drop=0.2, elem_drop=0.2, u_mask="full"),
    "hier_nodrop": dict(encoder="hier"),
    "bd_nodrop": dict(encoder="hier", enc_kw=dict(residual=False)),
    "mf_nodrop": dict(encoder="hier", enc_kw=dict(residual=False, mf=True)),
    "pvae": dict(),  # partial VAE reference (view/element dropout 0.2)
    "pvae_nodrop": dict(view_drop=0.0, elem_drop=0.0),
    "tmcfa": dict(),
    "tmcfa_mf": dict(estep="mf"),
    "tmcfa_bd": dict(estep="bd"),
    "dfix0.1": dict(d_fixed=0.1),
    "dfix0.01": dict(d_fixed=0.01),
    "dprior": dict(d_prior=(2.0, 0.05)),
    "dfix0.1_kview10": dict(d_fixed=0.1, k_view=10),
}


def summary(m):
    with torch.no_grad():
        fr = []
        for v in range(len(m.p)):
            lam = (m.L[v] ** 2).sum().item()
            fr.append(lam / (lam + m.dvar(v).sum().item()))
        act = int((m.alpha < 1e3).sum().item())
    return np.mean(fr), np.median(fr), act


def cb(step, m):
    if step % 500 == 0:
        fm, fmed, act = summary(m)
        print(f"  step {step} frac_LL' mean {fm:.3f} median {fmed:.3f} active {act}/{m.bs.K} "
              f"alpha med {m.alpha.median().item():.3g}", flush=True)


for name in args.variants.split(","):
    kw = dict(VARIANTS[name])
    print(name, kw, flush=True)
    t0 = time.time()
    if name.startswith("tmcfa"):
        from tmcfa.model_em import TMCFA
        w = TMCFA(10, 5, 5, 5, estep=kw.get("estep", "exact")).fit(dtr)
    elif name.startswith("pvae"):
        w = fit_pvae(dtr, n_steps=args.steps, k_shared=10, k_ome=5, k_tissue=5, k_view=5, pool="ppca", **kw)
    else:
        w = fit_hvae(dtr, q, n_steps=args.steps, k_shared=10, k_ome=5, k_tissue=5, callback=cb,
                     **{**dict(k_view=5), **kw})
    pred = w.predict(dtr)
    pv = heldout_r2(pred, d.Y, tr, te, per_view=True)
    ins = heldout_r2(pred, d.Y, tr, tr, per_view=True)
    fm, fmed, act = summary(w.model) if name.startswith(("base", "hier", "bd", "mf", "amort", "vdrop", "dfix", "dprior", "noard", "ard", "lam")) else (np.nan, np.nan, -1)
    po = {o: round(float(np.nanmean([x for x, oo in zip(pv, d.ome) if oo == o])), 3) for o in sorted(set(d.ome))}
    print(f"{name}: heldout mean_view {np.nanmean(pv):.3f} median {np.nanmedian(pv):.3f} in-sample {np.nanmean(ins):.3f} "
          f"frac {fm:.3f} active {act} time {time.time()-t0:.0f} {po}", flush=True)
    del w; torch.cuda.empty_cache()
