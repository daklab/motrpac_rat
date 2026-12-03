"""Real-data benchmarks on MoTrPAC PASS1B.

1. Held-out view prediction: 15% of observed (rat, view) pairs masked, 5 random splits. Per-view R^2.
2. Training-effect estimation under structured missingness: for a set of target omes, the data of half of the
   animals (split within sex x group) is hidden in every target view (these animals keep their other views).
   Sex-specific training effects estimated by each method are compared with per-feature OLS effects computed on
   the hidden half only, which has noise independent of the training data.
"""
import argparse
import os
import sys
import time
import re
import warnings

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.convex import ConvexTMCFA
from tmcfa.bidifac import BIDIFACPlus
from tmcfa.bmtf import BMTF
from tmcfa.data import holdout_masks, load_atac_gene, load_processed, replace_views
from tmcfa.graph import build_edges
from tmcfa.metrics import contrast_matrix, covariate_predict, heldout_mae, heldout_r2, ols_effects
from tmcfa.model_em import TMCFA, build_graph
from tmcfa.pvae import fit_pvae
from tmcfa.mofa import fit_mofa
from tmcfa.hvae import fit_hvae
from tmcfa.splice import add_splice_counts, add_splice_depth, extend_masks

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--splits", type=int, default=5)
ap.add_argument("--c", type=float, default=0.1)
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--tag", default="sel", help="suffix for output tables")
ap.add_argument("--methods", default="tMCFA,MCFA,FA per view,Convex,Partial VAE,Hierarchical VAE")
ap.add_argument("--gamma", type=float, default=10.0)
ap.add_argument("--bmtf_k", type=int, default=50)
ap.add_argument("--bmtf_burnin", type=int, default=3000)
ap.add_argument("--bmtf_samples", type=int, default=1000)
ap.add_argument("--mofa_k", type=int, default=50)
ap.add_argument("--pvae_steps", type=int, default=3000)
ap.add_argument("--task", default="both")
ap.add_argument("--effect_splits", type=int, default=2)
ap.add_argument("--targets", default="PROT,PHOSPHO,TRNSCRPT", help="omes whose views are hidden for half of the animals")
args = ap.parse_args()
os.makedirs("results", exist_ok=True)

d = load_processed(args.root)
use = args.methods.split(",")
G = build_graph(build_edges(d.extra["features"], d.view_names, d.feature_ids), d.p) if "tMCFA + graph" in use else None
vi_path = os.path.join(args.root, "view_info.tsv")
if os.path.exists(vi_path):  # per-view latent dimension for the hierarchical model: signal rank (MP)
    vi = pd.read_csv(vi_path, sep="\t").set_index("view")
    q = [max(1, int(vi.loc[v, "rank"])) for v in d.view_names]
else:
    q = [min(20, p) for p in d.p]
C, cnames = contrast_matrix(d.covariate_names)
all_coef = list(range(d.X.shape[1]))


def methods():
    cand = {
        "tMCFA": lambda x: TMCFA(10, 5, 5, 5).fit(x),
        "tMCFA + graph": lambda x: TMCFA(10, 5, 5, 5, graph=G, gamma=args.gamma).fit(x),
        "MCFA": lambda x: TMCFA(10, 0, 0, 5).fit(x),
        "FA per view": lambda x: TMCFA(0, 0, 0, 5).fit(x),
        "Convex": lambda x: ConvexTMCFA(c=args.c).fit(x, n_iter=300),
        "Partial VAE": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5, k_view=5,
                                          pool="ppca", ppca_iters=None),
        "Partial VAE (no dropout)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                       k_view=5, pool="ppca", ppca_iters=None, view_drop=0.0,
                                                       elem_drop=0.0),
        "Partial VAE (view ARD)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                     k_view=5, pool="ppca", ppca_iters=None, ard="view"),
        "Partial VAE (tempered)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                     k_view=5, pool="ppca", ppca_iters=None, pool_temper=True),
        "Partial VAE (PPCA + mean pool)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5,
                                                             k_tissue=5, k_view=5, pool="ppca+mean", ppca_iters=None),
        "Partial VAE (mean pool + view ARD)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5,
                                                                k_tissue=5, k_view=5, pool="mean", ard="view"),
        "Partial VAE (view drop 0.4)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5,
                                                          k_tissue=5, k_view=5, pool="ppca", ppca_iters=None,
                                                          view_drop=0.4),
        "Partial VAE (view drop 0.5)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5,
                                                          k_tissue=5, k_view=5, pool="ppca", ppca_iters=None,
                                                          view_drop=0.5),
        "Partial VAE (view drop 0.6)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5,
                                                          k_tissue=5, k_view=5, pool="ppca", ppca_iters=None,
                                                          view_drop=0.6),
        "Partial VAE (own view)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                     k_view=5, pool="ppca", ppca_iters=None, own_view=True),
        "Partial VAE (Laplace)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                    k_view=5, pool="ppca", ppca_iters=None, lik="laplace"),
        "Partial VAE (Student-t)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                      k_view=5, pool="ppca", ppca_iters=None, lik="t"),
        "Partial VAE (mean pool)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                      k_view=5, pool="mean"),
        "Partial VAE (DM splice)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                      k_view=5, pool="ppca", ppca_iters=None),
        "Partial VAE (no depth)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                     k_view=5, pool="ppca", ppca_iters=None),
        "Partial VAE (depth)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                                  k_view=5, pool="ppca", ppca_iters=None),
        "Partial VAE (DM splice + depth)": lambda x: fit_pvae(x, n_steps=args.pvae_steps, k_shared=10, k_ome=5,
                                                             k_tissue=5, k_view=5, pool="ppca", ppca_iters=None),
        "MOFA+": lambda x: fit_mofa(x, n_factors=args.mofa_k, seed=0, gpu=True, verbose=True),
        "BIDIFAC+": lambda x: BIDIFACPlus(modules="search").fit(x),
        "BIDIFAC+ (fixed modules)": lambda x: BIDIFACPlus(modules="fixed").fit(x),
        "BMTF": lambda x: BMTF(K=args.bmtf_k, burnin=args.bmtf_burnin, n_samples=args.bmtf_samples).fit(x),
        "tMCFA (decoupled E-step)": lambda x: TMCFA(10, 5, 5, 5, estep="bd").fit(x),
        "Hierarchical VAE (decoupled)": lambda x: fit_hvae(x, q, n_steps=args.pvae_steps, k_shared=10, k_ome=5,
                                                           k_tissue=5, k_view=5, encoder="hier",
                                                           enc_kw=dict(residual=False)),
        "Hierarchical VAE": lambda x: fit_hvae(x, q, n_steps=args.pvae_steps, k_shared=10, k_ome=5, k_tissue=5,
                                               k_view=5, decoder="mlp"),
    }
    for name in use:
        yield name, cand[name]


def predict(name, m, x):
    return m.predict() if name == "Convex" else m.predict(x)


# BMTF needs features matched across tissues: ATAC enters as gene-level accessibility (scored in that space)
atac_gene = load_atac_gene(d, args.root) if "BMTF" in use else {}
d_gene = replace_views(d, atac_gene) if atac_gene else d


# Splicing views. TOPAZ ("Partial VAE" and its PPCA ablations) scales the encoder precision of SPLICE entries by
# cluster read depth (add_splice_depth); "(no depth)" omits this, mean pooling has no precisions. "(DM splice)" uses
# the Dirichlet-multinomial count likelihood without depth, "(DM splice + depth)" with it. "(depth)": earlier name
# of the depth model in runs where "Partial VAE" had no depth weighting (tag splice).
DM, DM_DEP, DEP, NODEP = ("Partial VAE (DM splice)", "Partial VAE (DM splice + depth)", "Partial VAE (depth)",
                          "Partial VAE (no depth)")
has_splice = "SPLICE" in d.ome
d_dm = add_splice_counts(d, args.root) if {DM, DM_DEP} & set(use) else None
d_dep = add_splice_depth(d, args.root) if has_splice and any(n.startswith("Partial VAE") for n in use) else None
own_data = {}
for name in use:
    if not has_splice or not name.startswith("Partial VAE") or name == NODEP or name.startswith("Partial VAE (mean pool"):
        continue
    if name == DM:
        own_data[name] = d_dm
    elif name == DM_DEP:
        own_data[name] = add_splice_depth(d_dm, args.root)
    elif name == "Partial VAE" and args.tag == "splice":  # earlier runs: no depth weighting
        continue
    else:
        own_data[name] = d_dep


def _slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def save_run(kind, name, split, m=None, arrays=None, target=None):
    """Per-run outputs under results/runs/<tag>/<kind>/: model parameters (<run>.model.safetensors, for models with a
    state_dict) and arrays (<run>.safetensors: held-out predictions or effect estimates)."""
    d_ = os.path.join("results", "runs", args.tag, kind)
    os.makedirs(d_, exist_ok=True)
    run = _slug(name) + (f"_{target}" if target else "") + f"_split{split}"
    if m is not None and hasattr(m, "state_dict"):
        try:
            save_file(m.state_dict(), os.path.join(d_, f"{run}.model.safetensors"))
        except Exception as ex:  # keep the benchmark running if a model's parameters cannot be serialized
            print("checkpoint not saved:", name, ex, flush=True)
    if arrays:
        save_file({k: torch.as_tensor(a).detach().cpu().float().contiguous() if not k.endswith(":rows")
                   else torch.as_tensor(a).long().contiguous() for k, a in arrays.items()},
                  os.path.join(d_, f"{run}.safetensors"))


def heldout_arrays(pred, tes, names):
    """Predictions at the animals with held-out entries of each view: '<view>' (n_v x p_v) and '<view>:rows'."""
    out = {}
    for v, (p_, te) in enumerate(zip(pred, tes)):
        rows = torch.nonzero(torch.as_tensor(te).sum(1) > 0)[:, 0].cpu()
        if len(rows):
            out[names[v]] = torch.as_tensor(p_).detach().cpu()[rows]
            out[f"{names[v]}:rows"] = rows
    return out


def gene_masks(masks):
    """Carry animal-view masks over to the gene-level ATAC views."""
    return [(masks[v].sum(1) > 0).float()[:, None] * d_gene.M[v] if v in atac_gene else masks[v] for v in range(d.V)]


def effects(name, m, x):
    if name.startswith(("Convex", "BIDIFAC")):
        e = m.effects(x, all_coef)
    elif name.startswith(("Partial VAE", "Hierarchical VAE")):  # decode-based (handles nonlinear decoders); columns as C
        return [t.detach().cpu().double().numpy() for t in m.group_effects(x.covariate_names)]
    else:
        e = m.effects(all_coef)
    return [t.detach().cpu().double().numpy() @ C for t in e]


# ---------------------------------------------------------------- 1. held-out views
if args.task in ("both", "heldout"):
    out = f"results/real_heldout_{args.tag}.tsv"
    rows = pd.read_csv(out, sep="\t").to_dict("records") if os.path.exists(out) else []
    done = {(r["method"], r["split"]) for r in rows}
    for s in range(args.splits):
        tr, te = holdout_masks(d, frac_views=0.15, seed=s)
        dtr = d.with_masks(tr)
        cands = list(methods()) + [("Covariates only", None)]
        if atac_gene:  # reference for BMTF's gene-level ATAC scores
            cands.append(("Covariates only (gene-level ATAC)", None))
        for name, fn in cands:
            if (name, s) in done:
                continue
            t0 = time.time()
            dd, trs, tes, dtrs = d, tr, te, dtr
            if name in ("BMTF", "Covariates only (gene-level ATAC)"):
                trs, tes = gene_masks(tr), gene_masks(te)
                dd, dtrs = d_gene, d_gene.with_masks(trs)
            elif name in own_data:
                dd = own_data[name]
                trs, tes = extend_masks(tr, dd), extend_masks(te, dd)
                dtrs = dd.with_masks(trs)
            if fn is None:
                pred = covariate_predict(dtrs.Y, dtrs.M, dtrs.X)
            else:
                m = fn(dtrs)
                pred = predict(name, m, dtrs)
            r2v = heldout_r2(pred, dd.Y, trs, tes, per_view=True)
            tot = heldout_r2(pred, dd.Y, trs, tes)
            maev = heldout_mae(pred, dd.Y, tes, per_view=True)
            mae_tot = heldout_mae(pred, dd.Y, tes)
            for v, val in enumerate(r2v):
                rows.append(dict(method=name, split=s, view=d.view_names[v], ome=d.ome[v], tissue=d.tissue[v],
                                 r2=val, r2_pooled=tot, mae=maev[v], mae_pooled=mae_tot, time=time.time() - t0,
                                 space="gene" if (dd is d_gene and v in atac_gene) else "feature"))
            print(name, s, round(tot, 4), round(float(np.nanmean(r2v)), 4), round(time.time() - t0, 1), flush=True)
            save_run("heldout", name, s, m=None if fn is None else m, arrays=heldout_arrays(pred, tes, d.view_names))
            pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
            del pred
            m = None
            torch.cuda.empty_cache()

# ---------------------------------------------------------------- 2. effect estimation
if args.task in ("both", "effects"):
    out = f"results/real_effects_{args.tag}.tsv"
    rows = pd.read_csv(out, sep="\t").to_dict("records") if os.path.exists(out) else []
    done = {(r["method"], r["split"], r["target"]) for r in rows}
    rats = d.extra["rats"]
    for target in args.targets.split(","):
        tv = [v for v in range(d.V) if d.ome[v] == target]
        for s in range(args.effect_splits):
            # split animals in half within each sex x group cell; target views of one half are hidden,
            # effects estimated from the remaining data are compared with OLS effects on the hidden half
            rng = np.random.default_rng(500 + s)
            hide = np.zeros(d.N, dtype=bool)
            for _, idx in rats.reset_index().groupby(["sex", "group"]).groups.items():
                idx = rng.permutation(np.asarray(idx))
                hide[idx[: len(idx) // 2 + rng.integers(0, 2) * (len(idx) % 2)]] = True
            hide = torch.tensor(hide)
            masks = [m * (~hide)[:, None].float() if v in tv else m for v, m in enumerate(d.M)]
            dsub = d.with_masks(masks)
            hmask = [m * hide[:, None].float() for m in d.M]
            full = [e @ C for e in ols_effects([y * m for y, m in zip(d.Y, hmask)], hmask, d.X)]
            for name, fn in list(methods()) + [("OLS (subsample)", None)]:
                if (name, s, target) in done:
                    continue
                t0 = time.time()
                m = None
                if fn is None:
                    est = [e @ C for e in ols_effects(dsub.Y, dsub.M, dsub.X)]
                elif name == "BMTF":
                    dsg = d_gene.with_masks(gene_masks(masks))
                    m = fn(dsg)
                    est = effects(name, m, dsg)
                elif name in own_data:
                    dsd = own_data[name].with_masks(extend_masks(masks, own_data[name]))
                    m = fn(dsd)
                    est = [e[: d.p[v]] for v, e in enumerate(effects(name, m, dsd))]
                else:
                    m = fn(dsub)
                    est = effects(name, m, dsub)
                save_run("effects", name, s, m=m, arrays={d.view_names[v]: est[v] for v in tv}, target=target)
                m = None
                for v in tv:
                    a, b = est[v].ravel(), full[v].ravel()
                    rows.append(dict(method=name, split=s, target=target, view=d.view_names[v], tissue=d.tissue[v],
                                     corr=np.corrcoef(a, b)[0, 1], rmse=np.sqrt(np.mean((a - b) ** 2)), mae=np.mean(np.abs(a - b))))
                print("effects", target, name, s, round(np.mean([r["corr"] for r in rows[-len(tv):]]), 3),
                      round(time.time() - t0, 1), flush=True)
                pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
                torch.cuda.empty_cache()
