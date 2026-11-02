"""Compare methods on the data-driven feature set (all views, label-free communality selection) on one split.
Reports pooled R^2 (dominated by large views), mean of per-view R^2 and per-ome means."""
import argparse, os, sys, time, warnings
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.convex import ConvexTMCFA
from tmcfa.data import holdout_masks, load_processed
from tmcfa.hvae import fit_hvae
from tmcfa.metrics import covariate_predict, heldout_r2
from tmcfa.model_em import TMCFA
from tmcfa.pvae import fit_pvae
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--seed", type=int, default=99)
ap.add_argument("--methods", default="cov,hvae,hvae_mlp,pvae_ppca,tmcfa,convex")
ap.add_argument("--out", default="results/compare_sel.tsv")
args = ap.parse_args()
d = load_processed(args.root)
vi = pd.read_csv(os.path.join(args.root, "view_info.tsv"), sep="\t").set_index("view")
q = [max(1, int(vi.loc[v, "rank"])) for v in d.view_names]
tr, te = holdout_masks(d, frac_views=0.15, seed=args.seed)
dtr = d.with_masks(tr)
rows = pd.read_csv(args.out, sep="\t").to_dict("records") if os.path.exists(args.out) else []
done = {r["method"] for r in rows if r["seed"] == args.seed}
fits = {
    "cov": lambda: covariate_predict(dtr.Y, dtr.M, dtr.X),
    "hvae": lambda: fit_hvae(dtr, q, n_steps=3000, k_shared=10, k_ome=5, k_tissue=5, k_view=5).predict(dtr),
    "hvae_mlp": lambda: fit_hvae(dtr, q, n_steps=3000, k_shared=10, k_ome=5, k_tissue=5, k_view=5, decoder="mlp").predict(dtr),
    "pvae_ppca": lambda: fit_pvae(dtr, n_steps=3000, k_shared=10, k_ome=5, k_tissue=5, k_view=5, pool="ppca", ppca_iters=None).predict(dtr),
    "pvae_ppca_mlp": lambda: fit_pvae(dtr, n_steps=3000, k_shared=10, k_ome=5, k_tissue=5, k_view=5, pool="ppca", decoder="mlp").predict(dtr),
    "tmcfa": lambda: TMCFA(10, 5, 5, 5).fit(dtr).predict(dtr),
    "convex": lambda: ConvexTMCFA(c=0.1).fit(dtr, n_iter=300).predict(),
}
for name in args.methods.split(","):
    if name in done:
        continue
    t0 = time.time()
    try:
        pred = fits[name]()
    except torch.OutOfMemoryError as e:
        print(name, "OOM", flush=True); torch.cuda.empty_cache(); continue
    pv = heldout_r2(pred, d.Y, tr, te, per_view=True)
    r = dict(method=name, seed=args.seed, pooled=heldout_r2(pred, d.Y, tr, te), mean_view=np.nanmean(pv), time=time.time() - t0)
    for o in sorted(set(d.ome)):
        r[o] = np.nanmean([x for x, oo in zip(pv, d.ome) if oo == o])
    rows.append(r)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)
    del pred; torch.cuda.empty_cache()
