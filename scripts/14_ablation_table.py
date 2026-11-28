"""Rows of the TOPAZ ablation table (Supplementary Table tab:ablation) from the real held-out benchmark.

TAG selects the benchmark (default main, the 85-view data with splicing). The view-dropout-0.2 row is TOPAZ before
the default was raised to 0.5 (results/real_heldout_<TAG>_vd02.tsv)."""
import os

import pandas as pd

TAG = os.environ.get("TAG", "main")
h = pd.read_csv(f"results/real_heldout_{TAG}.tsv", sep="\t")
old = f"results/real_heldout_{TAG}_vd02.tsv"
if os.path.exists(old):
    o = pd.read_csv(old, sep="\t")
    h = pd.concat([h, o[o["method"] == "Partial VAE"].assign(method="Partial VAE (view drop 0.2)")])
rows = [("TOPAZ", "Partial VAE"), ("TOPAZ, view dropout 0.2", "Partial VAE (view drop 0.2)"),
        ("TOPAZ without dropout", "Partial VAE (no dropout)"), ("TOPAZ with mean pooling", "Partial VAE (mean pool)"),
        ("TOPAZ without depth scaling", "Partial VAE (no depth)"),
        ("TOPAZ, count likelihood for splicing", "Partial VAE (DM splice + depth)"),
        ("TOPAZ-EM", "tMCFA"), ("TOPAZ-EM, decoupled E-step", "tMCFA (decoupled E-step)"), ("Per-view FA", "FA per view")]
out = []
for lab, m in rows:
    x = h[h["method"] == m]
    if x.empty:
        continue
    s = x.groupby("split")["r2"].mean()
    o = x.groupby("ome")["r2"].mean()
    f = lambda v: f"{v:.3f}".replace("-", "$-$")
    out.append(f"{lab} & {f(s.mean())} $\\pm$ {s.std():.3f} & {f(x['mae'].mean())} & {f(o['TRNSCRPT'])} & "
               f"{f(o['SPLICE'])} & {f(o['IMMUNO'])} \\\\")
tex = "\n".join(out) + "\n"
p = "paper/sections/supplement.tex"
sup = open(p).read()
i, j = sup.index("\\midrule\n", sup.index("tab:ablation")) + len("\\midrule\n"), sup.index("\\bottomrule", sup.index("tab:ablation"))
open(p, "w").write(sup[:i] + tex + sup[j:])
print(tex)
