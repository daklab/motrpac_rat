"""Rows of the TOPAZ ablation table (Supplementary Table tab:ablation) from the real held-out benchmark."""
import pandas as pd

h = pd.read_csv("results/real_heldout_sel.tsv", sep="\t")
rows = [("TOPAZ", "Partial VAE"), ("TOPAZ without dropout", "Partial VAE (no dropout)"),
        ("TOPAZ with mean pooling", "Partial VAE (mean pool)"), ("TOPAZ-EM", "tMCFA"),
        ("TOPAZ-EM, decoupled E-step", "tMCFA (decoupled E-step)"), ("Per-view FA", "FA per view")]
out = []
for lab, m in rows:
    x = h[h["method"] == m]
    if x.empty:
        continue
    s = x.groupby("split")["r2"].mean()
    o = x.groupby("ome")["r2"].mean()
    f = lambda v: f"{v:.3f}".replace("-", "$-$")
    out.append(f"{lab} & {f(s.mean())} $\\pm$ {s.std():.3f} & {f(o['TRNSCRPT'])} & {f(o['IMMUNO'])} \\\\")
tex = "\n".join(out) + "\n"
p = "paper/sections/supplement.tex"
sup = open(p).read()
i, j = sup.index("\\midrule\n", sup.index("tab:ablation")) + len("\\midrule\n"), sup.index("\\bottomrule", sup.index("tab:ablation"))
open(p, "w").write(sup[:i] + tex + sup[j:])
print(tex)
