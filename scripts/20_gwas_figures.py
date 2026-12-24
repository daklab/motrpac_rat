"""Figures for the human-genetics overlap (scripts/19_gwas_overlap.py outputs in results/gwas/<case>)."""
import os
import sys

import numpy as np
import pandas as pd
from plotnine import (aes, coord_flip, facet_wrap, geom_hline, geom_point, ggplot, labs, position_dodge,
                      scale_color_manual, theme, element_text)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmcfa.plotting import theme_pub  # noqa: E402

R = sys.argv[1] if len(sys.argv) > 1 else "results/gwas"
CASES = {"rcp": "ENLOC rcp > 0.5", "pp4": "coloc PP4 > 0.5", "twas": "S-PrediXcan |z| > 4.5", "mr": "MR FDR < 0.05"}
RANK = {"topaz": "TOPAZ |effect|", "da_z": "DA |z| (8 wk)", "da_sig": "DA training FDR", "communality": "communality"}
COL = {"TOPAZ |effect|": "#1b6ca8", "DA |z| (8 wk)": "#d1495b", "DA training FDR": "#edae49", "communality": "#888888"}

rows, drows = [], []
for c, lab in CASES.items():
    f = f"{R}/{c}/enrich_tissue.tsv"
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f, sep="\t")
    rows.append(d[d["ranking"].isin(RANK)].assign(case=lab))
    d = pd.read_csv(f"{R}/{c}/direction_trait.tsv", sep="\t")
    drows.append(d.assign(case=lab))
e = pd.concat(rows)
e["ranking"] = pd.Categorical(e["ranking"].map(RANK), categories=list(RANK.values()))
e["case"] = pd.Categorical(e["case"], categories=[v for v in CASES.values() if v in set(e["case"])])
p = (ggplot(e, aes("tissue", "auc", color="ranking")) + geom_hline(yintercept=0.5, linetype="dashed")
     + geom_point(position=position_dodge(width=0.6), size=1.8) + coord_flip() + facet_wrap("~case")
     + scale_color_manual(values=COL) + labs(x="", y="AUC, trait genes vs other genes in the matched GTEx tissue", color="")
     + theme_pub() + theme(figure_size=(12, 4.5), legend_position="bottom"))
p.save(f"{R}/fig_gwas_enrich.png", dpi=200)
p.save(f"{R}/fig_gwas_enrich.pdf")

d = pd.concat(drows)
d = d[d["ranking"].isin(["topaz", "da_z"]) & (d["n_pairs"] >= 10)].copy()
d["zstd"] = (d["stat"] - d["null_mean"]) / d["null_sd"]
d["ranking"] = d["ranking"].map({"topaz": "TOPAZ effect", "da_z": "DA z (8 wk)"})
d["case"] = pd.Categorical(d["case"], categories=[v for v in CASES.values() if v in set(d["case"])])
d["oriented"] = np.where(d["adverse"] != 0, "cardiometabolic", "other")
p = (ggplot(d, aes("group", "zstd", color="ranking", shape="oriented"))
     + geom_hline(yintercept=0, linetype="dashed") + geom_hline(yintercept=[-1.96, 1.96], linetype="dotted")
     + geom_point(position=position_dodge(width=0.6), size=1.8, alpha=0.8) + coord_flip() + facet_wrap("~case")
     + scale_color_manual(values={"TOPAZ effect": COL["TOPAZ |effect|"], "DA z (8 wk)": COL["DA |z| (8 wk)"]})
     + labs(x="", y="concordance of training effect with genetic effect of expression (permutation z)", color="", shape="")
     + theme_pub() + theme(figure_size=(12, 4.5), legend_position="bottom", axis_text_y=element_text(size=8)))
p.save(f"{R}/fig_gwas_direction.png", dpi=200)
p.save(f"{R}/fig_gwas_direction.pdf")

# pooled cardiometabolic direction by ome, ranking and trait-gene definition (negative = protective)
OMES = {"": "RNA", "PROT_": "protein", "PHOSPHO_": "phosphosite"}
RK = {"topaz": "TOPAZ total", "topaz_S": "TOPAZ shared", "topaz_T": "TOPAZ tissue", "topaz_V": "TOPAZ view", "da_z": "DA z"}
rows = []
for o, olab in OMES.items():
    for c, lab in CASES.items():
        f = f"{R}/{o}{c}/direction_trait.tsv"
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, sep="\t")
        d = d[d["trait"].str.startswith("cardiometabolic") & d["ranking"].isin(RK)]
        rows.append(d.assign(ome=olab, case=lab))
d = pd.concat(rows)
d["zstd"] = (d["stat"] - d["null_mean"]) / d["null_sd"]
d["ranking"] = pd.Categorical(d["ranking"].map(RK), categories=list(RK.values())[::-1])
d["case"] = pd.Categorical(d["case"], categories=[v for v in CASES.values() if v in set(d["case"])])
d["ome"] = pd.Categorical(d["ome"], categories=list(OMES.values()))
p = (ggplot(d, aes("ranking", "zstd", color="case")) + geom_hline(yintercept=0, linetype="dashed")
     + geom_hline(yintercept=[-1.96, 1.96], linetype="dotted")
     + geom_point(position=position_dodge(width=0.6), size=1.8) + coord_flip() + facet_wrap("~ome")
     + labs(x="", y="pooled cardiometabolic concordance (permutation z; negative = protective)", color="")
     + theme_pub() + theme(figure_size=(9, 3.5), legend_position="bottom"))
p.save(f"{R}/fig_gwas_cardio_ome.png", dpi=200)
p.save(f"{R}/fig_gwas_cardio_ome.pdf")
