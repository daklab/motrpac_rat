"""Publication figures (PDF) for the paper. Each figure is produced only if its inputs exist."""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from plotnine import *

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.plotting import (BLOCK_COLORS, BLOCK_NAMES, DIVERGING, METHOD_COLORS, METHOD_ORDER, OME_LABELS, OME_ORDER,
                            theme_pub)

warnings.filterwarnings("ignore")
FIG = "paper/figures"
R = "results"
FIT = os.environ.get("FIT", "fit_pvae")
os.makedirs(FIG, exist_ok=True)
TISSUE_ORDER = ["SKMGN", "SKMVL", "HEART", "LUNG", "LIVER", "KIDNEY", "WATSC", "BAT", "ADRNL", "SPLEEN", "SMLINT",
                "COLON", "CORTEX", "HIPPOC", "HYPOTH", "BLOOD", "PLASMA", "VENACV", "OVARY", "TESTES"]


def save(p, name, w, h):
    p.save(f"{FIG}/{name}.pdf", width=w, height=h, verbose=False)
    p.save(f"{FIG}/{name}.png", width=w, height=h, dpi=200, verbose=False)
    print("saved", name)


SHORT_OME = {"Acetyl": "Ac", "Ubiquityl": "Ub"}  # for narrow facets


def ome_cat(s):
    return pd.Categorical(s.map(OME_LABELS), categories=OME_ORDER)


def tissue_cat(s):
    return pd.Categorical(s, categories=[t for t in TISSUE_ORDER if t in set(s)])


# ------------------------------------------------------------------ Fig 1b: data overview
def fig_data():
    ft = pd.read_csv("data/processed_sel/features.tsv.gz", sep="\t", low_memory=False)
    rows = []
    for v, sub in ft.groupby("view"):
        if sub.tissue.iloc[0] in ("TESTES", "OVARY"):
            continue
        y = pd.read_parquet(f"data/processed_sel/Y_{v}.parquet")
        rows.append(dict(view=v, ome=sub.ome.iloc[0], tissue=sub.tissue.iloc[0], p=len(sub),
                         n=int((y.notna().mean(1) > 0).sum())))
    df = pd.DataFrame(rows)
    df["Ome"] = ome_cat(df["ome"])
    df["Tissue"] = tissue_cat(df["tissue"])
    df["label"] = df["n"].astype(str)
    p = (ggplot(df, aes("Tissue", "Ome", fill="np.log10(p)")) + geom_tile(color="white", size=0.6)
         + geom_text(aes(label="label"), size=5.5, color="#0b0b0b")
         + scale_fill_gradient(low="#cde2fb", high="#2a78d6", name="log10 features")
         + scale_y_discrete(limits=list(reversed(OME_ORDER)))
         + labs(x="", y="") + theme_pub()
         + theme(axis_text_x=element_text(angle=45, hjust=1), panel_grid_major_y=element_blank(),
                 axis_line=element_blank(), axis_ticks=element_blank(), legend_position="right"))
    save(p, "fig1_data", 6.8, 2.3)


# ------------------------------------------------------------------ Fig 2: simulations
def fig_sim():
    f = f"{R}/simulations.tsv"
    if not os.path.exists(f):
        return
    s = pd.read_csv(f, sep="\t")
    s["setting"] = np.where(s["nonlinear"] > 0, "nonlinear", "noise " + s["noise"].astype(str))
    order = ["noise 0.5", "noise 1.0", "noise 2.0", "nonlinear"]
    s["setting"] = pd.Categorical(s["setting"], categories=order)
    meths = [m for m in METHOD_ORDER if m in set(s["method"])]
    s["method"] = pd.Categorical(s["method"], categories=meths)
    pos = position_dodge(width=0.75)
    common = [scale_color_manual(values=METHOD_COLORS, name=""), scale_fill_manual(values=METHOD_COLORS, name=""),
              theme_pub(), labs(x="")]

    def summary_plot(col, ylab, sub):
        g = sub.groupby(["setting", "method"], observed=True)[col].agg(["mean", "std"]).reset_index()
        return (ggplot(g, aes("setting", "mean", color="method"))
                + geom_point(position=pos, size=1.6)
                + geom_errorbar(aes(ymin="mean-std", ymax="mean+std"), position=pos, width=0.3, size=0.4)
                + labs(y=ylab) + common)

    a = summary_plot("heldout_r2", "Held-out view R$^2$", s)
    save(a + theme(axis_text_x=element_text(angle=30, hjust=1)), "fig2a_sim_heldout", 3.6, 2.4)
    b = summary_plot("effect_corr", "Training effect correlation", s)
    save(b + theme(axis_text_x=element_text(angle=30, hjust=1)), "fig2b_sim_effects", 3.6, 2.4)
    blk = s.dropna(subset=["err_S"]).melt(id_vars=["setting", "method", "seed"], value_vars=["err_S", "err_O", "err_T", "err_V"],
                                          var_name="block", value_name="err")
    blk["block"] = pd.Categorical(blk["block"].str[-1].map(BLOCK_NAMES), categories=list(BLOCK_NAMES.values()))
    g = blk.groupby(["setting", "method", "block"], observed=True)["err"].agg(["mean", "std"]).reset_index()
    c = (ggplot(g, aes("setting", "mean", color="method")) + geom_point(position=pos, size=1.4)
         + geom_errorbar(aes(ymin="mean-std", ymax="mean+std"), position=pos, width=0.3, size=0.4)
         + facet_wrap("~block", nrow=1) + coord_cartesian(ylim=(0, 1.2))
         + labs(y="Relative error of block signal") + common + theme(axis_text_x=element_text(angle=30, hjust=1)))
    save(c, "fig2c_sim_blocks", 7.0, 2.4)


# ------------------------------------------------------------------ Fig 3: real benchmarks
def fig_real():
    f = f"{R}/real_heldout_sel.tsv"
    if os.path.exists(f):
        h = pd.read_csv(f, sep="\t")
        meths = [m for m in METHOD_ORDER if m in set(h["method"])]
        pooled = h.groupby(["method", "split"])["r2"].mean().rename("r2_pooled").reset_index()  # mean over views
        order = pooled.groupby("method")["r2_pooled"].mean().sort_values().index.tolist()
        pooled["method"] = pd.Categorical(pooled["method"], categories=order)
        a = (ggplot(pooled, aes("method", "r2_pooled", color="method")) + geom_hline(yintercept=0, color="#8a8984", size=0.3)
             + stat_summary(fun_y=np.mean, geom="bar", fill="none", width=0.6, size=0.5)
             + geom_jitter(width=0.12, height=0, size=1.2)
             + scale_color_manual(values=METHOD_COLORS, guide=None) + coord_flip()
             + labs(x="", y="Held-out view R$^2$ (mean over views)") + theme_pub() + theme(panel_grid_major_y=element_blank(),
                                                                               panel_grid_major_x=element_line(color="#ecebe8", size=0.3)))
        save(a, "fig3a_real_heldout", 3.6, 2.6)
        main = ["tMCFA", "FA per view", "Convex", "Partial VAE", "Hierarchical VAE (decoupled)", "Covariates only"]
        meths = [m for m in meths if m in main]
        pv = h[h["method"].isin(meths)].groupby(["method", "ome", "view"])["r2"].mean().reset_index()
        pv["Ome"] = ome_cat(pv["ome"])
        pv["method"] = pd.Categorical(pv["method"], categories=meths)
        b = (ggplot(pv, aes("Ome", "r2", color="method")) + geom_hline(yintercept=0, color="#8a8984", size=0.3)
             + geom_boxplot(outlier_size=0.5, size=0.35, width=0.75, position=position_dodge(width=0.85))
             + scale_color_manual(values=METHOD_COLORS, name="") + coord_cartesian(ylim=(-0.6, 0.8))
             + labs(x="", y="Held-out view R$^2$ (per view)") + theme_pub())
        save(b, "fig3b_real_heldout_ome", 7.0, 2.5)
    f = f"{R}/real_effects_sel.tsv"
    if os.path.exists(f):
        e = pd.read_csv(f, sep="\t")
        meths = [m for m in METHOD_ORDER if m in set(e["method"])]
        g = e.groupby(["method", "target", "split"])["corr"].mean().reset_index()
        g["method"] = pd.Categorical(g["method"], categories=meths)
        g["Ome"] = ome_cat(g["target"])
        c = (ggplot(g, aes("method", "corr", color="method")) + stat_summary(fun_y=np.mean, geom="bar", fill="none", width=0.6, size=0.5)
             + geom_jitter(width=0.12, height=0, size=1.0) + facet_wrap("~Ome", nrow=1)
             + scale_color_manual(values=METHOD_COLORS, guide=None)
             + labs(x="", y="Correlation with held-out\nanimals' effects") + theme_pub()
             + theme(axis_text_x=element_text(angle=45, hjust=1)))
        save(c, "fig3c_real_effects", 7.0, 2.6)


# ------------------------------------------------------------------ Fig 4: variance and effect partition
def fig_partition():
    f = f"{R}/{FIT}/variance_explained.tsv"
    if not os.path.exists(f):
        return
    ve = pd.read_csv(f, sep="\t")
    ve["Residual"] = (1 - ve[list("SOTV")].sum(1)).clip(lower=0)
    long = ve.rename(columns=BLOCK_NAMES).melt(id_vars=["view", "ome", "tissue"], value_vars=list(BLOCK_COLORS),
                                               var_name="Block", value_name="frac")
    long["Block"] = pd.Categorical(long["Block"], categories=list(BLOCK_COLORS))
    long["Ome"] = ome_cat(long["ome"]).rename_categories(SHORT_OME)
    long["Tissue"] = tissue_cat(long["tissue"])
    a = (ggplot(long, aes("Tissue", "frac", fill="Block")) + geom_col(width=0.8, color="white", size=0.15)
         + facet_grid("~Ome", scales="free_x", space="free_x")
         + scale_fill_manual(values=BLOCK_COLORS) + labs(x="", y="Fraction of variance")
         + theme_pub() + theme(axis_text_x=element_text(rotation=90, ha="center", va="top", size=5.5),
                               strip_text=element_text(size=6.5), legend_position="top"))
    save(a, "fig4a_variance", 7.0, 2.7)

    f = f"{R}/{FIT}/effect_partition.tsv"
    ep = pd.read_csv(f, sep="\t")
    perm_f = f"{R}/{FIT}/permutation_null.tsv"
    if os.path.exists(perm_f):
        null = pd.read_csv(perm_f, sep="\t")
        null["tot"] = null[list("SOTV")].sum(1)
        ep["tot"] = ep[[f"ss_{t}" for t in "SOTV"]].sum(1)
        pv = []
        for _, r in ep.iterrows():
            nv = null[null["view"] == r["view"]]
            pv.append((1 + (nv["tot"] >= r["tot"]).sum()) / (1 + len(nv)))
        ep["perm_p"] = pv
        ep["sig"] = np.where(ep["perm_p"] < 0.05, "*", "")
    else:
        ep["sig"] = ""
    ep["tot_ss"] = ep[[f"ss_{t}" for t in "SOTV"]].sum(1)
    long = ep.rename(columns=BLOCK_NAMES).melt(id_vars=["view", "ome", "tissue", "sig", "tot_ss"],
                                               value_vars=list(BLOCK_NAMES.values()), var_name="Block", value_name="frac")
    long["Block"] = pd.Categorical(long["Block"], categories=list(BLOCK_NAMES.values()))
    long["Ome"] = ome_cat(long["ome"]).rename_categories(SHORT_OME)
    long["Tissue"] = tissue_cat(long["tissue"])
    lab = long.drop_duplicates("view")
    b = (ggplot(long, aes("Tissue", "frac", fill="Block")) + geom_col(width=0.8, color="white", size=0.15)
         + geom_text(lab, aes("Tissue", 1.04, label="sig"), inherit_aes=False, size=7, va="bottom")
         + facet_grid("~Ome", scales="free_x", space="free_x")
         + scale_fill_manual(values=BLOCK_COLORS) + scale_y_continuous(limits=(0, 1.15), breaks=[0, .5, 1])
         + labs(x="", y="Fraction of training\neffect (sum of squares)") + theme_pub()
         + theme(axis_text_x=element_text(rotation=90, ha="center", va="top", size=5.5), strip_text=element_text(size=6.5),
                 legend_position="top"))
    save(b, "fig4b_effect_partition", 7.0, 2.7)
    ep.to_csv(f"{R}/{FIT}/effect_partition_with_p.tsv", sep="\t", index=False)

    # model comparison: mean over the views of each ome of the variance fraction per block type
    models = {"Partial VAE": "fit_pvae", "MOFA+": "fit_mofa", "BIDIFAC+\n(fixed)": "fit_bidifac_fixed",
              "BIDIFAC+\n(search)": "fit_bidifac"}
    cmp = []
    for lab, fd in models.items():
        f = f"{R}/{fd}/variance_explained.tsv"
        if os.path.exists(f):
            x = pd.read_csv(f, sep="\t").groupby("ome")[list("SOTV")].mean().reset_index()
            x["model"] = lab
            cmp.append(x)
    if len(cmp) > 1:
        cmp = pd.concat(cmp)
        long = cmp.rename(columns=BLOCK_NAMES).melt(id_vars=["ome", "model"], value_vars=list(BLOCK_NAMES.values()),
                                                    var_name="Block", value_name="frac")
        long["Block"] = pd.Categorical(long["Block"], categories=list(BLOCK_NAMES.values()))
        long["Ome"] = ome_cat(long["ome"])
        long["model"] = pd.Categorical(long["model"], categories=[m for m in models if m in set(long["model"])])
        c = (ggplot(long, aes("model", "frac", fill="Block")) + geom_col(width=0.75, color="white", size=0.15)
             + facet_wrap("~Ome", nrow=1) + scale_fill_manual(values=BLOCK_COLORS)
             + labs(x="", y="Fraction of variance\n(mean over views)") + theme_pub()
             + theme(axis_text_x=element_text(rotation=90, ha="center", va="top", size=6), strip_text=element_text(size=6.5),
                     legend_position="top"))
        save(c, "fig4c_partition_models", 7.0, 2.8)


# ------------------------------------------------------------------ Fig 5: GSEA
def fig_gsea():
    f = f"{R}/{FIT}/gsea/gsea_effects.tsv"
    if not os.path.exists(f):
        return
    g = pd.read_csv(f, sep="\t")
    g["ome"] = g["view"].str.split("_").str[0]
    g["tissue"] = g["view"].str.split("_", n=1).str[1]
    hall = g[(g["library"] == "MSigDB_Hallmark_2020") & g["ranking"].isin(["total", "S", "T", "V"])].copy()
    for ome, w in [("TRNSCRPT", 7.0), ("PROT", 4.5)]:
        sub = hall[(hall["ome"] == ome) & (hall["ranking"] == "total")]
        if sub.empty:
            continue
        nsig = sub.groupby("term")["fdr"].apply(lambda x: (x < 0.05).sum())
        keep = nsig[nsig >= (4 if ome == "TRNSCRPT" else 2)].index
        sub = sub[sub["term"].isin(keep)].copy()
        if sub.empty:
            continue
        order = sub.groupby("term")["nes"].mean().sort_values().index
        sub["term"] = pd.Categorical(sub["term"], categories=order)
        sub["Tissue"] = tissue_cat(sub["tissue"])
        sub["star"] = np.where(sub["fdr"] < 0.05, "•", "")
        p = (ggplot(sub, aes("Tissue", "term", fill="nes")) + geom_tile(color="white", size=0.4)
             + geom_text(aes(label="star"), size=6)
             + scale_fill_gradient2(low=DIVERGING[0], mid=DIVERGING[1], high=DIVERGING[2], midpoint=0, name="NES")
             + labs(x="", y="") + theme_pub()
             + theme(axis_text_x=element_text(angle=45, hjust=1), axis_text_y=element_text(size=6),
                     panel_grid_major_y=element_blank(), axis_line=element_blank(), axis_ticks=element_blank()))
        save(p, f"fig5_gsea_{ome.lower()}", w, max(2.5, 0.12 * len(order) + 1.0))
    # shared vs tissue-specific components for RNA
    sub = hall[(hall["ome"] == "TRNSCRPT") & hall["ranking"].isin(["S", "T", "V"])].copy()
    if not sub.empty:
        nsig = sub.groupby("term")["fdr"].apply(lambda x: (x < 0.05).sum())
        keep = nsig[nsig >= 10].index
        sub = sub[sub["term"].isin(keep)].copy()
        order = sub.groupby("term")["nes"].mean().sort_values().index
        sub["term"] = pd.Categorical(sub["term"], categories=order)
        sub["Tissue"] = tissue_cat(sub["tissue"])
        sub["Component"] = pd.Categorical(sub["ranking"].map(BLOCK_NAMES), categories=["Shared", "Tissue", "View"])
        sub["star"] = np.where(sub["fdr"] < 0.05, "•", "")
        p = (ggplot(sub, aes("Tissue", "term", fill="nes")) + geom_tile(color="white", size=0.3)
             + geom_text(aes(label="star"), size=5) + facet_grid("~Component", scales="free_x", space="free_x")
             + scale_fill_gradient2(low=DIVERGING[0], mid=DIVERGING[1], high=DIVERGING[2], midpoint=0, name="NES")
             + labs(x="", y="") + theme_pub()
             + theme(axis_text_x=element_text(rotation=90, ha="center", va="top", size=6), axis_text_y=element_text(size=6),
                     panel_grid_major_y=element_blank(), axis_line=element_blank(), axis_ticks=element_blank()))
        save(p, "fig6_gsea_components", 7.0, max(2.5, 0.12 * len(order) + 1.2))
    # model total effect vs per-feature regression (OLS): significant terms and NES agreement per view
    mo = g[g["ranking"].isin(["total", "ols"])].copy()
    if mo["ranking"].nunique() == 2:
        lib_lab = {"MSigDB_Hallmark_2020": "Hallmark", "Reactome_2022": "Reactome", "KEGG_2021_Human": "KEGG"}
        mo["Library"] = pd.Categorical(mo["library"].map(lib_lab), categories=list(lib_lab.values()))
        n = (mo.assign(sig=mo["fdr"] < 0.05).groupby(["view", "ome", "Library", "ranking"], observed=True)["sig"].sum()
             .unstack("ranking").reset_index())
        n["Ome"] = ome_cat(n["ome"]).remove_unused_categories()
        n.to_csv(f"{R}/{FIT}/gsea/gsea_vs_ols_counts.tsv", sep="\t", index=False)
        lim = max(n["total"].max(), n["ols"].max()) + 1
        p = (ggplot(n, aes("ols + 1", "total + 1", color="Ome")) + geom_abline(linetype="dashed", color="#8a8984", size=0.4)
             + geom_point(size=2, alpha=0.85) + facet_wrap("~Library", scales="free")
             + scale_x_log10() + scale_y_log10()
             + scale_color_manual(values={"RNA": "#2a78d6", "Protein": "#eb6834", "Phospho": "#1baf7a"})
             + labs(x="Gene sets at FDR < 0.05, per-feature regression (+1)", y="Gene sets at FDR < 0.05,\npartial VAE (+1)",
                    color="") + theme_pub())
        save(p, "fig5c_gsea_vs_ols", 7.0, 2.6)
        w = mo.pivot_table(index=["view", "ome", "Library", "term"], columns="ranking", values="nes", observed=True).dropna()
        cor = (w.groupby(level=["view", "ome", "Library"], observed=True)
               .apply(lambda d: d["total"].corr(d["ols"])).rename("r").reset_index())
        cor["Ome"] = ome_cat(cor["ome"]).remove_unused_categories()
        cor["tissue"] = cor["view"].str.split("_", n=1).str[1]
        cor["Tissue"] = tissue_cat(cor["tissue"])
        cor.to_csv(f"{R}/{FIT}/gsea/gsea_vs_ols_nes_cor.tsv", sep="\t", index=False)
        p = (ggplot(cor, aes("Tissue", "r", color="Library")) + geom_hline(yintercept=0, color="#8a8984", size=0.4)
             + geom_point(size=2, alpha=0.85, position=position_dodge(width=0.5))
             + facet_grid("~Ome", scales="free_x", space="free_x")
             + scale_color_manual(values={"Hallmark": "#2a78d6", "Reactome": "#eb6834", "KEGG": "#1baf7a"})
             + labs(x="", y="NES correlation,\npartial VAE vs regression", color="") + theme_pub()
             + theme(axis_text_x=element_text(rotation=90, ha="center", va="top", size=6)))
        save(p, "fig5d_gsea_nes_cor", 7.0, 2.6)


if __name__ == "__main__":
    which = sys.argv[1:] or ["data", "sim", "real", "partition", "gsea"]
    for w in which:
        globals()[f"fig_{w}"]()
