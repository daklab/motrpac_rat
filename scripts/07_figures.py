"""Publication figures (PDF) for the paper. Each figure is produced only if its inputs exist."""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from plotnine import *

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.plotting import (BLOCK_COLORS, BLOCK_NAMES, DIVERGING, OME_LABELS, OME_ORDER, PAPER_COLORS, PAPER_ORDER,
                            paper_methods, theme_pub)

METHOD_COLORS, METHOD_ORDER = PAPER_COLORS, PAPER_ORDER

warnings.filterwarnings("ignore")
FIG = "paper/figures"
R = "results"
FIT = os.environ.get("FIT", "fit_pvae")
DATA = os.environ.get("DATA", "data/processed_sel")  # processed data of the fit
TAG = os.environ.get("TAG", "sel")  # benchmark tables results/real_{heldout,effects}_<TAG>.tsv
SUFFIX = os.environ.get("SUFFIX", "")  # baseline full fits results/fit_{mofa,bidifac,bidifac_fixed}<SUFFIX>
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
    ft = pd.read_csv(f"{DATA}/features.tsv.gz", sep="\t", low_memory=False)
    rows = []
    for v, sub in ft.groupby("view"):
        if sub.tissue.iloc[0] in ("TESTES", "OVARY"):
            continue
        y = pd.read_parquet(f"{DATA}/Y_{v}.parquet")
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
    s = paper_methods(pd.read_csv(f, sep="\t"))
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
    f = f"{R}/real_heldout_{TAG}.tsv"
    if os.path.exists(f):
        h = paper_methods(pd.read_csv(f, sep="\t"))  # drops the gene-level ATAC scoring reference for BMTF
        pooled = h.groupby(["method", "split"])["r2"].mean().rename("r2_pooled").reset_index()  # mean over views
        order = pooled.groupby("method")["r2_pooled"].mean().sort_values().index.tolist()
        pooled["method"] = pd.Categorical(pooled["method"], categories=order)
        lo = -0.05  # methods below are drawn at the axis edge with their mean printed
        means = pooled.groupby("method", observed=True)["r2_pooled"].mean().reset_index()
        off = means[means["r2_pooled"] < lo].copy()
        off["label"] = [f"mean {v:.0f} (off scale)" for v in off["r2_pooled"]]
        pooled["r2_plot"] = pooled["r2_pooled"].clip(lower=lo)
        on = pooled[~pooled["method"].isin(off["method"])]
        a = (ggplot(on, aes("method", "r2_plot", color="method")) + geom_hline(yintercept=0, color="#8a8984", size=0.3)
             + stat_summary(fun_y=np.mean, geom="bar", fill="none", width=0.6, size=0.5)
             + geom_jitter(width=0.12, height=0, size=1.2)
             + geom_text(off.assign(r2_plot=lo), aes("method", "r2_plot", label="label"), ha="left", size=6,
                         color="#52514e", nudge_y=0.003)
             + scale_x_discrete(limits=order)
             + scale_color_manual(values=METHOD_COLORS, guide=None) + coord_flip(ylim=(lo, 0.18))
             + labs(x="", y="Held-out view R$^2$ (mean over views)") + theme_pub() + theme(panel_grid_major_y=element_blank(),
                                                                               panel_grid_major_x=element_line(color="#ecebe8", size=0.3)))
        save(a, "fig3a_real_heldout", 3.6, 2.9)
        meths = [m for m in METHOD_ORDER if m in set(h["method"])]
        pv = h[h["method"].isin(meths)].groupby(["method", "ome", "view"])["r2"].mean().reset_index()
        pv["Ome"] = ome_cat(pv["ome"])
        pv["method"] = pd.Categorical(pv["method"], categories=meths)
        b = (ggplot(pv, aes("Ome", "r2", color="method")) + geom_hline(yintercept=0, color="#8a8984", size=0.3)
             + geom_boxplot(outlier_size=0.4, size=0.3, width=0.8, position=position_dodge(width=0.88))
             + scale_color_manual(values=METHOD_COLORS, name="") + coord_cartesian(ylim=(-0.6, 0.8))
             + labs(x="", y="Held-out view R$^2$ (per view)") + theme_pub())
        save(b, "fig3b_real_heldout_ome", 7.0, 2.6)
    f = f"{R}/real_effects_{TAG}.tsv"
    if os.path.exists(f):
        e = paper_methods(pd.read_csv(f, sep="\t"))
        meths = [m for m in METHOD_ORDER if m in set(e["method"])]
        g = e.groupby(["method", "target", "split"])["corr"].mean().reset_index()
        g["method"] = pd.Categorical(g["method"], categories=meths)
        g["Ome"] = ome_cat(g["target"])
        c = (ggplot(g, aes("method", "corr", color="method")) + stat_summary(fun_y=np.mean, geom="bar", fill="none", width=0.6, size=0.5)
             + geom_jitter(width=0.12, height=0, size=1.0) + facet_wrap("~Ome", nrow=1)
             + scale_color_manual(values=METHOD_COLORS, guide=None)
             + labs(x="", y="Correlation with effects estimated from the hidden animals") + theme_pub()
             + scale_x_discrete(limits=meths[::-1],
                                )
             + coord_flip() + theme(panel_grid_major_y=element_blank(),
                                    panel_grid_major_x=element_line(color="#ecebe8", size=0.3)))
        save(c, "fig3c_real_effects", 7.0, 2.9)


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
    models = {"Partial VAE": FIT, "MOFA+": f"fit_mofa{SUFFIX}", "BIDIFAC+\n(fixed)": f"fit_bidifac_fixed{SUFFIX}",
              "BIDIFAC+\n(search)": f"fit_bidifac{SUFFIX}"}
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


# ------------------------------------------------------------------ Fig 5/6: gene set tests (low-rank CAMERA)
LIB_LABELS = {"MSigDB_Hallmark_2020": "Hallmark", "Reactome_2022": "Reactome", "KEGG_2021_Human": "KEGG"}


def _set_heatmap(sub, facet=None, zlim=6):
    sub = sub.copy()
    order = sub.groupby("term")["z"].mean().sort_values().index
    sub["term"] = pd.Categorical(sub["term"], categories=order)
    sub["Tissue"] = tissue_cat(sub["tissue"])
    sub["zc"] = sub["z"].clip(-zlim, zlim)
    sub["star"] = np.where(sub["fdr"] < 0.05, "•", "")
    p = (ggplot(sub, aes("Tissue", "term", fill="zc")) + geom_tile(color="white", size=0.3)
         + geom_text(aes(label="star"), size=5)
         + scale_fill_gradient2(low=DIVERGING[0], mid=DIVERGING[1], high=DIVERGING[2], midpoint=0, limits=(-zlim, zlim),
                                name="z")
         + labs(x="", y="") + theme_pub()
         + theme(axis_text_x=element_text(rotation=90, ha="center", va="top", size=6), axis_text_y=element_text(size=6),
                 panel_grid_major_y=element_blank(), axis_line=element_blank(), axis_ticks=element_blank()))
    if facet:
        p = p + facet_grid(f"~{facet}", scales="free_x", space="free_x")
    return p, len(order)


def fig_gsea():
    f = f"{R}/{FIT}/camera/camera.tsv"
    if not os.path.exists(f):
        return
    g = pd.read_csv(f, sep="\t")
    g["ome"] = g["view"].str.split("_").str[0]
    g["tissue"] = g["view"].str.split("_", n=1).str[1]
    hall = g[(g["library"] == "MSigDB_Hallmark_2020") & (g["method"] == "Partial VAE")]
    # Fig 5a/b: total 8-week effect, Hallmark sets significant in several tissues
    for ome, w, nmin in [("TRNSCRPT", 7.0, 4), ("PROT", 4.2, 3)]:
        sub = hall[(hall["ome"] == ome) & (hall["component"] == "total")]
        nsig = sub.groupby("term")["fdr"].apply(lambda x: (x < 0.05).sum())
        sub = sub[sub["term"].isin(nsig[nsig >= nmin].index)]
        if sub.empty:
            continue
        p, n = _set_heatmap(sub)
        save(p, f"fig5_camera_{ome.lower()}", w, max(2.5, 0.12 * n + 1.0))
    # Fig 6: RNA effect through the shared, tissue and view blocks
    sub = hall[(hall["ome"] == "TRNSCRPT") & hall["component"].isin(["S", "T", "V"])].copy()
    if not sub.empty:
        nsig = sub.groupby("term")["fdr"].apply(lambda x: (x < 0.05).sum())
        sub = sub[sub["term"].isin(nsig[nsig >= 9].index)].copy()
    if not sub.empty:
        sub["Component"] = pd.Categorical(sub["component"].map(BLOCK_NAMES), categories=["Shared", "Tissue", "View"])
        p, n = _set_heatmap(sub, facet="Component")
        save(p, "fig6_camera_components", 7.0, max(2.5, 0.12 * n + 1.2))
    # Fig 5c: significant Reactome sets per view, observed vs shuffled-label refits, partial VAE vs regression
    perm = [pd.read_csv(f"{R}/{FIT}/camera/camera_perm{b}.tsv", sep="\t").assign(perm=b) for b in range(5)
            if os.path.exists(f"{R}/{FIT}/camera/camera_perm{b}.tsv")]
    tot = g[g["component"] == "total"]
    obs = (tot.assign(n=tot["fdr"] < 0.05).groupby(["view", "ome", "tissue", "method", "library"])["n"].sum()
           .reset_index().assign(kind="Observed"))
    rows = [obs]
    if perm:
        pm = pd.concat(perm)
        if "component" in pm:
            pm = pm[pm["component"] == "total"]
        pm["ome"] = pm["view"].str.split("_").str[0]
        pm["tissue"] = pm["view"].str.split("_", n=1).str[1]
        nul = (pm.assign(n=pm["fdr"] < 0.05).groupby(["view", "ome", "tissue", "method", "library", "perm"])["n"].sum()
               .groupby(["view", "ome", "tissue", "method", "library"]).mean().reset_index()
               .assign(kind="Shuffled labels (mean of 5)"))
        rows.append(nul)
    cnt = pd.concat(rows)
    cnt.to_csv(f"{R}/{FIT}/camera/sig_counts.tsv", sep="\t", index=False)
    sub = cnt[cnt["library"] == "Reactome_2022"].copy()
    sub["Ome"] = ome_cat(sub["ome"]).remove_unused_categories()
    sub["Tissue"] = tissue_cat(sub["tissue"])
    sub["Method"] = pd.Categorical(sub["method"].replace({"Partial VAE": "TOPAZ"}),
                                   categories=["TOPAZ", "Per-feature regression"])
    p = (ggplot(sub, aes("Tissue", "n + 1", color="Method", shape="kind"))
         + geom_point(size=2, alpha=0.85, position=position_dodge(width=0.5))
         + facet_grid("~Ome", scales="free_x", space="free_x") + scale_y_log10()
         + scale_color_manual(values={"TOPAZ": METHOD_COLORS["TOPAZ"],
                                      "Per-feature regression": "#8a8984"})
         + scale_shape_manual(values={"Observed": "o", "Shuffled labels (mean of 5)": "x"})
         + labs(x="", y="Reactome sets at\nFDR < 0.05 (+1)", color="", shape="") + theme_pub()
         + theme(axis_text_x=element_text(rotation=90, ha="center", va="top", size=6), legend_position="top"))
    save(p, "fig5c_camera_counts", 7.0, 2.8)


def fig_enrich_null():
    """Supplement: significant Reactome sets per view, observed vs shuffled-label refits, preranked GSEA vs CAMERA."""
    fg, fn = f"{R}/{FIT}/gsea/gsea_effects.tsv", f"{R}/{FIT}/gsea_null/gsea_null.tsv"
    fc = f"{R}/{FIT}/camera/sig_counts.tsv"
    if not all(os.path.exists(f) for f in (fg, fn, fc)):
        return
    lab = {"total": "TOPAZ", "ols": "Per-feature regression"}
    g = pd.read_csv(fg, sep="\t", usecols=["view", "ranking", "library", "fdr"])
    g = g[g["ranking"].isin(lab) & (g["library"] == "Reactome_2022")]
    o = g.assign(n=g["fdr"] < 0.05).groupby(["view", "ranking"])["n"].sum().reset_index().assign(kind="Observed")
    nl = pd.read_csv(fn, sep="\t")
    nl = nl[nl["library"] == "Reactome_2022"]
    nu = (nl.assign(n=nl["fdr"] < 0.05).groupby(["view", "ranking", "perm"])["n"].sum().groupby(["view", "ranking"])
          .mean().reset_index().assign(kind="Shuffled"))
    gs = pd.concat([o, nu]).assign(Method=lambda x: x["ranking"].map(lab), Test="Preranked GSEA")
    cc = pd.read_csv(fc, sep="\t")
    cc = cc[cc["library"] == "Reactome_2022"].assign(Method=lambda x: x["method"].replace({"Partial VAE": "TOPAZ"}), Test="Low-rank CAMERA / CAMERA",
                                                     kind=lambda x: np.where(x["kind"] == "Observed", "Observed", "Shuffled"))
    d = pd.concat([gs[["view", "Method", "Test", "kind", "n"]], cc[["view", "Method", "Test", "kind", "n"]]])
    w = d.pivot_table(index=["view", "Method", "Test"], columns="kind", values="n").reset_index().dropna()
    w["Test"] = pd.Categorical(w["Test"], categories=["Preranked GSEA", "Low-rank CAMERA / CAMERA"])
    p = (ggplot(w, aes("Shuffled + 1", "Observed + 1", color="Method")) + geom_abline(linetype="dashed", color="#8a8984")
         + geom_point(size=1.8, alpha=0.8) + facet_wrap("~Test") + scale_x_log10() + scale_y_log10()
         + scale_color_manual(values={"TOPAZ": METHOD_COLORS["TOPAZ"],
                                      "Per-feature regression": "#8a8984"})
         + labs(x="Reactome sets at FDR < 0.05, shuffled labels (mean of 5, +1)",
                y="Reactome sets at FDR < 0.05,\nreal labels (+1)", color="") + theme_pub())
    save(p, "figS_enrich_null", 6.0, 3.0)


if __name__ == "__main__":
    which = sys.argv[1:] or ["data", "sim", "real", "partition", "gsea", "enrich_null"]
    for w in which:
        globals()[f"fig_{w}"]()
