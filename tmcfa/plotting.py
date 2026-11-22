"""Shared plotnine theme and color assignments for publication figures."""
from plotnine import element_blank, element_line, element_rect, element_text, theme, theme_classic

# categorical slots (fixed order); colors follow the entity
METHOD_COLORS = {
    "tMCFA": "#2a78d6",
    "tMCFA (decoupled E-step)": "#8fb8ea",
    "tMCFA + graph": "#6250d6",
    "MCFA": "#1baf7a",
    "FA per view": "#eda100",
    "Convex": "#eb6834",
    "Partial VAE": "#e87ba4",
    "Partial VAE (mean pool)": "#f2b8cf",
    "Hierarchical VAE": "#6250d6",
    "Hierarchical VAE (decoupled)": "#a99ce8",
    "BIDIFAC+": "#a3302b",
    "BIDIFAC+ (fixed modules)": "#e3a39a",
    "MOFA+": "#7a5230",
    "BMTF": "#2f8f8a",
    "Covariates only": "#8a8984",
    "Covariates only (gene-level ATAC)": "#b5b4af",
    "OLS (subsample)": "#8a8984",
}
METHOD_ORDER = list(METHOD_COLORS)
# paper labels: internal method name -> displayed name (methods not listed are not shown in the paper figures)
PAPER_NAMES = {
    "Partial VAE": "TOPAZ",
    "tMCFA": "TOPAZ-EM",
    "FA per view": "Per-view FA",
    "BIDIFAC+": "BIDIFAC+",
    "MOFA+": "MOFA+",
    "BMTF": "BMTF",
    "Covariates only": "Covariates only",
    "OLS (subsample)": "Regression (observed half)",
}
PAPER_COLORS = {
    "TOPAZ": "#2a78d6",
    "TOPAZ-EM": "#8fb8ea",
    "Per-view FA": "#eda100",
    "BIDIFAC+": "#a3302b",
    "MOFA+": "#7a5230",
    "BMTF": "#2f8f8a",
    "Covariates only": "#8a8984",
    "Regression (observed half)": "#8a8984",
    "TOPAZ (no dropout)": "#6250d6",
    "TOPAZ (mean pooling)": "#a99ce8",
}
PAPER_ORDER = list(PAPER_COLORS)


def paper_methods(df, col="method", extra=None):
    """Keep the methods shown in the paper and rename them (extra: additional internal -> display names)."""
    names = {**PAPER_NAMES, **(extra or {})}
    out = df[df[col].isin(names)].copy()
    out[col] = out[col].map(names)
    return out
BLOCK_COLORS = {"Shared": "#2a78d6", "Ome": "#eb6834", "Tissue": "#1baf7a", "View": "#eda100", "Residual": "#d9d8d4"}
BLOCK_NAMES = {"S": "Shared", "O": "Ome", "T": "Tissue", "V": "View"}
DIVERGING = ("#2a78d6", "#f0efec", "#e34948")  # low, mid, high
OME_LABELS = {"TRNSCRPT": "RNA", "SPLICE": "Splicing", "PROT": "Protein", "PHOSPHO": "Phospho", "ACETYL": "Acetyl", "UBIQ": "Ubiquityl",
              "METAB": "Metabolite", "IMMUNO": "Immunoassay", "ATAC": "ATAC"}
OME_ORDER = ["RNA", "Splicing", "ATAC", "Protein", "Phospho", "Acetyl", "Ubiquityl", "Metabolite", "Immunoassay"]


def theme_pub(base_size=8):
    return theme_classic(base_size=base_size, base_family="DejaVu Sans") + theme(
        axis_line=element_line(color="#52514e", size=0.4),
        axis_ticks=element_line(color="#52514e", size=0.4),
        axis_text=element_text(color="#0b0b0b"),
        strip_background=element_blank(),
        strip_text=element_text(size=base_size, weight="bold"),
        legend_key=element_blank(),
        legend_title=element_text(size=base_size),
        panel_grid_major_y=element_line(color="#ecebe8", size=0.3),
        plot_title=element_text(size=base_size + 1, weight="bold"),
        figure_size=(3.4, 2.6),
    )
