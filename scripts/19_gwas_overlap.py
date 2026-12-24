"""Overlap of rat 8-week training effects (TOPAZ projected effects and published per-gene DA) with human complex-trait
genetics through GTEx v8 eQTL colocalization (ENLOC, coloc) and S-PrediXcan.

Analyses (outputs in --out):
  rat_effects.tsv.gz         per rat tissue x one-to-one ortholog: TOPAZ effect (total and S/O/T/V), DA z, DA selection FDR
  enrich_tissue.tsv          per rat tissue: AUC of |training effect| for colocalized genes (rcp > thr, any trait) vs genes
                             tested at GWAS loci in the matched GTEx tissue; per ranking (TOPAZ, components, DA)
  enrich_cross_tissue.tsv    same AUC for every rat tissue x GTEx tissue pair (tissue-matching control)
  enrich_trait.tsv           per trait (and trait group): AUC pooled over rat tissues (Stouffer over tissues)
  direction_trait.tsv        per trait: mean signed concordance of training effect with S-PrediXcan z at colocalized genes,
                             gene-label permutation null
  coloc_genes.tsv.gz         colocalized (gene, trait, tissue) pairs with rat effects
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyreadr
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmcfa.genetics import RAT_TO_GTEX, adjusted_enrichment, auc, direction_permutation, load_genetics, one_to_one_orthologs

ap = argparse.ArgumentParser()
ap.add_argument("--fit", default="results/fit_pvae_noatac", help="TOPAZ fit directory with full_loadings.parquet")
ap.add_argument("--pkg", default="data/MotrpacRatTraining6moData/data")
ap.add_argument("--enloc", required=True)
ap.add_argument("--spredixcan", required=True)
ap.add_argument("--coloc", default=None)
ap.add_argument("--thr", type=float, default=0.5, help="colocalization threshold (ENLOC rcp, coloc PP4)")
ap.add_argument("--case", default="rcp", choices=["rcp", "pp4", "twas", "mr"],
                help="trait gene definition: ENLOC rcp > thr, coloc PP4 > thr, |S-PrediXcan z| > twas_z, or MR FDR < mr_fdr "
                     "without significant instrument heterogeneity")
ap.add_argument("--mr", default="results/gwas/mr_results.parquet", help="output of scripts/21_gwas_mr.py")
ap.add_argument("--mr_fdr", type=float, default=0.05)
ap.add_argument("--ome", default="TRNSCRPT", choices=["TRNSCRPT", "PROT", "PHOSPHO"],
                help="training effects of RNA, protein or phosphosites (sites averaged per gene)")
ap.add_argument("--twas_z", type=float, default=4.5)
ap.add_argument("--cache", default="results/gwas", help="directory for rat_effects.tsv.gz and genetics.parquet")
ap.add_argument("--n_perm", type=int, default=10000)
ap.add_argument("--out", default="results/gwas")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
os.makedirs(args.cache, exist_ok=True)
rd = lambda f: next(iter(pyreadr.read_r(os.path.join(args.pkg, f)).values()))

# ------------------------------------------------------------------ rat effects per ortholog
orth = one_to_one_orthologs(args.pkg)
eff_file = f"{args.cache}/rat_effects.tsv.gz" if args.ome == "TRNSCRPT" else f"{args.cache}/rat_effects_{args.ome}.tsv.gz"
if os.path.exists(eff_file):
    eff = pd.read_csv(eff_file, sep="\t")
else:
    fl = pd.read_parquet(f"{args.fit}/full_loadings.parquet")
    fl = fl[fl["view"].str.startswith(f"{args.ome}_")].copy()
    fl["tissue"] = fl["view"].str.replace(f"{args.ome}_", "")
    out = fl[["tissue", "feature_ID"]].copy()
    for t in ["", "_S", "_O", "_T", "_V"]:
        out[f"topaz{t}"] = 0.5 * (fl[f"female_8w{t}"].values + fl[f"male_8w{t}"].values)
    out["topaz_f"], out["topaz_m"] = fl["female_8w"].values, fl["male_8w"].values
    out["communality"] = 1 - fl["psi"].values  # features are standardized: 1 - noise variance
    zcol = "zscore" if args.ome == "TRNSCRPT" else "tscore"
    da_rows = []
    for t in out["tissue"].unique():
        da = rd(f"{args.ome}_{t}_DA.rda")
        da = da[da["comparison_group"] == "8w"]
        z = da.pivot_table(index="feature_ID", columns="sex", values=zcol)
        lfc = da.pivot_table(index="feature_ID", columns="sex", values="logFC")
        sel = da.groupby("feature_ID")["selection_fdr"].first()
        da_rows.append(pd.DataFrame(dict(tissue=t, feature_ID=z.index, da_z=(z["female"] + z["male"]).values / np.sqrt(2),
                                         da_lfc=0.5 * (lfc["female"] + lfc["male"]).reindex(z.index).values,
                                         da_fdr=sel.reindex(z.index).values)))
    out = out.merge(pd.concat(da_rows), on=["tissue", "feature_ID"], how="left")
    if args.ome == "TRNSCRPT":
        out = out.rename(columns={"feature_ID": "rat_gene"})
    else:  # protein accession (phosphosite suffix removed) -> rat Ensembl gene; features averaged per gene
        f2g = rd("FEATURE_TO_GENE.rda").dropna(subset=["feature_ID", "ensembl_gene"]).drop_duplicates("feature_ID")
        f2g = f2g.set_index("feature_ID")["ensembl_gene"]
        base = out["feature_ID"].where(out["feature_ID"].isin(f2g.index),
                                       out["feature_ID"].str.replace(r"_[A-Za-z0-9]+$", "", regex=True))
        out["rat_gene"] = base.map(f2g)
        num = [c for c in out.columns if c not in ("tissue", "feature_ID", "rat_gene")]
        out = out.dropna(subset=["rat_gene"]).groupby(["tissue", "rat_gene"])[num].mean().reset_index()
    eff = out.merge(orth, on="rat_gene", how="inner")
    eff.to_csv(eff_file, sep="\t", index=False, float_format="%.5g")
print("rat effects", eff.shape, eff["tissue"].nunique(), "tissues", flush=True)
eff["da_sig"] = -np.log10(eff["da_fdr"].clip(lower=1e-300))  # MoTrPAC training-regulation evidence (any time point)
RANKS = ["topaz", "topaz_S", "topaz_O", "topaz_T", "topaz_V", "da_z", "da_sig", "communality"]

# ------------------------------------------------------------------ human genetics
gfile = f"{args.cache}/genetics.parquet"
gtex = sorted(set(RAT_TO_GTEX.values()))
if os.path.exists(gfile):
    gen = pd.read_parquet(gfile)
else:
    gen = load_genetics(args.enloc, args.spredixcan, gtex, coloc_dir=args.coloc)
    gen.to_parquet(gfile)
if args.case == "mr":  # universe: genes with at least one eQTL instrument; z replaced by the IVW MR z-score
    mr = pd.read_parquet(args.mr).dropna(subset=["mr_p"])  # genes whose instrument weights are all zero
    mr["q"] = mr.groupby(["trait", "gtex_tissue"])["mr_p"].transform(lambda p: stats.false_discovery_control(p))
    gen = mr.rename(columns={"mr_z": "z"})
    gen["universe"] = True
    gen["case"] = (gen["q"] < args.mr_fdr) & ~(gen["Q_p"] < 0.05)
elif args.case == "twas":  # universe: genes with a prediction model; cases: transcriptome-wide significant
    gen["universe"] = gen["z"].notna()
    gen["case"] = gen["z"].abs() > args.twas_z
else:  # universe: genes whose cis window overlaps a GWAS locus with eQTL data (tested by ENLOC)
    gen["universe"] = gen["rcp"].notna()
    gen["case"] = gen[args.case] > args.thr
gen = gen[gen["universe"]]
print("genetics", gen.shape, gen["trait"].nunique(), "traits", flush=True)


def trait_group(t):
    t = t.lower()
    if t.startswith("astle"):
        return "blood cells"
    keys = {"cardiometabolic": ["cad", "diabetes", "body_mass", "body_fat", "magnetic", "magic", "hypertension",
                                "cholesterol", "heart_attack", "gout", "vascular", "glgc", "icbp", "diagram", "giant_whr",
                                "ckdgen", "heartrate", "adipogen", "stroke"],
            "immune": ["crohn", "bowel", "colitis", "lupus", "arthritis", "asthma", "eczema", "sclerosis", "psoriasis",
                       "spondylitis", "hayfever", "thyroid", "type_1", "ra_okada", "allergic"],
            "psychiatric/neuro": ["scz", "schizo", "adhd", "depress", "neurotic", "alzheimer", "parkinson", "migraine",
                                  "epilep", "psychiatric", "intelligence", "education", "intracraneal"],
            "sleep": ["sleep", "insomnia", "chronotype", "morning"],
            "anthropometric": ["height", "birth", "bw3", "balding", "forearm", "osteopor"],
            "thrombosis": ["dvt", "clot", "thromb"]}
    for g, ks in keys.items():
        if any(k in t for k in ks):
            return g
    return "other"


# adverse direction: +1 if higher trait value / case status is adverse for cardiometabolic health, -1 if protective
ADVERSE = {"CARDIoGRAM_C4D_CAD_ADDITIVE": 1, "UKB_20002_1223_self_reported_type_2_diabetes": 1,
           "UKB_21001_Body_mass_index_BMI": 1, "UKB_23099_Body_fat_percentage": 1, "MAGNETIC_LDL.C": 1,
           "MAGNETIC_IDL.TG": 1, "MAGNETIC_HDL.C": -1, "MAGIC_FastingGlucose": 1, "MAGIC_ln_FastingInsulin": 1,
           "UKB_20002_1065_self_reported_hypertension": 1, "UKB_20002_1473_self_reported_high_cholesterol": 1,
           "UKB_6150_1_Vascular_or_heart_problems_diagnosed_by_doctor_Heart_attack": 1,
           # extended traits (MR only)
           "GLGC_Mc_LDL": 1, "GLGC_Mc_TG": 1, "GLGC_Mc_HDL": -1, "ICBP_SystolicPressure": 1, "ICBP_DiastolicPressure": 1,
           "DIAGRAM_T2D_TRANS_ETHNIC": 1, "GIANT_WHR_Combined_EUR": 1, "CKDGen_Chronic_Kidney_Disease": 1,
           "HRGene_HeartRate": 1, "ADIPOGen_Adiponectin": -1, "ISGC_Malik_2016_METASTROKE_all_strokes": 1}

# ------------------------------------------------------------------ enrichment: rat tissue x GTEx tissue
for r in RANKS:
    eff[f"abs_{r}"] = eff[r].abs()
gene_any = gen.groupby(["gtex_tissue", "gene"])["case"].any().rename("case").reset_index()
rows = []
for t, et in eff.groupby("tissue"):
    for gt, gg in gene_any.groupby("gtex_tissue"):
        m = et.merge(gg, left_on="human_gene", right_on="gene", how="inner")
        for r in RANKS:
            a, p, n = auc(m[f"abs_{r}"], m["case"])
            row = dict(tissue=t, gtex_tissue=gt, matched=RAT_TO_GTEX.get(t) == gt, ranking=r, auc=a, p=p, n_case=n,
                       n=len(m))
            if RAT_TO_GTEX.get(t) == gt and r != "communality":
                row["adj_coef"], row["adj_z"], row["adj_p"] = adjusted_enrichment(m[f"abs_{r}"], m["case"], m["communality"])
            rows.append(row)
cross = pd.DataFrame(rows)
cross.to_csv(f"{args.out}/enrich_cross_tissue.tsv", sep="\t", index=False, float_format="%.5g")
mt = cross[cross["matched"]].copy()
mt["z"] = stats.norm.isf(mt["p"] / 2) * np.sign(mt["auc"] - 0.5)
mt.to_csv(f"{args.out}/enrich_tissue.tsv", sep="\t", index=False, float_format="%.5g")
print(mt[mt["ranking"].isin(["topaz", "da_z", "communality"])].pivot(index="tissue", columns="ranking", values=["auc", "p", "adj_z"]).round(3))
summ = (cross.assign(z=stats.norm.isf(cross["p"] / 2) * np.sign(cross["auc"] - 0.5))
        .groupby(["ranking", "matched"]).agg(mean_auc=("auc", "mean"), mean_z=("z", "mean"), n=("auc", "size")))
print(summ.round(3))

# ------------------------------------------------------------------ enrichment per trait (pooled over rat tissues)
eff["gtex_tissue"] = eff["tissue"].map(RAT_TO_GTEX)
mg = eff.merge(gen, left_on=["gtex_tissue", "human_gene"], right_on=["gtex_tissue", "gene"])
rows = []
for k, gk in mg.groupby("trait"):
    for r in RANKS:
        zs, ws, nc = [], [], 0
        for t, gt in gk.groupby("tissue"):
            a, p, n = auc(gt[f"abs_{r}"], gt["case"])
            if n == 0 or not np.isfinite(a):
                continue
            zs.append(stats.norm.isf(p / 2) * np.sign(a - 0.5))
            ws.append(np.sqrt(n))
            nc += n
        if not zs:
            continue
        z = np.dot(ws, zs) / np.sqrt(np.dot(ws, ws))
        rows.append(dict(trait=k, group=trait_group(k), ranking=r, z=z, p=2 * stats.norm.sf(abs(z)), n_case=nc))
tr = pd.DataFrame(rows)
tr = tr.dropna(subset=["p"])
tr["q"] = tr.groupby("ranking")["p"].transform(lambda p: stats.false_discovery_control(p))
tr.to_csv(f"{args.out}/enrich_trait.tsv", sep="\t", index=False, float_format="%.5g")
print(tr[tr["ranking"] == "topaz"].sort_values("p").head(15)[["trait", "group", "z", "p", "q", "n_case"]])

# ------------------------------------------------------------------ direction at colocalized genes
cases = mg[mg["case"] & mg["z"].notna()].copy()
cases["sign_z"] = np.sign(cases["z"])
cases.to_csv(f"{args.out}/coloc_genes.tsv.gz", sep="\t", index=False, float_format="%.5g")
rows = []
for r in ["topaz", "topaz_S", "topaz_T", "topaz_V", "da_z"]:
    E = eff.pivot_table(index="human_gene", columns="tissue", values=r)
    E = E.rank(pct=True) * 2 - 1  # signed rank within tissue in (-1, 1]
    E = E.where(eff.pivot_table(index="human_gene", columns="tissue", values=r).notna())
    for k, ck in cases.groupby("trait"):
        s, p, mu, sd, n = direction_permutation(ck[["gene", "tissue", "sign_z"]], E, n_perm=args.n_perm)
        rows.append(dict(trait=k, group=trait_group(k), ranking=r, stat=s, null_mean=mu, null_sd=sd, p=p, n_pairs=n,
                         adverse=ADVERSE.get(k, 0)))
    # pooled cardiometabolic: sign flipped so negative = training moves expression in the protective direction
    adv = cases[cases["trait"].isin(ADVERSE)].copy()
    adv["sign_z"] = adv["sign_z"] * adv["trait"].map(ADVERSE)
    pairs = adv[["gene", "tissue", "sign_z"]]
    s, p, mu, sd, n = direction_permutation(pairs, E, n_perm=args.n_perm)
    rows.append(dict(trait="cardiometabolic (adverse-oriented, pooled)", group="cardiometabolic", ranking=r, stat=s,
                     null_mean=mu, null_sd=sd, p=p, n_pairs=n, adverse=1))
dr = pd.DataFrame(rows)
dr.to_csv(f"{args.out}/direction_trait.tsv", sep="\t", index=False, float_format="%.5g")
print(dr[dr["ranking"] == "topaz"].sort_values("p").head(15)[["trait", "stat", "null_mean", "p", "n_pairs"]])
print(dr[dr["trait"].str.startswith("cardiometabolic")])
