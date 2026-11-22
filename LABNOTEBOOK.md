# Lab notebook: tensor MCFA for MoTrPAC PASS1B

## Data (scripts/01_prepare_data.py)
- Source: MoTrPAC `MotrpacRatTraining6moData` (normalized data, DA tables, feature-to-gene maps) plus full ATAC normalized data from the package's external bucket.
- Animals aligned on `pid` across all (ome, tissue) views. 71 animals (6-month-old F344 rats; control, 1w, 2w, 4w, 8w endurance training; both sexes). Outlier vials from `OUTLIERS` removed.
- 8 omes: RNA, ATAC, protein, phospho, acetyl, ubiquityl, metabolomics, immunoassay. 81 views total, 75 after excluding testes/ovary (see below).
- Feature selection: features with <=20% missing; top 2000 by variance for RNA/protein/ATAC, 1500 for PTMs, all metabolites/immunoassay analytes. Each feature standardized. Full (unselected) RNA/protein/phospho matrices also saved for projecting loadings onto all genes.
- Missingness is structured: RNA/ATAC ~50 animals, proteomics ~60, immunoassay 30 (15 per sex-specific tissue), metabolomics 25-50.
- Covariates chi_n (d=10): intercept, male, group dummies (1w,2w,4w,8w), male x group.

## Model components (tmcfa/)
- `blocks.py`: latent blocks S (all views), O:ome, T:tissue (only when >=2 views share the ome/tissue), V:view.
- `model_em.py` (tMCFA): y_n^v = mu_v + Lambda_v f_n[blocks(v)] + eps, f_n ~ N(B chi_n, diag(s2)), diagonal Psi_v. Exact E-step with element-wise missingness (per-sample K x K posterior; K ~ 500), M-step per-feature ridge solves (batched on GPU, float64). Block-pooled ARD on loading columns. Optional guidance-graph Laplacian penalty in the M-step (RNA-protein, RNA-ATAC promoter, protein-PTM links within tissue; 6430 edges). `project_features` gives loadings for unselected features given the fitted posterior.
- `convex.py`: overlapping-group nuclear-norm decomposition (shared, ome, tissue, view components each N x P; nuclear norm over column-concatenated views of each group), lam_b = c (sqrt(N_b)+sqrt(P_b)), FISTA with restart.
- `pvae.py`: partial VAE (point-net encoder over observed elements with learned feature embeddings), pooled per view, then summed over views of each latent block; block-type heads give q(f_b); linear structured decoder identical to tMCFA; ARD on decoder columns; random view/element dropout of encoder inputs.
- `simulate.py`: generative tMCFA simulator using the real view structure, covariates and view-level missingness.
- `metrics.py`, `enrich.py` (gseapy prerank on human orthologs), `graph.py`, `plotting.py`.

## Findings / decisions log
- 2026-11-01. EM without ARD is monotone in marginal log-likelihood (sanity check). On simulated data, block-pooled ARD is robust to over-specified dimensions while per-view ARD fails (shared block absorbs everything).
- Simulation (p=100/view): tMCFA held-out-view relative error 0.36 vs partial VAE 0.48 vs convex 0.65; tMCFA best block recovery except V.
- Real data, point-estimate ARD: B and loadings trade off scale (ARD rewards lambda -> 0 with log penalty while B grows unpenalized); with an N(0,1) prior on B it still occurs because the ARD log-reward grows with p. Consequence: training-associated factors become near-deterministic functions of the design (large B), so tMCFA acts as a structured reduced-rank regression for training effects plus a residual factor model. F-tests of posterior factor means against covariates are therefore circular -> inference by within-sex permutation of training group (scripts/06_permutation.py).
- Alternatives tried and rejected (held-out-view R^2 on a tuning split, seed 99): variational ARD (E[lambda^2]) 0.03-0.07; bounded alpha (alpha_max 10-1000) overfits (-0.3 to -0.7); per-factor prior variance with unit-scale renormalization (PX-style) removes pruning entirely and overfits (-0.8); fixed small dimensions without ARD (1-5 per block) -0.2 to -0.6.
- Sex-specific tissues (testes, ovary) cause exploding predictions (sex collinear with intercept); excluded.
- Noise variances collapse in small views (immunoassay n=30); psi floor 0.1 + inverse-gamma(5, 2.5) prior.
- Remaining failure mode: animals whose observed views place them at the extremes of an ome-level factor (3-5 population SD, precisely estimated) receive extrapolated predictions in held-out views. Linear EM models are less robust here than the amortized partial VAE.
- Key baseline: a sex-only covariate predictor reaches held-out R^2 0.10, so individual-level cross-view covariation beyond sex is weak at N=71; sex+group covariates overfit (R^2 -0.05).
- Guidance graph: gamma in {1,10,100} changes held-out R^2 by <0.003 (negligible).
- Convex model: best c ~0.05-0.1 (held-out R^2 0.09).
- Final tMCFA configuration: dims (10,5,5,5), block ARD, B ~ N(0,1), psi floor 0.1.

## PPCA aggregation solvers at full scale (1.2M features, N=71)
- Partial VAE previously OOM'd on the communality-selected data: dense masked P x K loadings, and PCG matvec padded views into size buckets (ATAC bucket 11 x 210k features, N x 11 x 4 x 210k intermediates per iteration kept for backward). Fixed with packed per-view loadings (P x max cols per view) and per-view, feature-chunked (64k), checkpointed loops for both forming P_nb and the PCG matvec.
- fwd+bwd time / peak memory / rel. error vs exact:
  - d=16: exact 0.27s 2.5GB; pcg0 0.08s (50%); pcg3 0.45s (24%); pcg10 1.11s (5%)
  - d=32: exact 0.24s 3.3GB; pcg3 0.54s 2.7GB (14%)
  - d=64: exact 0.64s 5.9GB; pcg3 0.81s 3.1GB (6%)
- With N=71 the cost is forming P (N P d^2), not the Cholesky (N n_blocks d^3); a PCG iteration costs about as much as forming P. Exact is faster up to d=64; PCG only saves memory. Use the exact solve.
- Comparison on processed_sel (seed 99, mean per-view held-out R^2): convex 0.128, tMCFA 0.087, hVAE-MLP 0.045, cov-only 0.005, hVAE linear -0.042.
- PPCA partial VAE (exact solve, linear decoder): mean per-view 0.164 (best; TRNSCRPT 0.157, IMMUNO 0.111), pooled 0.016 (ATAC -0.02). With MLP decoder: -0.531 (overfits, as with mean/attention pooling on the 2000-feature data).

## Debugging the hierarchical VAE (held-out view R^2 0.07 vs partial VAE 0.15)
Split seed 0, processed_sel, linear decoder, 3000 steps. frac = tr(Lambda Lambda^T) / (tr(Lambda Lambda^T) + tr D), median over views.
| variant | frac | active factors | held-out mean-view R^2 |
|---|---|---|---|
| base | 0.015 | 109/475 | 0.031 |
| ARD from step 1500 | 0.15 | 306 | -0.42 |
| no ARD | 0.34 | 475 | -0.61 |
| D_v ~ IG(2, 0.05) | 0.14 | 210 | -0.16 |
| D_v = 0.1 | 0.96 | 353 | -1.00 |
| D_v = 0.01 | 0.99 | 410 | -1.86 |
| D_v = 0.1, k_view 10 | 0.96 | 540 | -0.43 |
In-sample R^2 is 0.83 in every case. The learned D_v acts as unpenalized view-private factors and absorbs most embedding variance; forcing variance through the factors keeps hundreds of factors active (ARD on q_v rows is weak) and overfits. Hypothesis under test: the partial VAE trains with view/element dropout on the encoder input, which makes part of its objective held-out-view prediction; the hVAE was trained with view_drop=0.
- Dropout test (same split): partial VAE 0.155 (in-sample 0.53); partial VAE without view/element dropout 0.079 (in-sample 0.64); hVAE base 0.033 (in-sample 0.83); hVAE with view dropout 0.2: -5.40 (with D_v prior: -5.43; frac 0.86, ~385 active factors; IMMUNO -18.6).
- Conclusion: about half of the partial VAE's advantage is input dropout (a held-out-view prediction objective); the rest is regularization from the amortized encoder (lower in-sample fit). The hVAE's exact per-animal posterior fits observed views closely; D_v absorbs embedding variance, so ARD prunes cross-view factors; forcing variance through factors (fixed D, dropout) keeps hundreds of factors active (ARD pools over q_v rows) and overfits N=71. hVAE kept as is, reported as a negative result for held-out prediction (competitive for effect estimation).

## Amortized q(f) for the hierarchical VAE (split seed 0, mean per-view held-out R^2)
| encoder | dropout | q(u|f,y) mask | R^2 | active factors | frac |
|---|---|---|---|---|---|
| exact | none | - | 0.033 | 109 | 0.015 |
| PPCA (partial-VAE encoder) | 0.2/0.2 | input | -1.21 | 324 | 0.69 |
| PPCA | 0.2/0.2 | full | 0.157 | 7 | 0.002 |
| PPCA | none | - | 0.140 | 6 | 0.002 |
| hierarchical (exact view messages, block-diag Gaussian + residual net) | 0.2/0.2 | input | -2.00 | 341 | 0.70 |
| hierarchical | 0.2/0.2 | full | 0.142 | 19 | 0.006 |
| hierarchical | none | - | 0.143 | 32 | 0.015 |
| partial VAE (reference) | 0.2/0.2 | - | 0.155 | - | - |
- Amortized/approximate q(f) closes the gap: ARD keeps 6-32 factors instead of 109 (exact). Reconstructing dropped views' embeddings from f alone (u mask = input) breaks every variant. Dropout adds little once q(f) is amortized.
- Block-diagonal q(f) without the residual network (mean-field across blocks, exact view messages): 0.138, 29 active factors. Nearly all of the gain over the exact posterior (0.033) comes from dropping cross-block couplings in q(f), not from the learned network (+0.005). Interpretation: the factorized posterior's over-pruning (MacKay 2001; Turner & Sahani 2011) acts as a regularizer that favours few factors, which transfer better to held-out views with N=71.
- E-step / q(f) ablation (same split): tMCFA exact 0.135, block mean-field (exact means, blockdiag covariance) 0.136, decoupled blocks 0.122. hVAE with block mean-field q(f) (exact means): 0.014, 84 active factors, i.e. no better than exact. Correction to the interpretation above: the hVAE gain comes from decoupled block means (each block inferred from the view messages ignoring the other blocks, as the partial-VAE encoder also does through per-block pooling), not from mean-field covariance underestimation. For tMCFA the decoupled E-step hurts.

## Full benchmarks on the communality-selected data (68 views, 1.2M features)
- Held-out views, 5 splits, mean per-view R^2 (mean ± s.d.): partial VAE 0.153 ± 0.012 (best in all splits); FA per view 0.139; convex 0.133; decoupled tMCFA 0.130 ± 0.010; MCFA 0.130; decoupled hVAE (linear) 0.121 ± 0.016; tMCFA 0.113 ± 0.031; hVAE exact (MLP) 0.068; covariates -0.006. tMCFA fails on IMMUNO (-0.20); convex best on IMMUNO (0.12), worst on RNA/protein/phospho.
- Effects under structured missingness (corr with hidden-half OLS; RNA/protein/phospho): OLS subsample 0.20/0.24/0.20; convex 0.20/0.24/0.20; hVAE exact 0.17/0.24/0.18; decoupled hVAE 0.18/0.23/0.16; tMCFA 0.14/0.11/0.15; partial VAE 0.14/0.13/0.12.
- Simulations (3 seeds): tMCFA best at noise 0.5/1.0 (held-out 0.74/0.58, effects 0.90/0.88); partial VAE (PPCA) matches on held-out; PPCA pooling > mean pooling everywhere; hVAE exact worse than MCFA, fails at noise 2 (-0.08).
- Paper: results (simulations, held-out, hVAE diagnosis, effects), discussion, abstract rewritten; figs 2-3 regenerated; Supplementary Tables S1 (PCG) and S2 (hVAE diagnostics). The variance/effect partition and GSEA figures came from the earlier 2000-feature fit and were removed from the results until the interpretive fit is redone on the new data.

## Interpretation with the partial VAE (communality-selected data)
- Fit: partial VAE, PPCA pooling, linear decoder, k = (10, 5, 5, 5), 3000 steps, seed 0 (scripts/03_fit_motrpac.py --model pvae). Factor posterior = encoder output with all data observed. Projection of all measured RNA/protein/phospho features onto q(f): ridge regression with the fitted ARD precisions (PVAEWrapper.project_features).
- 124 active factors (10 shared, 11 ome, 45 tissue, 58 view); 57 associated with training (F-test on posterior means, BH 5%).
- Variance partition (mean over views): shared 0.15, ome 0.04, tissue 0.09, view 0.06. Training-effect partition: RNA mostly tissue (0.42) and view (0.44); protein/phospho mostly view (0.72/0.70); metabolites mostly ome (0.90); ATAC tissue (0.59) and shared (0.32); immunoassay shared (0.59).
- Agreement of 8-week effects with published DA logFC (median over views): RNA 0.22 (OLS on the same data 0.48), protein 0.45 (OLS 0.998, which is nearly the DA itself); the model shrinks effects (see benchmarks).
- Permutation null (20 permutations of training group within sex, partial VAE refit) and GSEA (total, per-block, OLS baseline ranking) queued/running.

## Published baselines
- MOFA+ (mofapy2): one set of factors for all views with view x factor ARD + spike-and-slab; K = 50 (must be < N, PCA initialization). On all 1.2M features the GPU mode is ~51 s/iteration (mostly CPU numpy), so MOFA+ is fitted on the 2000 most variable features per view (its recommended practice; ~4 s/iteration, ~240 iterations to converge) and all features are projected onto q(Z) by ridge regression. Effects: two-stage (regress E[Z] on the design). Block partition: factors typed post hoc from the views where they explain more than twice the chance R^2 (2/n_v, since a regression-fitted factor explains ~1/n_v of noise); the fixed 0.5% threshold typed every factor as shared.
  - Simulations: held-out 0.38/0.35/0.20 at noise 0.5/1/2 (tMCFA 0.74/0.58/0.21), effects 0.82/0.80/0.76; in-sample 0.89 vs held-out 0.35-0.40 in a diagnostic run: 50 factors shared by 68 views absorb view-private variation, so held-out predictions carry noise.
  - Full-data fit: effects agree with DA much better than the partial VAE's (protein 0.85 vs 0.45), since two-stage regression does not shrink.
- BIDIFAC+ (Lock, Park, Hoadley 2022): no R on this machine, so ported from the authors' R code to torch (tmcfa/bidifac.py) with N x N Gram matrices. Views scaled to unit noise variance (median-based MP estimate), lambda = 1. With the fixed tMCFA modules (shared, ome, tissue, view) the objective equals ConvexTMCFA on noise-scaled data with c = 1: the two solutions agree to 1.2% relative squared difference in a simulation (noise 1). In that simulation BIDIFAC+ (fixed) held-out 0.364, BIDIFAC+ (search, 15 modules) 0.375, our convex (c = 0.1, unscaled) 0.305; the searched modules mix views from several omes and tissues and do not recover the simulated blocks. Eigendecompositions moved to float64 after an eigh convergence failure in float32.
- BMTF (Khan and Kaski 2014): Gibbs sampler ported from the R code (tmcfa/bmtf.py). One tensor per ome (animals x features x tissues; features matched across tissues), CP-type components X (animals) x U (tissues, shared across omes) x W_m (features), spike-and-slab ome x component activity, element-wise ARD, one noise precision per ome; missing animal-tissue slices and absent features marginalized through a separable mask, isolated missing values imputed (EM-type, as the R code). 3000 burn-in + 1000 samples (R default 10000 + 1000), K = 50; 0.6 s/iteration on the real data. ATAC enters as gene-level accessibility (scripts/10_atac_gene.py): peaks in the gene body or within 1 kb upstream of the TSS of their nearest gene, summed on the linear scale, log2(1 + sum), standardized; ~24k genes per tissue from 495k of 1.21M peaks. BMTF's ATAC held-out R^2 is scored on gene-level data (with a matching gene-level covariate baseline). Simulations from the tMCFA model have no matched features, so BMTF is not run there (CP structure misspecified: held-out equal to covariates in a test).

### GSEA of partial VAE training effects vs per-feature regression (2026-11-03)
- Preranked GSEA (Hallmark, Reactome, KEGG) on RNA, protein and phospho views, ranking by the partial VAE 8-week effect (total and S/O/T/V components, plus active factor loadings) and by the per-feature OLS 8-week effect on all measured features.
- The partial VAE gives more gene sets at FDR < 0.05 than OLS in 70–80% of views (median per view: Hallmark 16 vs 9, Reactome 140 vs 65, KEGG 57 vs 29).
- NES agreement between the two rankings, median correlation per view: RNA 0.56, protein 0.61, phospho 0.43. It is negative in RNA VENACV and HIPPOC.
- Caveat: model effects are low-rank projections, so genes' scores are correlated through shared loadings, and gene-set permutation does not account for this. The higher counts are not by themselves evidence of better power.
- Figures: fig5 (RNA and protein Hallmark heatmaps), fig5c (significant set counts vs OLS), fig5d (NES correlation), fig6 (S/T/V components, RNA).

### MOFA+ held-out view prediction (2026-11-03)
- MOFA+ held-out R² on real split 0 is strongly negative: mean per view −4.0 on all features, −16 on the fitted top-variance features; RNA −15. The projection of the remaining features is not the cause.
- Cause: factors whose values are near zero (sd ≈ 0.1) for training animals observed in a view, but large (|z| 2–7) for some held-out animals, driven by those animals' other views. The view's loadings are then extrapolated, giving predictions 5–20× the data scale for those animals (TRNSCRPT_BAT, TRNSCRPT_BLOOD, METAB_HEART). This persists with K = 15 and 300 features per view.
- Re-inferring factors under a factor-wise empirical prior N(0, mean E[z²]) made it worse (the prior variance includes the held-out animals' large values). Reverted; MOFA+ is reported with its native imputation.

### GSEA label-permutation null (2026-11-03)
- 5 within-sex permutations of training-group labels (same as the effect permutation null). The partial VAE was refit and projected onto all measured genes; OLS was rerun on the permuted design. Preranked GSEA was then run as for the observed data (`scripts/12_gsea_null.py`).
- Gene sets at FDR < 0.05 per view under permuted labels, median: OLS Hallmark 5, Reactome 29, KEGG 11; partial VAE Hallmark 14, Reactome 116, KEGG 49. Observed medians: OLS 9/65/29, partial VAE 16/140/57.
- Fraction of null tests with nominal p < 0.05: OLS 0.21, partial VAE 0.31. Gene-set-permutation GSEA is miscalibrated for both, more so for the model (low-rank effects correlate genes through shared loadings).
- Reactome: the observed count exceeds the maximum of the 5 permutations in 5 of 31 views for the partial VAE (PHOSPHO_LIVER, PHOSPHO_WATSC, PROT_SKMGN, TRNSCRPT_BLOOD/COLON) and in 9 of 31 for OLS. Most per-view GSEA results are within the label-permutation null for both rankings, so the higher model counts are mostly inflation.

### Correlation-adjusted gene set tests: low-rank CAMERA for the partial VAE (2026-11-04)
- `tmcfa/camera.py`, `scripts/13_camera.py`. The projected effect of feature d is e_d = l_d^T beta (l_d: projected loadings, beta: 8-week effect on the factors, averaged over sexes). The set statistic, mean standardized effect in the set minus outside, is a_S^T beta, so its variance a_S^T Sigma a_S is exact under the model's low-rank covariance. This replaces CAMERA's estimated VIF.
- To avoid the circularity of encoder means (which see the design), factors are re-inferred by the exact Gaussian posterior under the fitted linear decoder with prior N(0, I). beta and Sigma come from regressing these posterior means on the design. Calibration at the factor level: null z from 2000 within-sex label permutations has median sd 1.03.
- Baseline: CAMERA (no moderation) on per-feature regression, with residual correlations.
- Gene sets at FDR < 0.05, total over 31 views (median per view):

  | Method | Hallmark | Reactome | KEGG |
  |---|---|---|---|
  | Partial VAE | 261 (5) | 4530 (84) | 1424 (13) |
  | Regression | 26 (0) | 212 (1) | 153 (0) |

  Strongest partial VAE views are RNA BAT/BLOOD/SKMGN/SKMVL, protein LIVER/SKMGN and phospho LIVER. Set z-scores correlate with regression CAMERA z at 0.83–0.90 per ome.
- Caveat: the test conditions on the loadings, which were fit with the real labels. Validation queued: the same test on 5 refits with permuted labels (`12_gsea_null.py --save_model`, `13_camera.py --perm b`), where the FDR < 0.05 rate should be near zero.

### BMTF divergence and CAMERA validation (2026-11-04)
- BMTF with the authors' defaults (element-wise ARD, Gamma(1, 1)) diverged on real data: loadings reached 1e5 after the spike-and-slab started, held-out R² was −2e5, and Cholesky later failed. Cause: a loading with no data behind it (component with near-zero tissue profile in an ome's tissues) does a random walk under element-wise ARD (E[w²] grows by about 2 per iteration). Switched to the authors' view-wise ARD option (elementwiseAlpha = FALSE): loadings stay bounded and split 0 held-out R² per ome is 0.12–0.19 for protein, acetyl, ubiquityl, metabolites and immunoassays. RNA is still strongly negative (VENACV −1222): animals missing a tissue get scores on components unconstrained by that tissue, the same failure as MOFA+. Reported as is.
- Low-rank CAMERA on 5 partial VAE refits with shuffled labels: fraction of null tests with p < 0.05 is 0.059 (p < 0.001: 0.0013); regression CAMERA 0.046 (0.0010). Reactome sets at FDR < 0.05 per shuffle (partial VAE): 13, 0, 465, 0, 2 (mean 96) vs 4530 observed, an empirical FDR of about 2%. Null hits cluster in single views (shuffle 2: PHOSPHO_CORTEX 447), as expected when one chance factor-level effect propagates to many correlated sets.

### Paper: interpretation and gene set tests (2026-11-04)
- New results subsections: partition of variance and training effects with permutation test (Fig 4), low-rank CAMERA (Fig 5: Hallmark z heatmaps for RNA/protein, Reactome counts observed vs shuffled refits; Fig 6: S/T/V components), GSEA vs CAMERA calibration (Fig S1). Methods: "Inference and enrichment" rewritten with the low-rank CAMERA derivation; discussion paragraph; abstract sentence.
- Component tests: shared factors carry interferon-α increases in 9 RNA views and Myc-target decreases in muscle/heart/liver/BAT (opposite in kidney/spleen/colon). Tissue factors give few enriched sets (445 Reactome vs 8824 shared).
- Preranked GSEA figures were replaced by CAMERA-based figures; GSEA outputs are kept for Fig S1.

### BIDIFAC+ module search speed (2026-11-05)
The greedy view search (bidifac.cycle) runs, per module and search iteration, V steps of batched eigendecompositions of N x N view-Gram sums (N = 71 animals, about V^2/2 = 2300 per module, 20 modules, about 100 iterations until convergence after annealing). On the GPU these small batched eigensolves are latency-bound (about 90 ms per batch of 34), so one search took 3.3 h. The Grams are now moved to the CPU for the search (about 4 ms per batch); the module updates stay on the GPU. Same result on a synthetic check (identical module set, objective equal to 1e-15 relative).

### Partial VAE training effects: diagnosis (2026-11-05)
In the effect benchmark the partial VAE is near the bottom (corr with hidden-half OLS: PROT 0.13, PHOSPHO 0.12, RNA 0.14), although it is best at held-out prediction. Diagnostic on PROT split 0 (scripts/diag_effects.py, same fit, different read-outs; 36 animals observed):
- L B C with B from training (benchmark): 0.092. B is far from its optimum given the encoder: corr(B, OLS of encoder means on X) = 0.52, norm 0.08 of the observed-half OLS effects. With no prior on B, the optimal B given q is that OLS; the encoder, which takes X as input, and B co-adapt, and B stays near its zero start.
- L (OLS of encoder means on X) C: 0.156; with exact decoder-only posterior means: 0.157; OLS of reconstructions on X: 0.151.
- Per-feature OLS on the observed half: 0.227; OLS effects projected onto the top 25 PCs of each view: 0.216 (10 PCs: 0.203). A 25-dimensional effect space is not the main limit.
So about half the gap is the poorly fitted B and the rest is in how the loadings and factors read out the effects.
Fix attempts (2026-11-06): setting B to its closed form (update_B) every 10 training steps collapsed the model on PROT split 0 (effect corr 0.004; encoder means explained by X with median R^2 0.97, effect norm 3.6x OLS): the encoder takes X as input, and B and the encoder drift together. Adopted instead: B trained by Adam as before and set once to its closed form after training (b_update="final", the default). This equals the two-stage read-out (0.156 above). Partial VAE rows of both benchmarks are being rerun; the previous rows are kept in results/*_pvae_adamB.tsv.
B-prior diagnostics (PROT split 0, 2026-11-07), corr with hidden-half OLS of L B C / two-stage on exact posterior / ||L||^2:
- iter, flat prior: 0.004 / 0.012 / 2962 (collapse reproduced; factors 97% explained by X)
- iter, N(0, 1) prior on B: 0.052 / 0.056 / 397 (no blow-up, effect norm 0.10 of OLS, but effects still poor)
- final, N(0, 1) prior: 0.155 / 0.166 / 319; final, flat (earlier): ~0.156 / 0.157
The loadings grow rather than shrink in the collapsed fit, so the ARD scale-drift explanation proposed earlier is wrong. Iterative closed-form B degrades the decoder itself (exact-posterior read-out also fails), with or without a prior; the cause is not identified. The B prior makes no difference for the final update. Kept: b_update="final", b_prior=0. Benchmark (both splits, final B): PROT 0.177, PHOSPHO 0.161, TRNSCRPT 0.228 (was 0.129, 0.122, 0.143); held-out mean R^2 down by ~0.005.
Main fit refit with closed-form B after training (2026-11-07). Training is unchanged (same seed), so loadings, factors, variance explained and the CAMERA results are identical to the previous fit. Training-effect partition moved toward shared factors (PROT S 0.12 -> 0.31, V 0.72 -> 0.53; METAB O 0.90 -> 0.69). Permutation test (20 refits): 33 of 68 views significant (was 25), METAB 13/17, RNA 7 (adrenal, blood, heart, liver, lung, gastrocnemius, subcutaneous WAT), PROT 3 (heart, gastrocnemius, subcutaneous WAT). Previous outputs in results/fit_pvae_adamB/.

### 2026-11-07: simulations with closed-form B
Reran the partial VAE simulation rows with B set in closed form after training. Changes are within replicate noise (held-out R² 0.725 vs 0.735 at noise 0.5; effect corr 0.876 vs 0.872; noise 2 effects 0.759 vs 0.735). Block errors unchanged. Note: the partial VAE has lower per-block errors than tMCFA (shared 0.11 vs 0.22 at noise 0.5) but higher total-signal error (0.18 vs 0.07); tMCFA's block errors partly cancel. Fig 2 regenerated with BIDIFAC+ (held-out 0.53/0.40/0.18), fixed modules (0.50/0.38/0.17) and MOFA+ (0.38/0.35/0.20); neither recovers ome/tissue/view blocks (error ≈ 1). Simulation paragraph updated accordingly (it previously said tMCFA recovered each block best, which panel c contradicts).

### 2026-11-07: BMTF in simulations
Added BMTF to 02_simulations.py (3000 burn-in + 1000 samples, K = 50, ~22 min per fit). Simulated views have no matched features, so feature j of each view in an ome is treated as the same feature (CP structure misspecified, loadings independent across tissues). Held-out R² 0.40 / 0.34 / 0.18 (noise 0.5 / 1 / 2), nonlinear 0.29, about MOFA+ and covariates-only; effect corr 0.77 / 0.76 / 0.71, nonlinear 0.73, lowest of the joint models at noise 0.5. No block components (not in Fig 2c).

### 2026-11-08: paper reframed around TOPAZ
The partial VAE (PPCA pooling, dropout, closed-form B after training) is named TOPAZ (Tensor Omics Partial Amortized Z-inference); tMCFA fit by EM is "TOPAZ-EM" in the paper. Comparators kept: TOPAZ-EM, per-view FA (kept although the user suggested cutting it: it is the closest competitor on held-out views, 0.139 vs 0.147, and the clean no-borrowing control), BIDIFAC+ (searched modules), MOFA+, BMTF, covariates-only / per-feature regression. Cut from the paper: convex model, BIDIFAC+ fixed modules (mentioned in one sentence), flat MCFA, hierarchical VAE (all variants), attention pooling, nonlinear decoder, guidance graph. Mean pooling, no dropout and the decoupled E-step are kept as ablations (Supp. Table tab:ablation; scripts/14_ablation_table.py fills the rows). Figure labels come from tmcfa.plotting.PAPER_NAMES / paper_methods(). Per-view caveat: TOPAZ beats per-view FA in 27/68 views and BIDIFAC+ in 32/68; its mean advantage comes from RNA and immunoassays, BIDIFAC+ is best for the proteomic omes.
- Ablations (5 splits, mean per-view held-out R²): TOPAZ 0.147 ± 0.008; no dropout 0.070 ± 0.018 (below per-view FA in every split; RNA 0.03, immuno −0.13); mean pooling 0.114 ± 0.028 (RNA 0.09, immuno −0.07; ~95 min per fit even chunked). Mean pooling needed chunked/checkpointed pooling to fit in memory on 1.2M features.

### 2026-11-09: biological interpretation of low-rank CAMERA
Hallmark/Reactome results (8-week effect, sexes averaged) compared with per-feature CAMERA and literature (PubMed-checked refs added to main.bib):
- SKMGN protein: OXPHOS z 5.5, FA metabolism 4.6, mito FA β-oxidation 6.8, mito translation 6.8, mito biogenesis 6.7 (regression same sign, 2.5–3.1); ER-to-Golgi −7.2, N-glycosylation −7.1, UPR −5.0, mTORC1 −3.4. Muscle RNA: mTORC1 down (GN −3.9, VL −3.6; reg VL −3.6*), HSF1 activation −6.6 and CCT/TriC −6.4 (reg −3.6, −4.0); heart RNA protein folding −5.3. Matches Holloszy 1967 and AMPK/mTOR (Atherton 2005).
- BAT RNA: OXPHOS −4.1 (reg −3.4*), FA metabolism −3.6; complement 3.9 (reg 3.1*), coagulation, inflammatory, IFN, angiogenesis up. Matches suppressed BAT thermogenic capacity in trained rats (Wu 2014 JBC); their scWAT browning not detected (no WATSC RNA set at FDR < 0.05).
- Liver protein: cholesterol homeostasis 6.5, cholesterol biosynthesis 5.9 (reg 2.6), heart RNA cholesterol biosynthesis 5.4 (reg 4.8); matches Meissner 2010. Liver IL-6/JAK/STAT3 5.9 (phospho 4.8), complement, inflammatory up: possibly hepatocyte plasma-protein secretion (acute-phase), weakly supported by regression.
- Caution: the earlier wide Hallmark pivot was easy to misalign by column (WATSC OXPHOS looked significant; it is 0.0). Always read values by explicit (view, term).
- Checked against the MoTrPAC flagship (PMC11062907): tissues collected 48 h after the last bout; HSPs up at protein level across tissues (proteomics-driven); immune pathways up in BAT and WAT RNA at 8 w in males; mitochondrial biogenesis/translation up in muscle; liver cholesterol biosynthesis listed as sex-conserved. Our Reactome heat-shock sets: up in protein (SKMGN HSF1 activation 5.2, heart 3.2, kidney 3.7, WATSC 3.7; attenuation phase 3.9–6.1), down in RNA (SKMGN −6.6, SKMVL −3.7, liver −4.2, lung −4.7, BAT −4.3, kidney −3.9); regression same sign everywhere. Interpreted as HSP accumulation repressing HSF1 (Zou 1998).
- Per-sex low-rank CAMERA (13_camera.py --contrast female_8w|male_8w --no_components; Hallmark + Reactome): BAT RNA immune increases and OXPHOS decrease are male-only (male complement 4.8, IFN-γ 4.5, OXPHOS −4.9, regression significant; female |z| ≤ 1.0), matching MoTrPAC's male-specific adipose immune response; their male WAT immune response not reproduced (|z| < 1). Liver protein IL-6/STAT3 and inflammatory up in both sexes, complement female only; cholesterol both. SKMGN protein OXPHOS and HSF1 both sexes; mTORC1 decrease female only. MoTrPAC reports liver STAT3 phosphorylation up (HGF/regeneration) but no liver acute-phase/complement or BAT thermogenic findings.

## RNA-seq BAM access (2026-11-11)
PASS1B RNA-seq BAMs (`{viallabel}_star_aligned.bam` with `.bai`) are readable from the MoTrPAC raw bucket (requester-pays). Directory listing is denied but wildcard listing works. Manifest in `results/bam_manifest.tsv.gz`: 935 BAMs, 3.6 TB, 19 tissues, 50 animals per tissue (24 and 25 for ovaries and testes), all matching PHENO vial labels; the extra files are reference/QC vials. Intended use: LeafCutter intron clusters as a splicing ome.

## Splice junction extraction (2026-11-11)
`scripts/15_bam_junctions_vm.sh` ran on a 16-core GCP VM in the bucket's region (us-central1; 950 MiB/s reads, no egress for BAMs). Per BAM: copy BAM+BAI to local NVMe, `regtools junctions extract -a 8 -m 50 -M 500000 -s FR`, gzip, delete the BAM. Strand: with `-s FR`, 97% of chr1 junctions (≥20 reads) in one liver BAM had GT-AG on the assigned strand, versus 2% with `-s RF`, so the library is FR. All 935 BAMs completed (≈3.5 h wall, 12 parallel jobs, 0 failures); junction files (4.4 GB, md5-verified) are in `data/leafcutter/junc/{viallabel}.junc.gz`. Reference genome is Ensembl Rnor_6.0 (release 96) with `chr` prefixes in the BAMs. The VM was deleted afterwards. Next: LeafCutter intron clustering per tissue and a splicing ome (intron usage ratios) for TOPAZ.

## Splicing ome (LeafCutter) (2026-11-11)
- Clustering: `scripts/16_leafcutter_cluster.py` runs `leafcutter_cluster_regtools.py` (davidaknowles/leafcutter, clustering/) per tissue on the PHENO vials (50 per tissue; 24/25 for ovary/testes), `-m 30 -p 0.01 -l 500000`. 35k–94k introns per tissue in 13k–23k clusters.
- Views: `scripts/17_splice_views.py` (functions in `tmcfa/splice.py`). Intron usage ratio = intron reads / cluster reads, NaN if the cluster has < 10 reads in a vial; RNA-seq outlier vials and (animal, tissue) TRNSCRPT outliers removed; same QC (≤ 20% missing), communality selection and standardization as the other omes. Introns are named chr:start:end:strand so they match across tissues (needed by BMTF) and assigned to genes by annotated splice sites (±1 bp, Ensembl Rnor_6.0 r96), else by unique containing gene body: 91% assigned.
- Result: 17 SPLICE views (testes/ovary excluded as for other omes), 39,665 introns after selection (337 heart to 7,769 WATSC; MP rank 11–19). Written to `data/processed_splice` (links to processed_sel plus SPLICE views appended at the end, so held-out masks of the original 68 views are unchanged and comparisons are paired).
- Queue `results/queue_splice`: TOPAZ full fit; held-out (5 splits) and effects (targets SPLICE, TRNSCRPT, PROT, PHOSPHO; 2 splits) for TOPAZ, TOPAZ-EM, per-view FA, MOFA+, BMTF; BIDIFAC+ last (≈3+ h per fit).

## Dirichlet-multinomial splicing likelihood (2026-11-11)
- TOPAZ option for count views (`data.extra["dm"]`, built by `tmcfa.splice.add_splice_counts` from `scripts/18_splice_counts.py`): decoder output = intron logits eta; counts of cluster c ~ DM(n_c, kappa_c softmax_c(eta)); vectorized with scatter/index_add over a global cluster index; zero-count clusters contribute 0. Each cluster gets an 'other' column (reads of its unselected introns) so the multinomial is proper; these columns have M = 0 (never encoder input, never scored). Encoder input stays standardized PSI (cluster reads >= 10); encoder precisions of count features are free parameters trained through the encoder. Predictions = softmax_c(eta), standardized like Y, so PSI and DM models are scored identically. kappa_c initialized at 30 and fixed for the first 30% of steps, then learned.
- Checks: counts reproduce the standardized PSI to 2e-5; vectorized log-likelihood equals a per-cluster loop and scipy's beta-binomial (2-intron clusters) to 1e-5.
- CPU pilot (7 views: RNA/SPLICE liver, heart, WATSC + liver protein; K = 4/2/2/2; 600 steps; held-out split 0): SPLICE held-out R² PSI vs DM: liver −0.024 vs −0.043, heart 0.005 vs −0.063, WATSC 0.142 vs 0.123; training R² on PSI scale 0.36 vs 0.05 (DM weights samples by read count and attributes much variation to overdispersion); other views unchanged (±0.02). Full 5-split runs queued (3000 steps, full model).

### Depth-aware encoder precision for splicing (2026-11-11)
The PPCA pooling weighted every observed intron usage ratio by a per-intron precision rho_i alone, so a ratio from 10 cluster reads counted as much as one from 2,000. With data.extra["depth"] (tmcfa.splice.add_splice_depth; n_nc = reads of the intron's cluster in animal n) the pooling weight becomes rho_ni = rho_i n_nc / (n_nc + c), with one learned c > 0 (initialized at 10, the minimum cluster depth for an observed ratio). Applied to both splicing likelihoods: benchmark methods "Partial VAE (depth)" (Gaussian on standardized PSI) and "Partial VAE (DM splice + depth)". Check: PSI x n reproduces the junction counts on all observed entries (median depth 57 reads in liver). Held-out (5 splits) and effects benchmarks queued.

### Held-out benchmark with splicing views (5 splits, 2026-11-12)
data/processed_splice (68 original + 17 SPLICE views), same masks for the original views as processed_sel. Mean per-view held-out R^2 on the original 68 views: TOPAZ 0.152 with splicing vs 0.147 without (paired by split: +0.005, range +0.002 to +0.010 over 5 splits); tMCFA 0.118 vs 0.113. SPLICE views are hard to predict from the other views: mean R^2 TOPAZ -0.035, tMCFA -0.012, per-view FA -0.016, covariates only -0.26 (median TOPAZ -0.03, tMCFA 0.003). Positive mean R^2 in 7/17 SPLICE views for TOPAZ (best adrenal 0.13, kidney 0.11), 10/17 for tMCFA; worst cortex (-0.40) and blood (-0.17). MOFA+ and BMTF have very negative means from a few views (as before); medians on SPLICE -0.21 and -0.01.

### PSI (Gaussian) vs Dirichlet-multinomial splicing likelihood, held-out (5 splits, 2026-11-12)
Same masks, both TOPAZ. Mean SPLICE-view R^2 (standardized PSI): Gaussian -0.035, DM -0.097; DM lower in all 5 splits (-0.04 to -0.07) and in 14/17 views (better in cortex +0.25, BAT +0.06, blood +0.01). Original 68 views: Gaussian 0.152, DM 0.139 (DM -0.03 in splits 2 and 3, about equal otherwise), so the count likelihood also perturbs the shared factors in some splits. Caveat: the metric is squared error on standardized ratios with every observed entry weighted equally, which is what the Gaussian model optimizes; a depth-weighted or held-out count log-likelihood comparison would favour DM more. Runtime is similar (2,606 vs 2,525 s per split).

### Effects benchmark with splicing views; BIDIFAC+ (2026-11-13)
Correlation of estimated training effects with OLS effects on the hidden half (2 splits), targets SPLICE / TRNSCRPT / PROT / PHOSPHO: TOPAZ 0.098 / 0.214 / 0.188 / 0.183; TOPAZ-DM 0.092 / 0.225 / 0.173 / 0.162; tMCFA 0.078 / 0.146 / 0.112 / 0.126; BIDIFAC+ 0.030 / 0.215 / 0.224 / 0.203; OLS (subsample) 0.041 / 0.197 / 0.235 / 0.196; MOFA+ 0.039 / 0.188 / 0.230 / 0.106; BMTF 0.052 / 0.046 / 0.264 / 0.171. TOPAZ gives the best splicing effects (2.4x OLS); the DM likelihood is close (0.092). Held-out (5 splits): BIDIFAC+ is the only method with positive mean SPLICE R^2 (0.029, median 0.004); original views 0.140 vs TOPAZ 0.152.

### Depth-aware encoder precision, held-out (5 splits, 2026-11-13)
Mean / median SPLICE-view R^2, then mean original-view R^2: Gaussian -0.035 / -0.030, 0.152; Gaussian + depth -0.038 / -0.016, 0.155 (original views higher in 4/5 splits); DM -0.097 / -0.081, 0.139; DM + depth -0.108 / -0.084, 0.128. Depth weighting of the encoder input changes little; the Gaussian likelihood on standardized PSI remains better than DM on this metric. MAE (tmcfa.metrics.heldout_mae) added to the benchmark from this point; earlier rows have no MAE because per-split predictions and checkpoints were not saved.
Benchmark outputs (from 2026-11-13): scripts/04_benchmark_real.py now saves, per method and split, the model parameters (safetensors, for models with a state_dict: TOPAZ, tMCFA/FA, MOFA+) and the arrays that metrics are computed from (held-out predictions at the animals with held-out entries of each view, with row indices; effect estimates per target view) under results/runs/<tag>/{heldout,effects}/, so new metrics need no refitting.

### Depth-aware precision, effects (2 splits, 2026-11-14)
Effect correlation SPLICE / TRNSCRPT / PROT / PHOSPHO: TOPAZ 0.098 / 0.214 / 0.188 / 0.183; TOPAZ + depth 0.098 / 0.237 / 0.190 / 0.185; TOPAZ-DM 0.092 / 0.225 / 0.173 / 0.162; TOPAZ-DM + depth 0.092 / 0.230 / 0.180 / 0.182. Depth weighting is neutral to slightly positive (largest change TRNSCRPT +0.02 for the Gaussian model). Per-run checkpoints and estimates saved for 14 of the 16 fits.

### Main benchmark on the 85-view data (from 2026-11-17)
The 85-view data (68 original + 17 SPLICE views) replaces the 68-view benchmark: the original views keep their held-out masks, so their results come from the same fits. Main TOPAZ = Gaussian likelihood on standardized PSI with depth-aware encoder precision (benchmark name "Partial VAE", tag main; scripts/03_fit_motrpac.py applies it whenever SPLICE views are present). Splicing ablations: "Partial VAE (no depth)" and "Partial VAE (DM splice + depth)" (likelihood swapped, depth kept). All methods of the earlier benchmark rerun with MAE and per-run outputs saved (results/queue_main); effects targets SPLICE, TRNSCRPT, PROT, PHOSPHO.

### Full fit with splicing (results/fit_pvae_main, 2026-11-17)
TOPAZ (depth-aware splicing precision) on all animals, 85 views. SPLICE views: shared factors explain 8.1% of variance, tissue factors 9.2%, view-specific 5.6%, ome 0 (ARD removed the splicing ome block); total from 8% (lung) to 41% (vena cava), tissue factors largest in vena cava (36%), adrenal (30%) and small intestine (24%). Splicing 8-week training effects act through tissue (41%), shared (32%) and view-specific (26%) factors; tissue fraction above 0.75 in adrenal, vena cava, vastus lateralis and small intestine. The tissue factors are shared with RNA from the same libraries (RNA tissue-factor variance rises from 16.7% to 20.3% with splicing), so part of this can be library-level variation rather than co-regulation. Other omes change little, except ACETYL, IMMUNO and UBIQ, whose small ome blocks are reassigned (e.g. ACETYL effects 56% ome / 31% view -> 17% / 68%).
Interpretive analyses moved to the 85-view fit (queued after the benchmark in results/queue_main): label-permutation test (20 refits) and permuted-label GSEA/CAMERA calibration (5 refits) with depth-aware precision (06_permutation.py and 12_gsea_null.py add it when SPLICE views are present), full MOFA+ and BIDIFAC+ fits for the partition comparison (results/fit_{mofa,bidifac,bidifac_fixed}_main), GSEA and low-rank CAMERA (total, permuted, per sex) on results/fit_pvae_main. 07_figures.py takes DATA, TAG and SUFFIX from the environment.

### Main 85-view benchmark and reanalysis complete (2026-11-22)
- All 16 queued jobs finished without errors (2026-11-21). Per-run checkpoints and predictions are in results/runs/main/.
- Held-out, mean per-view R² over all 85 views (5 splits): BIDIFAC+ 0.118, TOPAZ 0.116, Convex 0.115, TOPAZ no depth 0.114, TOPAZ mean pool 0.112, FA per view 0.108, MCFA 0.095, tMCFA 0.092. MAE: TOPAZ lowest (0.715), then no depth 0.715, tMCFA 0.717, FA 0.719, BIDIFAC+ 0.722, Convex 0.730. TOPAZ beats BIDIFAC+ in 3 of 5 splits; split 3 (0.089) is low for TOPAZ. On the original 68 views TOPAZ leads (0.155 vs BIDIFAC+ 0.140); adding 17 SPLICE views, where TOPAZ is negative (−0.038) and BIDIFAC+/Convex are positive (0.029/0.052), removes the lead.
- Held-out architecture ablations, R² on original views (SPLICE): no dropout 0.071 (−0.130), mean pool 0.134 (0.028), hierarchical VAE 0.077 (−0.117), decoupled hierarchical VAE 0.136 (−0.429), tMCFA decoupled E-step 0.137 (−0.009), BIDIFAC+ fixed modules 0.081 (0.013). Mean pooling is better than PPCA pooling on splicing.
- Effects, mean correlation (SPLICE/TRNSCRPT/PROT/PHOSPHO): TOPAZ 0.098/0.237/0.190/0.185; BMTF 0.052/0.046/0.264/0.171; Convex 0.041/0.200/0.236/0.202; OLS 0.041/0.197/0.235/0.196; MOFA+ 0.039/0.188/0.230/0.106; BIDIFAC+ 0.030/0.215/0.224/0.203.
- Permutation test (20 refits): total training effect significant in 39 of 85 views: METAB 15/17, PROT 5 (cortex, heart, liver, gastrocnemius, WAT-SC), RNA 4 (adrenal, BAT, blood, lung), SPLICE 4 (adrenal, heart, hypothalamus, vastus lateralis), IMMUNO 4, PHOSPHO 3, ACETYL 2, ATAC 1, UBIQ 1.
- Low-rank CAMERA, sets at FDR < 0.05 (TOPAZ vs per-feature regression): Reactome 4901 vs 212, KEGG 1475 vs 153, Hallmark 268 vs 26. Shuffled-label refits, Reactome: 2, 0, 679, 0, 134 (mean 163, empirical FDP 3%).
- Figures regenerated (Splicing added to the ome order; the RNA component heatmap threshold lowered from 12 to 9 views because no Hallmark set reached 12 in the new fit).
