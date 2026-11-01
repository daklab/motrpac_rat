# tMCFA: tensor multiset correlation and factor analysis for MoTrPAC

Joint latent factor models for multi-tissue, multi-omic data with (ome, tissue)-structured views, applied to the MoTrPAC rat endurance training study (PASS1B, 6-month-old animals).

## Package (`tmcfa/`)
- `model_em.py`: tMCFA fit by EM. Shared, ome-private, tissue-private and view-private latent blocks; covariate-dependent factor prior; exact handling of element- and view-wise missingness; block-pooled ARD; optional guidance-graph penalty; projection of new features.
- `convex.py`: convex overlapping-group nuclear-norm decomposition (FISTA).
- `pvae.py`: partial VAE adapted to tensor-structured views (point-net encoder pooled per view and per latent block, linear structured decoder).
- `simulate.py`, `metrics.py`, `graph.py`, `enrich.py` (preranked GSEA via GSEApy), `plotting.py` (plotnine theme).

## Analysis (`scripts/`)
1. `01_prepare_data.py` assemble views from the `MotrpacRatTraining6moData` release (+ full ATAC data).
2. `02_simulations.py` simulation study.
3. `03_fit_motrpac.py` full-data fit, variance and training-effect partition, projections to all genes.
4. `04_benchmark_real.py` held-out views and training-effect replication benchmarks.
5. `05_gsea.py` enrichment of effect components and factor loadings.
6. `06_permutation.py` within-sex permutation null for training effects.
7. `07_figures.py` figures for `paper/`.

Requirements: Python 3.12, PyTorch (CUDA), pandas, pyarrow, pyreadr, plotnine, gseapy, statsmodels, safetensors.

`paper/` contains the LaTeX manuscript draft. See `LABNOTEBOOK.md` for model details, decisions and findings.
