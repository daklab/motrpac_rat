"""Label-free, data-driven feature selection by participation in low-rank structure.

For a view with N samples and p standardized features (X, N x p):
  1. signal rank r: number of eigenvalues above the Marchenko-Pastur edge (detection threshold), with the noise
     variance estimated from the median eigenvalue (rank_method='mp', default); the Gavish-Donoho optimal hard
     threshold (rank_method='gd') is a more conservative, denoising-optimal alternative;
  2. communality h_i = fraction of feature i's variance explained by the top r principal components;
  3. null communalities from permuting each feature independently across samples (same r), empirical p-values,
     Benjamini-Hochberg FDR.
Uses no covariates or labels, so downstream covariate-effect estimates are not biased by the selection.
"""
import numpy as np
import torch


def _mp_median(beta):
    """Median of the Marchenko-Pastur law with ratio beta <= 1 and unit variance."""
    from scipy import integrate, optimize
    beta = min(beta, 0.999)  # the density diverges at 0 when beta = 1
    lo, hi = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
    dens = lambda x: np.sqrt(max((hi - x) * (x - lo), 0)) / (2 * np.pi * beta * x)
    return optimize.brentq(lambda m: integrate.quad(dens, lo, m)[0] - 0.5, lo, hi)


def mp_rank(X):
    """Number of components above the Marchenko-Pastur edge, with the noise variance estimated robustly from the
    median eigenvalue (matched to the MP median) rather than iteratively from the bulk, which is anti-conservative
    for omics data with smoothly decaying spectra. X: N x p, columns centered. Returns (rank, eigenvalues, sigma2)."""
    N, p = X.shape
    n = N - 1  # centering removes one dimension
    ev = torch.linalg.eigvalsh(X @ X.T).flip(0)[:n].clamp(min=0).cpu().numpy()
    m, M = (n, p) if n <= p else (p, n)
    beta = m / M
    lam = ev / M
    sigma2 = np.median(lam[:m]) / _mp_median(beta)
    r = int((lam > sigma2 * (1 + np.sqrt(beta)) ** 2).sum())
    return r, ev, float(sigma2)


def gd_rank(X):
    """Gavish-Donoho optimal hard threshold for singular values with unknown noise level (median-based),
    using the polynomial approximation omega(beta) = 0.56 beta^3 - 0.95 beta^2 + 1.82 beta + 1.43."""
    N, p = X.shape
    ev = torch.linalg.eigvalsh(X @ X.T).flip(0)[: N - 1].clamp(min=0)
    s = ev.sqrt().cpu().numpy()
    beta = (N - 1) / p if p > N else p / (N - 1)
    omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
    return int((s > omega * np.median(s)).sum()), ev.cpu().numpy()


def communality(X, r):
    """Fraction of each column's variance explained by the top r principal components of X (N x p)."""
    if r == 0:
        return torch.zeros(X.shape[1], device=X.device, dtype=X.dtype)
    G = X @ X.T
    ev, U = torch.linalg.eigh(G)
    U = U[:, -r:]
    proj = U.T @ X  # (r, p)
    return (proj ** 2).sum(0) / (X ** 2).sum(0).clamp(min=1e-12)


def select_features(Y, fdr=0.05, n_perm=1, seed=0, device="cuda", chunk=200000, rank_method="mp"):
    """Y: N x p array (NaN = missing). Returns dict with keep (bool mask), communality, pvalue, qvalue, rank."""
    Y = np.asarray(Y, dtype=np.float32)
    obs = ~np.isnan(Y)
    mu = np.nanmean(Y, 0)
    sd = np.nanstd(Y, 0)
    sd[sd == 0] = 1
    Z = np.where(obs, (Y - mu) / sd, 0.0).astype(np.float32)  # mean imputation after standardization
    X = torch.tensor(Z, device=device, dtype=torch.float64)
    X = X - X.mean(0)
    if rank_method == "gd":
        r, ev = gd_rank(X)
        sigma2 = float("nan")
    else:
        r, ev, sigma2 = mp_rank(X)
    h = communality(X, r).cpu().numpy()
    g = torch.Generator(device="cpu").manual_seed(seed)
    null = []
    N, p = X.shape
    for _ in range(n_perm):
        Xp = torch.empty_like(X)
        for s in range(0, p, chunk):
            e = min(p, s + chunk)
            idx = torch.argsort(torch.rand(N, e - s, generator=g), dim=0).to(device)
            Xp[:, s:e] = torch.gather(X[:, s:e], 0, idx)
        rp = r
        null.append(communality(Xp, rp).cpu().numpy())
    null = np.sort(np.concatenate(null))
    # empirical p-value: fraction of null communalities >= observed
    pv = (len(null) - np.searchsorted(null, h, side="left") + 1) / (len(null) + 1)
    order = np.argsort(pv)
    q = np.empty_like(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    return dict(keep=q < fdr, communality=h, pvalue=pv, qvalue=q, rank=r, eigenvalues=ev, sigma2=sigma2)


def view_ranks(data, min_rank=1, device="cuda"):
    """MP signal rank of each view of a MultiViewData (observed rows, standardized, mean-imputed)."""
    out = []
    for Y, M in zip(data.Y, data.M):
        rows = M.sum(1) > 0
        Yv = torch.where(M[rows] > 0, Y[rows], torch.nan).cpu().numpy()
        Yv = np.asarray(Yv, dtype=np.float64)
        mu, sd = np.nanmean(Yv, 0), np.nanstd(Yv, 0)
        sd[sd == 0] = 1
        Z = np.nan_to_num((Yv - mu) / sd)
        X = torch.tensor(Z, device=device, dtype=torch.float64)
        out.append(max(min_rank, mp_rank(X - X.mean(0))[0]))
    return out
