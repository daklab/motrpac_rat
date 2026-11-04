"""Competitive gene set tests that account for correlation between genes.

camera_lowrank: for a model whose feature-level effects are linear in a K-vector of factor effects,
e_d = l_d^T beta (l_d: projected loadings of feature d, K), with Cov(beta_hat) = Sigma (K x K). Feature statistics
t_d = e_d / sqrt(l_d^T Sigma l_d). The set statistic, the mean of t over the set minus the mean over the remaining
features, equals a_S^T beta with a_S = mean_{d in S} l_d / s_d - mean_{d not in S} l_d / s_d, so its variance
a_S^T Sigma a_S is exact under the low-rank covariance. This replaces CAMERA's variance inflation factor, which is
estimated from residual correlations (Wu & Smyth 2012), with the one implied by the model.

camera_ols: CAMERA for per-feature regression. t statistics of a contrast, VIF = 1 + (m - 1) rho_bar, with rho_bar
the mean correlation of residuals within the set.
"""
import numpy as np
import pandas as pd
from scipy import stats


def exact_factor_posterior(Y, M, L, cols, mu, psi, K, chunk=50000):
    """Gaussian posterior of factors f_n ~ N(0, I_K) given views y_nv = mu_v + L_v f_n[cols_v] + noise (diag psi_v).
    Y, M: lists of N x p_v arrays (M: 1 = observed); L: p_v x k_v; cols: k_v indices into K. Returns mean (N x K) and
    covariance (N x K x K)."""
    N = Y[0].shape[0]
    P = np.tile(np.eye(K), (N, 1, 1))
    h = np.zeros((N, K))
    for y, m, l, c, u, s in zip(Y, M, L, cols, mu, psi):
        k = l.shape[1]
        lw = l / s[:, None]
        G = np.zeros((N, k * k))
        for a in range(0, l.shape[0], chunk):
            b = min(l.shape[0], a + chunk)
            G += m[:, a:b] @ (lw[a:b, :, None] * l[a:b, None, :]).reshape(b - a, k * k)
        ix = np.ix_(np.arange(N), c, c)
        P[ix] += G.reshape(N, k, k)
        h[:, c] += ((y - u) * m) @ lw
    S = np.linalg.inv(P)
    return np.einsum("nkl,nl->nk", S, h), S


def two_stage_effect(F, X, c):
    """beta = c^T (X'X)^-1 X' F (K) and its covariance (c^T (X'X)^-1 c) x residual covariance of F (K x K)."""
    XtXi = np.linalg.inv(X.T @ X)
    Bh = XtXi @ X.T @ F
    R = F - X @ Bh
    Sres = R.T @ R / (X.shape[0] - X.shape[1])
    return c @ Bh, float(c @ XtXi @ c) * Sres


def membership(features_genes, gene_sets, min_size=15, max_size=500):
    """Sparse-free membership: dict term -> boolean mask over features (features_genes: array of genes or NaN).
    Set size is counted in distinct genes present."""
    g = pd.Series(features_genes)
    present = set(g.dropna())
    out = {}
    for term, genes in gene_sets.items():
        gs = present.intersection(genes)
        if min_size <= len(gs) <= max_size:
            out[term] = g.isin(gs).values
    return out


def camera_lowrank(Lf, beta, Sigma, sets, beta_perm=None):
    """Lf: q x k projected loadings; beta: k; Sigma: k x k; sets: dict term -> bool mask (q).
    beta_perm: optional (B x k) factor effects under permuted labels for permutation p-values.
    Returns DataFrame term, n, delta (mean t in set - mean t outside), z, pval[, pval_perm]."""
    s = np.sqrt(np.einsum("qk,kl,ql->q", Lf, Sigma, Lf))
    ok = s > 1e-12 * s.max()
    U = np.where(ok[:, None], Lf / np.where(ok, s, 1)[:, None], 0)
    terms = list(sets)
    Mb = np.stack([sets[t] & ok for t in terms], 1).astype(float)  # q x T
    n_in = Mb.sum(0)
    n_out = ok.sum() - n_in
    A = (U.T @ Mb) / n_in - (U.T @ (ok[:, None] - Mb)) / n_out  # k x T
    T = A.T @ beta
    sd = np.sqrt(np.einsum("kt,kl,lt->t", A, Sigma, A))
    z = T / sd
    res = pd.DataFrame({"term": terms, "n": n_in.astype(int), "delta": T, "z": z, "pval": 2 * stats.norm.sf(np.abs(z))})
    if beta_perm is not None:
        Tp = beta_perm @ A  # B x T
        res["pval_perm"] = ((np.abs(Tp) >= np.abs(T)[None]).sum(0) + 1) / (len(beta_perm) + 1)
    return res


def camera_ols(Y, X, c, sets, rows=None):
    """CAMERA (Wu & Smyth 2012, without moderation) on per-feature regression. Y: N x q (NaN missing, filled with the
    feature mean); c: contrast over the columns of X. Returns DataFrame term, n, delta, z, pval."""
    if rows is not None:
        Y, X = Y[rows], X[rows]
    Y = np.where(np.isnan(Y), np.nanmean(Y, 0), Y)
    N = X.shape[0]
    Xp = np.linalg.pinv(X)
    if np.abs(c @ Xp @ X - c).max() > 1e-6:  # contrast not estimable from the observed animals
        return pd.DataFrame(columns=["term", "n", "delta", "z", "pval", "rho"])
    d = np.linalg.matrix_rank(X)
    XtXi = np.linalg.pinv(X.T @ X)
    Bh = Xp @ Y
    R = Y - X @ Bh
    s2 = (R ** 2).sum(0) / (N - d)
    ok = s2 > 1e-12
    t = np.where(ok, (c @ Bh) / np.sqrt(np.where(ok, s2, 1) * float(c @ XtXi @ c)), 0)
    # standardized residuals: rho_bar of a set from the variance of their sum
    Q = np.linalg.svd(X)[0]
    Ur = Q[:, d:].T @ Y  # (N - d) x q, residual space
    Ur = np.where(ok, Ur / np.sqrt(np.where(ok, s2, 1)), 0)
    rows_ = []
    G = ok.sum()
    for term, m in sets.items():
        m = m & ok
        k = m.sum()
        if k < 2:
            continue
        vs = ((Ur[:, m].sum(1)) ** 2).mean()
        rho = (vs / k - 1) / (k - 1)
        vif = 1 + (k - 1) * rho
        delta = t[m].mean() - t[ok & ~m].mean()
        sd = np.sqrt(t[ok].var() * (vif / k + 1 / (G - k)))
        z = delta / sd
        rows_.append(dict(term=term, n=int(k), delta=delta, z=z, pval=2 * stats.norm.sf(abs(z)), rho=rho))
    return pd.DataFrame(rows_)
