"""Evaluation helpers shared by simulation and real-data benchmarks."""
import numpy as np
import torch


def _np(x):
    return x.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)


def block_rel_err(comps_hat, comps_true, masks):
    """Relative squared error of each block type's data-space contribution (rotation invariant)."""
    out = {}
    for t in "SOTV":
        num = den = 0.0
        for v in range(len(masks)):
            m = _np(masks[v])
            num += (((_np(comps_hat[t][v]) - comps_true[t][v]) ** 2) * m).sum()
            den += ((comps_true[t][v] ** 2) * m).sum()
        out[t] = num / max(den, 1e-12)
    return out


def heldout_r2(pred, Y, train_mask, test_mask, per_view=False):
    """R^2 on held-out entries relative to the training-mean predictor of each feature."""
    nums, dens = [], []
    for v in range(len(Y)):
        y, tr, te, p = _np(Y[v]), _np(train_mask[v]), _np(test_mask[v]), _np(pred[v])
        mu = (y * tr).sum(0) / np.maximum(tr.sum(0), 1)
        nums.append((((p - y) ** 2) * te).sum())
        dens.append((((y - mu) ** 2) * te).sum())
    nums, dens = np.array(nums), np.array(dens)
    if per_view:
        return np.where(dens > 0, 1 - nums / np.maximum(dens, 1e-12), np.nan)
    return 1 - nums.sum() / dens.sum()


def heldout_mae(pred, Y, test_mask, per_view=False):
    """Mean absolute error on held-out entries (per view, or pooled over all held-out entries)."""
    nums, cnts = [], []
    for v in range(len(Y)):
        y, te, p = _np(Y[v]), _np(test_mask[v]), _np(pred[v])
        nums.append((np.abs(p - y) * te).sum())
        cnts.append(te.sum())
    nums, cnts = np.array(nums), np.array(cnts)
    if per_view:
        return np.where(cnts > 0, nums / np.maximum(cnts, 1), np.nan)
    return nums.sum() / cnts.sum()


def contrast_matrix(covariate_names):
    """Map covariate coefficients to sex-specific training effects (group vs control within sex).

    Returns (C, names) with C of shape (d, 8): female 1w..8w then male 1w..8w."""
    groups = ["1w", "2w", "4w", "8w"]
    d = len(covariate_names)
    C = np.zeros((d, 8))
    names = []
    for j, g in enumerate(groups):
        C[covariate_names.index(g), j] = 1
        names.append(f"female_{g}")
    for j, g in enumerate(groups):
        C[covariate_names.index(g), 4 + j] = 1
        if f"male:{g}" in covariate_names:
            C[covariate_names.index(f"male:{g}"), 4 + j] = 1
        names.append(f"male_{g}")
    return C, names


def ols_effects(Y, M, X, ridge=1e-3):
    """Per-feature least-squares covariate effects on observed rows (handles element-wise missingness
    approximately by using rows with the view observed). Returns list of (p_v, d)."""
    out = []
    for v in range(len(Y)):
        rows = _np(M[v]).sum(1) > 0
        Xr = _np(X)[rows]
        A = Xr.T @ Xr + ridge * np.eye(Xr.shape[1])
        out.append(np.linalg.solve(A, Xr.T @ _np(Y[v])[rows]).T)
    return out


def covariate_predict(Y, M, X, ridge=1e-3):
    """Baseline prediction from covariates alone (per-feature OLS on training rows)."""
    eff = ols_effects(Y, M, X, ridge)
    Xn = _np(X)
    return [Xn @ e.T for e in eff]


def effect_corr(est, true):
    a = np.concatenate([_np(e).ravel() for e in est])
    b = np.concatenate([_np(e).ravel() for e in true])
    return np.corrcoef(a, b)[0, 1]
