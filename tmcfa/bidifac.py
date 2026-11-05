"""BIDIFAC+ (Lock, Park and Hoadley 2022, Ann. Appl. Stat.), ported from the authors' R code (github.com/lockEF/bidifac:
bidifac.plus.R, bidifac.plus.impute.R) to torch.

Each view is scaled to unit noise variance (median-singular-value Marchenko-Pastur estimate, as the MAD option of
denoiseR::estim_sigma used by BIDIFAC), and the data are decomposed into low-rank modules S_k, each supported on a set
of views (row sets) and, here, all animals (our views share one column set):
    min ||X - sum_k S_k||_F^2 + 2 sum_k lambda (sqrt(n_k) + sqrt(p_k)) ||S_k||_*,   lambda = 1.
Convergence is declared on a relative change of the objective (conv_thresh) rather than the absolute 1e-3 of the
R code, which at this data size is never reached before max_iter.
Missing entries are imputed iteratively from the current fit (bidifac.plus.impute). Modules are either given
(the shared / ome / tissue / view groups of tMCFA, which makes the objective that of ConvexTMCFA with per-view noise
scaling and c = 1) or searched greedily as in bidifac.plus (at most max_comb modules; lambda annealed over the first
temp_iter iterations). Module matrices are handled through N x N Gram matrices, so the cost is linear in features.
"""
import math

import numpy as np
import pandas as pd
import torch

from .select import _mp_median


def noise_sd(Y, M):
    """Per-entry noise s.d. of an N x p view from the median singular value matched to the Marchenko-Pastur median,
    using rows with the view observed (missing entries zero-filled, columns centered)."""
    rows = M.sum(1) > 0
    X = Y[rows]
    Mr = M[rows]
    X = (X - (X * Mr).sum(0) / Mr.sum(0).clamp(min=1)) * Mr
    n, p = X.shape
    ev = torch.linalg.eigvalsh(X @ X.T if n <= p else X.T @ X).clamp(min=0)
    m, Mx = min(n, p), max(n, p)
    lam = ev.flip(0)[:m].cpu().numpy() / Mx
    return float(np.sqrt(np.median(lam) / _mp_median(m / Mx)))


def _soft_svd_gram(Xs, lam_k):
    """Soft-thresholded SVD of Xs (N x p) via its N x N Gram matrix. Returns (estimate, penalty value sum s)."""
    G = (Xs @ Xs.T).double()
    ev, U = torch.linalg.eigh(G)
    d, U = ev.clamp(min=0).sqrt().to(Xs.dtype), U.to(Xs.dtype)
    s = (d - lam_k).clamp(min=0)
    keep = s > 0
    if keep.sum() == 0:
        return None, 0.0
    U, d, s = U[:, keep], d[keep], s[keep]
    return (U * (s / d)) @ (U.T @ Xs), float(s.sum())


class BIDIFACPlus:
    def __init__(self, modules="search", max_comb=20, num_comp=20, max_iter=500, conv_thresh=1e-7, temp_iter=100,
                 lam=1.0, min_views=2, device="cuda", dtype=torch.float32, verbose=False):
        self.mode, self.max_comb, self.num_comp, self.max_iter = modules, max_comb, num_comp, max_iter
        self.conv_thresh, self.temp_iter, self.lam, self.min_views = conv_thresh, temp_iter, lam, min_views
        self.device, self.dtype, self.verbose = device, dtype, verbose

    # ------------------------------------------------------------------ setup
    def _fixed_modules(self, d):
        mods = [list(range(d.V))]
        for key in (d.ome, d.tissue):
            for g in dict.fromkeys(key):
                vs = [v for v in range(d.V) if key[v] == g]
                if len(vs) >= self.min_views:
                    mods.append(vs)
        mods += [[v] for v in range(d.V)]
        return mods

    def _cols(self, views):
        return torch.cat([self.colv[v] for v in sorted(views)])

    def _pen(self, views):
        return self.lam * (math.sqrt(self.N) + math.sqrt(sum(self.p[v] for v in views)))

    # ------------------------------------------------------------------ BIDIFAC+ module update
    def _update(self, k, views):
        cols = self._cols(views)
        Xt = self.R[:, cols] + (self.S[k] if self.S[k] is not None else 0)
        est, ssum = _soft_svd_gram(Xt, self._pen(views))
        self.R[:, cols] = Xt - (est if est is not None else 0)
        self.S[k] = est
        self.pen[k] = self._pen(views) * ssum
        if est is None:  # keep a dense zero only when needed
            self.S[k] = None

    def _add_back(self, k):
        if self.S[k] is not None:
            self.R[:, self._cols(self.mods[k])] += self.S[k]

    def _cycle(self, Xt_grams, lam):
        """Greedy search over views (bidifac.cycle): add the view that maximizes the penalized sum of squares
        sum_j (a_j - lam (sqrt(p) + sqrt(n)))_+^2 of the top num_comp singular values a; return the best prefix."""
        V = len(Xt_grams)
        rem = list(range(V))
        cur, cur_G, cur_p = [], torch.zeros_like(Xt_grams[0]), 0
        best_sets, best_vals = [], []
        for _ in range(V):
            Gs = cur_G[None] + torch.stack([Xt_grams[j] for j in rem])
            ev = torch.linalg.eigvalsh(Gs).flip(-1)[:, : self.num_comp].clamp(min=0).sqrt()
            pl = torch.tensor([cur_p + self.p[j] for j in rem], dtype=Gs.dtype)
            thr = lam * (pl.sqrt() + math.sqrt(self.N))
            val = ((ev - thr[:, None]).clamp(min=0) ** 2).sum(1)
            i = int(val.argmax())
            j = rem.pop(i)
            cur.append(j)
            cur_G = cur_G + Xt_grams[j]
            cur_p += self.p[j]
            best_sets.append(sorted(cur))
            best_vals.append(float(val[i]))
        i = int(np.argmax(best_vals))
        return best_sets[i], best_vals[i]

    def _search_iter(self, lam):
        k = 0
        while k < len(self.mods):
            if self.S[k] is not None:
                self.R[:, self._cols(self.mods[k])] += self.S[k]
                self.S[k] = None
            # Xt = R (with module k added back); per-view Gram matrices
            # N x N view Grams go to the CPU: the greedy search runs O(V^2) small batched eigendecompositions, which
            # are latency-bound on the GPU (about 20 times slower there)
            grams = [g.double() for g in torch.stack([self.R[:, c] @ self.R[:, c].T for c in self.colv]).cpu()]
            views, cur_pen = self._cycle(grams, lam)
            old = self.mods[k]
            if old is not None and old != views:
                Gold = sum(grams[v] for v in old)
                Gnew = sum(grams[v] for v in views)
                f = lambda G, vs: float(((torch.linalg.eigvalsh(G.double()).clamp(min=0).sqrt()
                                          - lam * (math.sqrt(self.N) + math.sqrt(sum(self.p[v] for v in vs))))
                                         .clamp(min=0) ** 2).sum())
                po, pn = f(Gold, old), f(Gnew, views)
                if po > pn:
                    views, cur_pen = old, po
            repeat = any(self.mods[j] == views for j in range(k))
            if cur_pen <= 1e-3 or repeat:
                # drop module k (its contribution is already in R)
                del self.mods[k], self.S[k], self.pen[k]
                break
            self.mods[k] = views
            lam_save, self.lam = self.lam, lam
            self._update(k, views)
            self.lam = lam_save
            k += 1

    # ------------------------------------------------------------------ fit
    def fit(self, data):
        d = data.to(self.device, self.dtype)
        self.N, self.p, self.V = d.N, d.p, d.V
        self.ome, self.tissue = list(d.ome), list(d.tissue)
        off = np.cumsum([0] + list(d.p))
        self.colv = [torch.arange(off[v], off[v + 1], device=self.device) for v in range(d.V)]
        self.sigma = torch.tensor([noise_sd(d.Y[v], d.M[v]) for v in range(d.V)], device=self.device, dtype=self.dtype)
        Y, M = d.concat()
        mu = (Y * M).sum(0) / M.sum(0).clamp(min=1)
        sc = torch.cat([self.sigma[v].expand(d.p[v]) for v in range(d.V)])
        self.mu, self.scale = mu, sc
        X0 = ((Y - mu) / sc) * M  # missing entries start at 0
        miss = M == 0
        self.R = X0.clone()
        if self.mode == "search":
            # module search on the zero-filled data (as bidifac.plus), then imputation with the found modules
            self.mods = [None] * self.max_comb
            self.S, self.pen = [None] * self.max_comb, [0.0] * self.max_comb
            temp_fac = float(torch.linalg.svdvals(X0)[0]) / (math.sqrt(self.N) + math.sqrt(X0.shape[1])) - 1
            prev = np.inf
            for it in range(1, self.max_iter + 1):
                lam = 1 + (self.temp_iter - 1 - it) / self.temp_iter * temp_fac if it < self.temp_iter else 1.0
                self._search_iter(lam)
                obj = float((self.R ** 2).sum()) + 2 * sum(self.pen)
                if self.verbose and it % 10 == 0:
                    print("search", it, len(self.mods), round(lam, 3), obj, flush=True)
                if it >= self.temp_iter and abs(obj - prev) < self.conv_thresh * abs(obj):
                    break
                prev = obj
            mods = [m for m in self.mods if m is not None]
            self.R = X0.clone()
        else:
            mods = self._fixed_modules(d)
        # bidifac.plus.impute with the given modules (lambda = 1)
        self.mods = mods
        self.S, self.pen = [None] * len(mods), [0.0] * len(mods)
        prev = np.inf
        for it in range(1, self.max_iter + 1):
            for k, views in enumerate(mods):
                self._update(k, views)
            # impute: missing entries of X0 <- current signal, i.e. residual 0 there
            self.R[miss] = 0
            obj = float((self.R ** 2).sum()) + 2 * sum(self.pen)
            if self.verbose and it % 10 == 0:
                print("impute", it, obj, flush=True)
            if abs(obj - prev) < self.conv_thresh * abs(obj):
                break
            prev = obj
        self.n_iter = it
        self.module_type = [self._type(m) for m in mods]
        return self

    def _type(self, views):
        omes, tis = {self.ome[v] for v in views}, {self.tissue[v] for v in views}
        if len(views) == 1:
            return "V"
        if len(omes) == 1:
            return "O"
        if len(tis) == 1:
            return "T"
        return "S"

    # ------------------------------------------------------------------ outputs (original scale, centered)
    def _signal(self, types="SOTV"):
        Z = torch.zeros(self.N, int(self.scale.shape[0]), device=self.device, dtype=self.dtype)
        for k, views in enumerate(self.mods):
            if self.S[k] is not None and self.module_type[k] in types:
                Z[:, self._cols(views)] += self.S[k]
        return Z * self.scale

    def _split(self, Z):
        return [Z[:, c] for c in self.colv]

    def predict(self, data=None, blocks=None):
        return self._split(self.mu + self._signal(blocks or "SOTV"))

    def block_components(self, data=None):
        return {t: self._split(self._signal(t)) for t in "SOTV"}

    def effects(self, data, coef_idx, observed_only=True):
        """OLS of the fitted signal on covariates, per view (p_v x len(coef_idx)), as for ConvexTMCFA."""
        d = data.to(self.device, self.dtype)
        pred = self.predict()
        out = []
        for v in range(d.V):
            rows = d.M[v].sum(1) > 0 if observed_only else torch.ones(d.N, dtype=torch.bool, device=self.device)
            X = d.X[rows]
            A = X.T @ X + 1e-3 * torch.eye(X.shape[1], device=self.device, dtype=self.dtype)
            out.append(torch.linalg.solve(A, X.T @ pred[v][rows])[coef_idx].T)
        return out

    def variance_explained(self, data):
        d = data.to(self.device, self.dtype)
        comps = self.block_components()
        rows = []
        for v in range(d.V):
            mu = self.mu[self.colv[v]]
            tot = (((d.Y[v] - mu) * d.M[v]) ** 2).sum().item()
            row = {"view": d.view_names[v] if d.view_names else v, "ome": d.ome[v], "tissue": d.tissue[v]}
            for t in "SOTV":
                row[t] = ((comps[t][v] ** 2) * d.M[v]).sum().item() / max(tot, 1e-12)
            rows.append(row)
        return pd.DataFrame(rows)

    def module_table(self, view_names):
        rows = []
        for k, views in enumerate(self.mods):
            rank = 0 if self.S[k] is None else int(torch.linalg.matrix_rank(self.S[k]))
            rows.append(dict(module=k, type=self.module_type[k], n_views=len(views), rank=rank,
                             views=",".join(view_names[v] for v in views)))
        return pd.DataFrame(rows)
