"""Tensor multiset correlation and factor analysis (tMCFA) fit by expectation-maximization.

Model for sample n and view v = (ome m, tissue t), p_v features:
    y_n^v = mu_v + W^v z_n + J^v x_n^m + G^v x_n^t + L^v x_n^v + eps,   eps ~ N(0, Psi_v) diagonal
    f_n = [z_n, x_n^m..., x_n^t..., x_n^v...] ~ N(B chi_n, I)
with chi_n (d covariates) and B (K x d) learned. Column-wise ARD priors on loadings,
lambda^v_{:k} ~ N(0, alpha_k^{-1} I), alpha_k pooled over the views of the block containing factor k
(ard='block', default) or per view (ard='view'), prune unused factors. Arbitrary (element-wise and view-wise)
missingness is handled exactly in the E-step. An optional guidance graph adds a Laplacian penalty
(gamma/2) sum_{(i,j)} ||D(lambda_i - s_ij lambda_j)||^2 between linked features of different views,
restricted to latent blocks shared by both views.
"""
import math

import numpy as np
import pandas as pd
import torch

from .blocks import BlockStructure


class TMCFA:
    def __init__(self, k_shared=10, k_ome=5, k_tissue=5, k_view=3, ard="block", ard_var=False, a0=1e-3, b0=1e-3, alpha_max=1e8,
                 psi_floor=0.1, psi_prior=(5.0, 2.5), b_ridge=1.0, graph=None, gamma=0.0,
                 learn_scale=False, device="cuda", dtype=torch.float64, seed=0, estep="exact"):
        self.k = dict(k_shared=k_shared, k_ome=k_ome, k_tissue=k_tissue, k_view=k_view)
        self.ard, self.a0, self.b0, self.ard_var, self.alpha_max = ard, a0, b0, ard_var, alpha_max
        self.psi_floor, self.psi_prior, self.b_ridge = psi_floor, psi_prior, b_ridge
        self.graph, self.gamma = graph, gamma
        # E-step: 'exact' Gaussian posterior; 'mf' block mean-field VB (q(f) = prod_b q(f_b); means equal the exact
        # posterior means at the fixed point, covariance blockdiag(P_bb^-1)); 'bd' decoupled blocks (mean and covariance
        # from the block-diagonal part of the precision, ignoring cross-block couplings)
        self.estep = estep
        self.learn_scale = learn_scale
        self.device, self.dtype, self.seed = device, dtype, seed
        self.history = []

    # ------------------------------------------------------------------ setup
    def _prep(self, data):
        d = data.to(self.device, self.dtype)
        return d

    def _init(self, data):
        torch.manual_seed(self.seed)
        bs = self.bs
        N, V = data.N, data.V
        R = [y.clone() for y in data.Y]
        self.mu = [torch.zeros(p, device=self.device, dtype=self.dtype) for p in data.p]
        self.L = [torch.zeros(p, len(bs.cols[v]), device=self.device, dtype=self.dtype) for v, p in enumerate(data.p)]
        F = torch.zeros(N, bs.K, device=self.device, dtype=self.dtype)
        # greedy SVD initialization: shared, ome, tissue, view blocks fit sequentially to residuals
        for typ in ["S", "O", "T", "V"]:
            for name, t, s, k in bs.blocks:
                if t != typ:
                    continue
                vs = [v for v in range(V) if name in bs.view_block_pos[v]]
                Rc = torch.cat([R[v] * data.M[v] for v in vs], 1)
                k_eff = min(k, min(Rc.shape) - 1)
                U, S, Vt = torch.linalg.svd(Rc, full_matrices=False)
                f = U[:, :k_eff] * math.sqrt(N)
                lam = (Vt[:k_eff].T * S[:k_eff]) / math.sqrt(N)
                F[:, s:s + k_eff] = f
                off = 0
                for v in vs:
                    p = data.p[v]
                    pos = bs.view_block_pos[v][name][:k_eff]
                    self.L[v][:, pos] = lam[off:off + p]
                    R[v] = R[v] - (f @ lam[off:off + p].T) * data.M[v]
                    off += p
        self.psi = []
        for v in range(V):
            n_obs = data.M[v].sum(0).clamp(min=1)
            self.psi.append(((R[v] ** 2).sum(0) / n_obs).clamp(min=self.psi_floor) + 0.1)
        X = data.X
        self.B = torch.linalg.solve(X.T @ X + self.b_ridge * torch.eye(X.shape[1], device=self.device, dtype=self.dtype), X.T @ F).T
        self.alpha = [torch.ones(len(bs.cols[v]), device=self.device, dtype=self.dtype) for v in range(V)]
        self.L_var = [torch.zeros_like(l) for l in self.L]
        self.s2 = torch.ones(bs.K, device=self.device, dtype=self.dtype)
        if self.ard:
            self._update_alpha(data)

    # ------------------------------------------------------------------ E-step
    def e_step(self, data, return_ll=False):
        bs = self.bs
        N, K = data.N, bs.K
        P = torch.diag(1.0 / self.s2).repeat(N, 1, 1)
        a = data.X @ self.B.T  # prior mean (N, K)
        h = a / self.s2
        g = torch.zeros(N, K, device=self.device, dtype=self.dtype)
        quad = torch.zeros(N, device=self.device, dtype=self.dtype)
        logdet_psi = torch.zeros(N, device=self.device, dtype=self.dtype)
        for v in range(data.V):
            c = bs.cols[v].to(self.device)
            if len(c) == 0:
                continue
            Lv = self.L[v]
            D = data.M[v] / self.psi[v]  # (N, p)
            C = torch.einsum("pk,np,pl->nkl", Lv, D, Lv)
            P[:, c[:, None], c[None, :]] += C
            yc = (data.Y[v] - self.mu[v]) * D
            h[:, c] += yc @ Lv
            if return_ll:
                r = data.Y[v] - self.mu[v] - a[:, c] @ Lv.T
                rd = r * D
                g[:, c] += rd @ Lv
                quad += (r * rd).sum(1)
                logdet_psi += (data.M[v] * torch.log(2 * math.pi * self.psi[v])).sum(1)
        Lc = torch.linalg.cholesky(P)
        if self.estep == "exact":
            mean = torch.cholesky_solve(h[:, :, None], Lc)[:, :, 0]
            cov = torch.cholesky_inverse(Lc)
        else:
            bd = torch.zeros(K, K, device=self.device, dtype=self.dtype)
            for b in bs.blocks:
                bd[b[2]:b[2] + b[3], b[2]:b[2] + b[3]] = 1
            Lb = torch.linalg.cholesky(P * bd)
            cov = torch.cholesky_inverse(Lb)
            mean = torch.cholesky_solve(h[:, :, None], Lc if self.estep == "mf" else Lb)[:, :, 0]
        if not return_ll:
            return mean, cov
        logdetP = 2 * torch.log(torch.diagonal(Lc, dim1=1, dim2=2)).sum(1)
        Pg = torch.cholesky_solve(g[:, :, None], Lc)[:, :, 0]
        ll = -0.5 * (logdet_psi + logdetP + torch.log(self.s2).sum() + quad - (g * Pg).sum(1))
        return mean, cov, ll

    # ------------------------------------------------------------------ M-step
    def _neighbor_sum(self, data):
        """For each view: (sum_j s_ij lambda_j in global latent coordinates, degree), restricted to shared/tissue blocks."""
        G = self.graph
        Wg = torch.zeros(sum(data.p), self.bs.K, device=self.device, dtype=self.dtype)
        off = np.cumsum([0] + data.p)
        for v in range(data.V):
            Wg[off[v]:off[v + 1]][:, self.bs.cols[v].to(self.device)] = self.L[v]
        NS = torch.sparse.mm(G["A"], Wg)  # (P, K)
        return NS, G["deg"], off

    def m_step(self, data, mean, cov):
        bs = self.bs
        shareable = bs.global_mask(["S", "T"]).to(self.device)
        if self.graph is not None and self.gamma > 0:
            NS, deg, off = self._neighbor_sum(data)
        for v in range(data.V):
            c = bs.cols[v].to(self.device)
            N = data.N
            Ef = torch.cat([torch.ones(N, 1, device=self.device, dtype=self.dtype), mean[:, c]], 1)
            Eff = cov[:, c[:, None], c[None, :]] + mean[:, c, None] * mean[:, None, c]
            Et = torch.zeros(N, len(c) + 1, len(c) + 1, device=self.device, dtype=self.dtype)
            Et[:, 0, :] = Ef
            Et[:, :, 0] = Ef
            Et[:, 1:, 1:] = Eff
            Mv, Yv = data.M[v], data.Y[v]
            A = torch.einsum("np,nkl->pkl", Mv, Et)
            b = (Mv * Yv).T @ Ef
            psi = self.psi[v]
            reg = torch.cat([torch.full((1,), 1e-6, device=self.device, dtype=self.dtype), self.alpha[v]])
            R = psi[:, None] * reg[None, :]
            if self.graph is not None and self.gamma > 0:
                dmask = shareable[c].to(self.dtype)
                dv = deg[off[v]:off[v + 1]]
                R = R.clone()
                R[:, 1:] += self.gamma * psi[:, None] * dv[:, None] * dmask[None, :]
                b = b.clone()
                b[:, 1:] += self.gamma * psi[:, None] * NS[off[v]:off[v + 1]][:, c] * dmask[None, :]
            A_reg = A + torch.diag_embed(R)
            Lc = torch.linalg.cholesky(A_reg)
            w = torch.cholesky_solve(b[:, :, None], Lc)[:, :, 0]
            if self.ard_var:  # posterior variance of loadings, Var(w_i) = psi_i (A_i + R_i)^-1
                self.L_var[v] = psi[:, None] * torch.diagonal(torch.cholesky_inverse(Lc), dim1=1, dim2=2)[:, 1:]
            self.mu[v] = w[:, 0]
            self.L[v] = w[:, 1:]
            n_obs = Mv.sum(0)
            sse = (Mv * Yv ** 2).sum(0) - 2 * (w * b_data(Mv, Yv, Ef)).sum(1) + torch.einsum("pk,pkl,pl->p", w, A, w)
            a_p, b_p = self.psi_prior
            self.psi[v] = ((sse + 2 * b_p) / (n_obs + 2 * a_p)).clamp(min=self.psi_floor)
        X = data.X
        d = X.shape[1]
        eye = torch.eye(d, device=self.device, dtype=self.dtype)
        # B_k ~ N(0, b_ridge^-1 I); per factor ridge regression with prior variance s2_k
        A = X.T @ X + self.b_ridge * self.s2[:, None, None] * eye  # (K, d, d)
        self.B = torch.linalg.solve(A, (X.T @ mean).T[:, :, None])[:, :, 0]
        if self.learn_scale:
            dv = torch.diagonal(cov, dim1=1, dim2=2)
            self.s2 = (dv + (mean - X @ self.B.T) ** 2).mean(0).clamp(min=1e-4)
            # fix the scale of each factor (unit second moment across samples); a reparameterization that
            # removes the trade-off between loading scale (penalized by ARD) and covariate effects B
            q = torch.sqrt(dv.mean(0) + mean.var(0) + 1e-12)
            self.B = self.B / q[:, None]
            self.s2 = self.s2 / q ** 2
            for v in range(data.V):
                c = bs.cols[v].to(self.device)
                self.L[v] = self.L[v] * q[c][None, :]
                self.L_var[v] = self.L_var[v] * (q[c] ** 2)[None, :]
        if self.ard:
            self._update_alpha(data)

    def _update_alpha(self, data):
        if self.ard == "view":
            for v in range(data.V):
                p = data.p[v]
                self.alpha[v] = ((p + 2 * self.a0) / ((self.L[v] ** 2 + self.L_var[v]).sum(0) + 2 * self.b0)).clamp(max=self.alpha_max)
            return
        # 'block': one precision per latent factor, pooled over all views loading on its block
        num = torch.zeros(self.bs.K, device=self.device, dtype=self.dtype)
        den = torch.zeros(self.bs.K, device=self.device, dtype=self.dtype)
        for v in range(data.V):
            c = self.bs.cols[v].to(self.device)
            num[c] += data.p[v]
            den[c] += (self.L[v] ** 2 + self.L_var[v]).sum(0)
        alpha = ((num + 2 * self.a0) / (den + 2 * self.b0)).clamp(max=self.alpha_max)
        for v in range(data.V):
            self.alpha[v] = alpha[self.bs.cols[v].to(self.device)]

    # ------------------------------------------------------------------ API
    def fit(self, data, n_iter=500, tol=1e-6, verbose=False, min_iter=20):
        data = self._prep(data)
        self.bs = BlockStructure(data.ome, data.tissue, **self.k)
        self._init(data)
        prev = -np.inf
        for it in range(n_iter):
            mean, cov, ll = self.e_step(data, return_ll=True)
            obj = ll.sum().item()
            self.history.append(obj)
            if verbose and (it % 10 == 0):
                print(f"iter {it} loglik {obj:.2f}", flush=True)
            if it >= min_iter and abs(obj - prev) < tol * abs(prev):
                break
            prev = obj
            self.m_step(data, mean, cov)
        self.mean, self.cov = self.e_step(data)
        return self

    def project_features(self, v, Ynew, Mnew):
        """Loadings for additional features of view v (N x q data, mask) given the fitted latent posterior:
        one M-step with the fitted ARD precisions. Returns (mu (q,), Lambda (q, K_v), psi (q,))."""
        Ynew = Ynew.to(self.device, self.dtype)
        Mnew = Mnew.to(self.device, self.dtype)
        c = self.bs.cols[v].to(self.device)
        N = Ynew.shape[0]
        Ef = torch.cat([torch.ones(N, 1, device=self.device, dtype=self.dtype), self.mean[:, c]], 1)
        Et = Ef[:, :, None] * Ef[:, None, :]
        Et[:, 1:, 1:] += self.cov[:, c[:, None], c[None, :]]
        A = torch.einsum("np,nkl->pkl", Mnew, Et)
        b = (Mnew * Ynew).T @ Ef
        reg = torch.cat([torch.full((1,), 1e-6, device=self.device, dtype=self.dtype), self.alpha[v]])
        psi = torch.ones(Ynew.shape[1], device=self.device, dtype=self.dtype)
        for _ in range(10):  # alternate loadings and noise variance
            w = torch.linalg.solve(A + torch.diag_embed(psi[:, None] * reg[None, :]), b[:, :, None])[:, :, 0]
            sse = (Mnew * Ynew ** 2).sum(0) - 2 * (w * b).sum(1) + torch.einsum("pk,pkl,pl->p", w, A, w)
            a_p, b_p = self.psi_prior
            psi = ((sse + 2 * b_p) / (Mnew.sum(0) + 2 * a_p)).clamp(min=self.psi_floor)
        return w[:, 0], w[:, 1:], psi

    def loglik(self, data):
        data = self._prep(data)
        return self.e_step(data, return_ll=True)[2]

    def transform(self, data):
        data = self._prep(data)
        return self.e_step(data)[0]

    def predict(self, data, blocks=None):
        """Posterior mean reconstruction of every view (including unobserved entries) given observed data.
        blocks: optional list of block types ('S','O','T','V') to include."""
        data = self._prep(data)
        mean = self.e_step(data)[0]
        out = []
        for v in range(data.V):
            c = self.bs.cols[v].to(self.device)
            Lv = self.L[v]
            if blocks is not None:
                keep = torch.zeros(len(c), dtype=torch.bool, device=self.device)
                for name, pos in self.bs.view_block_pos[v].items():
                    if self.bs.block_type_of(name) in blocks:
                        keep[pos.to(self.device)] = True
                Lv = Lv * keep[None, :]
                out.append(mean[:, c] @ Lv.T)
            else:
                out.append(self.mu[v] + mean[:, c] @ Lv.T)
        return out

    def block_components(self, data):
        """Dict block_type -> list over views of N x p_v posterior-mean contributions."""
        data = self._prep(data)
        mean = self.e_step(data)[0]
        comps = {t: [] for t in "SOTV"}
        for v in range(data.V):
            c = self.bs.cols[v].to(self.device)
            for t in "SOTV":
                acc = torch.zeros(data.N, data.p[v], device=self.device, dtype=self.dtype)
                for name, pos in self.bs.view_block_pos[v].items():
                    if self.bs.block_type_of(name) == t:
                        pos = pos.to(self.device)
                        acc += mean[:, c[pos]] @ self.L[v][:, pos].T
                comps[t].append(acc)
        return comps

    def variance_explained(self, data):
        """Fraction of observed variance in each view captured by each block type (posterior means)."""
        d = self._prep(data)
        comps = self.block_components(d)
        rows = []
        for v in range(d.V):
            tot = ((d.Y[v] - self.mu[v]) ** 2 * d.M[v]).sum().item()
            row = {"view": d.view_names[v] if d.view_names else v, "ome": d.ome[v], "tissue": d.tissue[v]}
            for t in "SOTV":
                row[t] = ((comps[t][v] ** 2) * d.M[v]).sum().item() / max(tot, 1e-12)
            rows.append(row)
        return pd.DataFrame(rows)

    def effects(self, coef_idx):
        """Per view p_v x len(coef_idx) model-implied covariate effects  Lambda_v B[cols_v, coef_idx]."""
        out = []
        for v in range(len(self.L)):
            c = self.bs.cols[v].to(self.device)
            out.append(self.L[v] @ self.B[c][:, coef_idx])
        return out

    def block_effects(self, coef_idx):
        """Dict block_type -> list over views of p_v x len(coef_idx) effects through that block type."""
        res = {t: [] for t in "SOTV"}
        for v in range(len(self.L)):
            c = self.bs.cols[v].to(self.device)
            for t in "SOTV":
                e = torch.zeros(self.L[v].shape[0], len(coef_idx), device=self.device, dtype=self.dtype)
                for name, pos in self.bs.view_block_pos[v].items():
                    if self.bs.block_type_of(name) == t:
                        pos = pos.to(self.device)
                        e += self.L[v][:, pos] @ self.B[c[pos]][:, coef_idx]
                res[t].append(e)
        return res

    def active_factors(self, thresh=1e-3):
        """Number of factors per block whose loadings explain a non-negligible amount (sum over views of ||lambda_k||^2/p_v)."""
        res = {}
        for name, typ, s, k in self.bs.blocks:
            tot = torch.zeros(k, device=self.device, dtype=self.dtype)
            for v in range(len(self.L)):
                if name in self.bs.view_block_pos[v]:
                    pos = self.bs.view_block_pos[v][name].to(self.device)
                    tot += (self.L[v][:, pos] ** 2).mean(0)
            res[name] = int((tot > thresh).sum().item())
        return res

    def state_dict(self):
        sd = {"B": self.B, "s2": self.s2}
        for v in range(len(self.L)):
            sd[f"L{v}"], sd[f"mu{v}"], sd[f"psi{v}"], sd[f"alpha{v}"] = self.L[v], self.mu[v], self.psi[v], self.alpha[v]
        sd["mean"], sd["cov"] = self.mean, self.cov
        return {k: t.detach().cpu().contiguous() for k, t in sd.items()}


def b_data(M, Y, Ef):
    return (M * Y).T @ Ef


def build_graph(edges, p, device="cuda", dtype=torch.float64):
    """edges: array (E, 3) of (global_i, global_j, sign). Returns symmetric sparse adjacency and degree."""
    e = np.asarray(edges)
    P = int(sum(p))
    i = np.concatenate([e[:, 0], e[:, 1]]).astype(np.int64)
    j = np.concatenate([e[:, 1], e[:, 0]]).astype(np.int64)
    s = np.concatenate([e[:, 2], e[:, 2]]).astype(np.float64)
    A = torch.sparse_coo_tensor(torch.tensor(np.stack([i, j])), torch.tensor(s), (P, P)).coalesce().to(device=device, dtype=dtype)
    deg = torch.zeros(P, dtype=dtype)
    deg.index_add_(0, torch.tensor(i), torch.tensor(np.abs(s)))
    return {"A": A, "deg": deg.to(device)}
