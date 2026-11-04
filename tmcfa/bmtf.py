"""Bayesian multi-view tensor factorization (BMTF; Khan and Kaski, ECML 2014), Gibbs sampler ported from the authors'
R code (bmtf.R, research.cs.aalto.fi/pml/software/bmtf) to torch.

Each ome m is a tensor Y_m (N animals x D_m features x L_m tissues); features must be matched across tissues
(genes, proteins, sites, metabolites; ATAC as gene-level accessibility). With K components shared by all omes,
    Y_m[n, d, l] = sum_k X[n, k] U[l, k] W_m[d, k] + e,   e ~ N(0, 1 / tau_m),
X ~ N(0, I) (animal scores), U (tissue profiles, shared across omes, element-wise ARD), W_m = Z_mk * w with w
element-wise ARD and a spike-and-slab indicator Z_mk (ome-component activity, sampled after z_start iterations),
tau_m ~ Gamma (one noise precision per ome, the default 'S' setting). ARD is view-wise (the authors' elementwiseAlpha =
FALSE option; one precision per component for U and per ome x component for W): with the element-wise default, a
loading with no data behind it (a component with near-zero tissue profile in all tissues of an ome) does a random walk
under the Gamma(1, 1) hyperprior and diverged on MoTrPAC. Hyperparameters and update order follow the R
defaults (a0 = b0 = 1, Beta(1, 1) on the activity probability, columns of X and U rescaled to unit s.d. with the
scale moved to W).

Missing data: an animal-tissue slice that is not measured, or a feature absent from a tissue, enters through a
separable mask S[n, l] F[d, l] that is marginalized exactly; isolated missing values inside measured slices are
imputed with the current model mean each iteration, the EM-type scheme of the R code.
Covariate effects are estimated in two stages (regressing the animal scores X on the design), averaged over samples.
"""
import math

import numpy as np
import torch


class BMTF:
    def __init__(self, K=50, burnin=3000, n_samples=1000, z_start=500, a0=1.0, b0=1.0, a0t=1.0, b0t=1.0,
                 init_tau=1e3, elementwise_alpha=False, seed=0, device="cuda", dtype=torch.float32, verbose=False):
        self.K, self.burnin, self.n_samples, self.z_start = K, burnin, n_samples, z_start
        self.a0, self.b0, self.a0t, self.b0t, self.init_tau = a0, b0, a0t, b0t, init_tau
        self.elementwise_alpha = elementwise_alpha
        self.seed, self.device, self.dtype, self.verbose = seed, device, dtype, verbose

    # ------------------------------------------------------------------ tensors from views
    def _build(self, data):
        """Group views by ome; features matched by feature ID across tissues."""
        self.omes = list(dict.fromkeys(data.ome))
        self.tissues = list(dict.fromkeys(data.tissue))
        self.view_map = {}  # v -> (m, feature index into D_m, slice l within ome)
        self.T = []  # per ome: list of global tissue indices
        Ys, Ss, Fs, Os = [], [], [], []
        for m, o in enumerate(self.omes):
            vs = [v for v in range(data.V) if data.ome[v] == o]
            feats = list(dict.fromkeys(f for v in vs for f in data.feature_ids[v]))
            fidx = {f: i for i, f in enumerate(feats)}
            Dm, Lm = len(feats), len(vs)
            Y = torch.zeros(data.N, Dm, Lm, dtype=self.dtype)
            O = torch.zeros(data.N, Dm, Lm, dtype=torch.bool)  # observed entries
            F = torch.zeros(Dm, Lm, dtype=self.dtype)
            S = torch.zeros(data.N, Lm, dtype=self.dtype)
            for l, v in enumerate(vs):
                idx = torch.tensor([fidx[f] for f in data.feature_ids[v]])
                Y[:, idx, l] = data.Y[v].to(self.dtype).cpu()
                O[:, idx, l] = data.M[v].cpu() > 0
                F[idx, l] = 1
                S[:, l] = (data.M[v].sum(1) > 0).float().cpu()
                self.view_map[v] = (m, idx, l)
            self.T.append([self.tissues.index(data.tissue[v]) for v in vs])
            Ys.append(Y), Ss.append(S), Fs.append(F), Os.append(O)
        dev = lambda t: t.to(self.device)
        self.Y, self.S, self.F, self.O = [dev(y) for y in Ys], [dev(s) for s in Ss], [dev(f) for f in Fs], [dev(o) for o in Os]
        # support of the separable mask, and missing values inside it (imputed)
        self.Ms = [s[:, None, :] * f[None] for s, f in zip(self.S, self.F)]
        self.na = [(ms > 0) & ~o for ms, o in zip(self.Ms, self.O)]
        # center features on observed entries
        self.mu = []
        for m in range(len(self.omes)):
            o = self.O[m].to(self.dtype)
            mu = (self.Y[m] * o).sum(0) / o.sum(0).clamp(min=1)  # D x L
            self.Y[m] = (self.Y[m] - mu) * self.Ms[m]
            self.mu.append(mu)

    # ------------------------------------------------------------------ helpers
    def _gamma(self, shape, rate):
        return torch.distributions.Gamma(shape, rate).sample()

    def _pred(self, m):
        Ul = self.U[self.T[m]]  # L_m x K
        return torch.einsum("nk,dk,lk->ndl", self.X, self.W[m], Ul)

    def fit(self, data):
        torch.manual_seed(self.seed)
        self._build(data)
        dev, dt, K = self.device, self.dtype, self.K
        M, N, L = len(self.omes), data.N, len(self.tissues)
        D = [y.shape[1] for y in self.Y]
        self.X = torch.randn(N, K, device=dev, dtype=dt)
        self.U = torch.randn(L, K, device=dev, dtype=dt)
        alphaU = torch.full((L, K), float(K), device=dev, dtype=dt)
        alpha = [torch.full((d, K), float(K), device=dev, dtype=dt) for d in D]
        Z = torch.ones(M, K, device=dev, dtype=dt)
        tau = torch.full((M,), self.init_tau, device=dev, dtype=dt)
        r = 0.5
        self.W = [torch.zeros(d, K, device=dev, dtype=dt) for d in D]
        n_obs = [float(o.sum()) for o in self.O]
        total = self.burnin + self.n_samples
        acc_pred = [torch.zeros_like(y) for y in self.Y]
        self.trace = []
        for it in range(1, total + 1):
            if it == 1:
                # initialization of W by regularized regression (as the R code), then ARD on U
                for m in range(M):
                    Ul = self.U[self.T[m]]
                    XU = torch.einsum("nk,lk->nlk", self.X, Ul)
                    covW = torch.eye(K, device=dev, dtype=dt) + self.init_tau * (self.X.T @ self.X) * (Ul.T @ Ul)
                    ev, Q = torch.linalg.eigh(covW)
                    covW_inv = (Q / ev) @ Q.T
                    est = torch.einsum("ndl,nlk->dk", self.Y[m], XU)
                    self.W[m] = est @ covW_inv * self.init_tau + torch.randn(D[m], K, device=dev, dtype=dt) @ (Q / ev.sqrt()).T
                alphaU = self._gamma(torch.full_like(self.U, self.a0 + 0.5), self.b0 + self.U ** 2 / 2)
            else:
                # ---- W and Z, one component at a time
                E = [self.Ms[m] * (self.Y[m] - self._pred(m)) for m in range(M)]
                for m in range(M):
                    Ul = self.U[self.T[m]]
                    SX2 = torch.einsum("nl,nk->lk", self.S[m], self.X ** 2)  # sum_n S[n,l] X_nk^2
                    for k in range(K):
                        xk, uk, wk = self.X[:, k], Ul[:, k], self.W[m][:, k]
                        lam = tau[m] * (self.F[m] * (SX2[:, k] * uk ** 2)[None]).sum(1) + alpha[m][:, k]
                        # residual with component k added back, projected on x_k u_k
                        proj = torch.einsum("ndl,n,l->d", E[m], xk, uk) + wk * (self.F[m] * (SX2[:, k] * uk ** 2)[None]).sum(1)
                        mu = tau[m] * proj / lam
                        if it > self.z_start:
                            logpr = 0.5 * ((alpha[m][:, k].log() - lam.log()).sum() + (mu ** 2 * lam).sum()) \
                                + math.log(r) - math.log(1 - r)
                            Z[m, k] = float(torch.rand(()) < torch.sigmoid(logpr))
                        wnew = (mu + torch.randn_like(mu) / lam.sqrt()) * Z[m, k]
                        E[m] -= self.Ms[m] * torch.einsum("n,d,l->ndl", xk, wnew - wk, uk)
                        self.W[m][:, k] = wnew
                r = (1 + Z.sum().item()) / (M * K + 2)
            # ---- X
            P = torch.eye(K, device=dev, dtype=dt).expand(N, K, K).clone()
            h = torch.zeros(N, K, device=dev, dtype=dt)
            for m in range(M):
                Ul = self.U[self.T[m]]
                G = torch.einsum("dl,dk,dj->lkj", self.F[m], self.W[m], self.W[m])  # L_m x K x K
                P += tau[m] * torch.einsum("nl,lkj,lk,lj->nkj", self.S[m], G, Ul, Ul)
                h += tau[m] * torch.einsum("ndl,dk,lk->nk", self.Y[m], self.W[m], Ul)
            Lc = torch.linalg.cholesky(P)
            mean = torch.cholesky_solve(h[:, :, None], Lc)[:, :, 0]
            eps = torch.linalg.solve_triangular(Lc.transpose(1, 2), torch.randn(N, K, 1, device=dev, dtype=dt), upper=True)[:, :, 0]
            self.X = mean + eps
            Rx = self.X.std(0).clamp(min=1e-8)
            self.X = self.X / Rx
            self.W = [w * Rx for w in self.W]
            # ---- U (per tissue, masks differ across tissues)
            P = torch.diag_embed(alphaU).clone()
            h = torch.zeros(L, K, device=dev, dtype=dt)
            for m in range(M):
                t = torch.tensor(self.T[m], device=dev)
                G = torch.einsum("dl,dk,dj->lkj", self.F[m], self.W[m], self.W[m])
                SXX = torch.einsum("nl,nk,nj->lkj", self.S[m], self.X, self.X)
                P.index_add_(0, t, tau[m] * G * SXX)
                h.index_add_(0, t, tau[m] * torch.einsum("ndl,nk,dk->lk", self.Y[m], self.X, self.W[m]))
            Lc = torch.linalg.cholesky(P)
            mean = torch.cholesky_solve(h[:, :, None], Lc)[:, :, 0]
            eps = torch.linalg.solve_triangular(Lc.transpose(1, 2), torch.randn(L, K, 1, device=dev, dtype=dt), upper=True)[:, :, 0]
            self.U = mean + eps
            Ru = self.U.std(0).clamp(min=1e-8)
            self.U = self.U / Ru
            self.W = [w * Ru for w in self.W]
            # ---- ARD precisions (element-wise), zero loadings drawn from the prior
            if self.elementwise_alpha:
                alphaU = self._gamma(torch.full_like(self.U, self.a0 + 0.5), self.b0 + self.U ** 2 / 2) + 1e-7
                for m in range(M):
                    nz = self.W[m] != 0
                    shape = torch.where(nz, self.a0 + 0.5, self.a0)
                    alpha[m] = self._gamma(shape, self.b0 + self.W[m] ** 2 / 2) + 1e-7
            else:  # view-wise: one precision per component (U) and per ome x component (W)
                aU = self._gamma(torch.full((K,), self.a0 + L / 2, device=dev, dtype=dt), self.b0 + (self.U ** 2).sum(0) / 2)
                alphaU = aU[None].expand(L, K).clone() + 1e-7
                for m in range(M):
                    am = self._gamma(torch.full((K,), self.a0 + D[m] / 2, device=dev, dtype=dt),
                                     self.b0 + (self.W[m] ** 2).sum(0) / 2)
                    alpha[m] = am[None].expand(D[m], K).clone() + 1e-7
            # ---- noise and imputation
            sse_tot = 0.0
            for m in range(M):
                pred = self._pred(m)
                self.Y[m] = torch.where(self.na[m], pred, self.Y[m])
                sse = float((((self.Y[m] - pred) * self.O[m]) ** 2).sum())
                tau[m] = self._gamma(torch.tensor(self.a0t + n_obs[m] / 2, device=dev), torch.tensor(self.b0t + sse / 2, device=dev))
                sse_tot += sse
                if it > self.burnin:
                    acc_pred[m] += pred
            if it > self.burnin:
                self._accumulate_effects(data)
            self.trace.append(dict(iter=it, sse=sse_tot, active=int(Z.sum().item()), tau=tau.tolist()))
            if self.verbose and it % 250 == 0:
                print("bmtf", it, round(sse_tot, 1), "active", int(Z.sum().item()), "tau", [round(t, 2) for t in tau.tolist()],
                      "max|X| %.1f max|U| %.1f" % (self.X.abs().max(), self.U.abs().max()),
                      "max|W|", [round(float(w.abs().max()), 1) for w in self.W],
                      "max|imputed|", [round(float((self.Y[m] * self.na[m]).abs().max()), 1) for m in range(M)], flush=True)
        self.pred_mean = [a / self.n_samples for a in acc_pred]
        self.eff_mean = [a / self.n_samples for a in self.eff_acc]
        self.Z, self.tau = Z, tau
        return self

    # ------------------------------------------------------------------ two-stage covariate effects
    def _accumulate_effects(self, data):
        Xd = data.X.to(self.device, self.dtype)
        B = torch.linalg.solve(Xd.T @ Xd + 1e-3 * torch.eye(Xd.shape[1], device=self.device, dtype=self.dtype),
                               Xd.T @ self.X)  # d x K
        if not hasattr(self, "eff_acc"):
            self.eff_acc = [torch.zeros(y.shape[1], y.shape[2], Xd.shape[1], device=self.device, dtype=self.dtype)
                            for y in self.Y]
        for m in range(len(self.omes)):
            self.eff_acc[m] += torch.einsum("dk,lk,ck->dlc", self.W[m], self.U[self.T[m]], B)

    # ------------------------------------------------------------------ outputs in view layout
    def predict(self, data=None, blocks=None):
        out = []
        for v in range(len(self.view_map)):
            m, idx, l = self.view_map[v]
            idx = idx.to(self.device)
            out.append(self.pred_mean[m][:, idx, l] + self.mu[m][idx, l])
        return out

    def effects(self, coef_idx):
        out = []
        for v in range(len(self.view_map)):
            m, idx, l = self.view_map[v]
            out.append(self.eff_mean[m][idx.to(self.device), l][:, coef_idx])
        return out
