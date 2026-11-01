"""Convex counterpart of tMCFA: overlapping-group nuclear norm decomposition with missing data.

    min_{Z^S, Z^O, Z^T, Z^V}  1/2 sum_v ||M_v * (Y_v - Z^S_v - Z^O_v - Z^T_v - Z^V_v)||_F^2
        + lam_S ||Z^S||_*  + sum_m lam_m ||[Z^O_v]_{v in m}||_* + sum_t lam_t ||[Z^T_v]_{v in t}||_* + sum_v lam_v ||Z^V_v||_*

Each Z^type is an N x P matrix (P = sum_v p_v); the nuclear norm of a block is taken over the column-concatenation
of the views that share it. lam_b = c (sqrt(N_b) + sqrt(P_b)) scales with the expected spectral norm of a
noise matrix of the same size, leaving one global tuning parameter c. Solved with FISTA (with adaptive restart).
"""
import math

import numpy as np
import pandas as pd
import torch

from .blocks import BlockStructure


def svt(X, tau):
    U, S, Vt = torch.linalg.svd(X, full_matrices=False)
    S = torch.clamp(S - tau, min=0)
    r = int((S > 0).sum())
    return (U[:, :r] * S[:r]) @ Vt[:r], r


class ConvexTMCFA:
    def __init__(self, c=1.0, weights=None, min_views=2, device="cuda", dtype=torch.float32):
        self.c = c
        self.weights = weights or {"S": 1.0, "O": 1.0, "T": 1.0, "V": 1.0}
        self.min_views, self.device, self.dtype = min_views, device, dtype

    def _groups(self, data):
        off = np.cumsum([0] + data.p)
        cols = [torch.arange(off[v], off[v + 1], device=self.device) for v in range(data.V)]
        groups = [("S", "S", list(range(data.V)))]
        for o in dict.fromkeys(data.ome):
            vs = [v for v in range(data.V) if data.ome[v] == o]
            if len(vs) >= self.min_views:
                groups.append((f"O:{o}", "O", vs))
        for t in dict.fromkeys(data.tissue):
            vs = [v for v in range(data.V) if data.tissue[v] == t]
            if len(vs) >= self.min_views:
                groups.append((f"T:{t}", "T", vs))
        for v in range(data.V):
            groups.append((f"V:{v}", "V", [v]))
        out = []
        for name, typ, vs in groups:
            idx = torch.cat([cols[v] for v in vs])
            n_b = int((torch.stack([data.M[v].sum(1) > 0 for v in vs]).any(0)).sum())
            lam = self.c * self.weights[typ] * (math.sqrt(n_b) + math.sqrt(len(idx)))
            out.append((name, typ, idx, lam))
        return out, cols

    def fit(self, data, n_iter=500, tol=1e-6, verbose=False):
        d = data.to(self.device, self.dtype)
        Y, M = d.concat()
        N, P = Y.shape
        self.groups, self.cols = self._groups(d)
        types = "SOTV"
        Z = {t: torch.zeros(N, P, device=self.device, dtype=self.dtype) for t in types}
        Zp = {t: Z[t].clone() for t in types}
        W = {t: Z[t].clone() for t in types}
        step = 1.0 / len(types)
        tk = 1.0
        prev = np.inf
        self.history = []
        for it in range(n_iter):
            R = M * (sum(W.values()) - Y)
            ranks = {}
            for t in types:
                G = W[t] - step * R
                Znew = torch.zeros_like(G)
                for name, typ, idx, lam in self.groups:
                    if typ != t:
                        continue
                    sub, r = svt(G[:, idx], step * lam)
                    Znew[:, idx] = sub
                    ranks[name] = r
                Zp[t], Z[t] = Z[t], Znew
            obj = self.objective(Y, M, Z)
            self.history.append(obj)
            if obj > prev:  # adaptive restart
                tk = 1.0
            tn = (1 + math.sqrt(1 + 4 * tk ** 2)) / 2
            for t in types:
                W[t] = Z[t] + ((tk - 1) / tn) * (Z[t] - Zp[t])
            tk = tn
            if verbose and it % 20 == 0:
                print(it, obj, flush=True)
            if it > 10 and abs(prev - obj) < tol * abs(obj):
                break
            prev = obj
        self.Z, self.ranks = Z, ranks
        self.data_p = d.p
        return self

    def objective(self, Y, M, Z):
        f = 0.5 * ((M * (Y - sum(Z.values()))) ** 2).sum().item()
        for name, typ, idx, lam in self.groups:
            f += lam * torch.linalg.svdvals(Z[typ][:, idx]).sum().item()
        return f

    def split(self, Zt):
        return [Zt[:, c] for c in self.cols]

    def predict(self, data=None, blocks=None):
        types = blocks or "SOTV"
        tot = sum(self.Z[t] for t in types)
        return self.split(tot)

    def block_components(self, data=None):
        return {t: self.split(self.Z[t]) for t in "SOTV"}

    def variance_explained(self, data):
        d = data.to(self.device, self.dtype)
        comps = self.block_components()
        rows = []
        for v in range(d.V):
            tot = (d.Y[v] ** 2 * d.M[v]).sum().item()
            row = {"view": d.view_names[v] if d.view_names else v, "ome": d.ome[v], "tissue": d.tissue[v]}
            for t in "SOTV":
                row[t] = ((comps[t][v] ** 2) * d.M[v]).sum().item() / max(tot, 1e-12)
            rows.append(row)
        return pd.DataFrame(rows)

    def effects(self, data, coef_idx, observed_only=True):
        """OLS of the fitted low-rank signal on covariates, per view (p_v x len(coef_idx))."""
        d = data.to(self.device, self.dtype)
        pred = self.predict()
        out = []
        for v in range(d.V):
            rows = d.M[v].sum(1) > 0 if observed_only else torch.ones(d.N, dtype=torch.bool, device=self.device)
            X = d.X[rows]
            A = X.T @ X + 1e-3 * torch.eye(X.shape[1], device=self.device, dtype=self.dtype)
            beta = torch.linalg.solve(A, X.T @ pred[v][rows])  # (d, p)
            out.append(beta[coef_idx].T)
        return out
