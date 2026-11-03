"""MOFA+ (mofapy2) baseline with the same interface as TMCFA / PVAEWrapper.

MOFA+ fits one set of factors shared by all views, with view x factor ARD and spike-and-slab sparsity on the
loadings, so which views a factor affects is learned rather than fixed by the ome/tissue design. It has no
covariate-dependent prior, so covariate effects are estimated in two stages: E[Z] is regressed on the design,
B = (X'X)^-1 X'E[Z], and the effect on view v is W_v B^T. For the block partition, each factor is assigned post hoc to a
block type from the views in which it explains variance: >= 2 omes and >= 2 tissues -> shared, one ome -> ome,
one tissue -> tissue, a single view -> view.
"""
import numpy as np
import pandas as pd
import torch


def fit_mofa(data, n_factors=50, n_iter=1000, seed=0, gpu=True, spikeslab=True, verbose=False, active_r2=0.005,
             device="cuda"):
    from mofapy2.run.entry_point import entry_point
    Y = [y.cpu().numpy().astype(np.float32) for y in data.Y]
    M = [m.cpu().numpy() > 0 for m in data.M]
    mu = [np.where(m, y, 0).sum(0) / np.maximum(m.sum(0), 1) for y, m in zip(Y, M)]
    Yn = [[np.where(m, y - u, np.nan).astype(np.float32)] for y, m, u in zip(Y, M, mu)]
    names = data.view_names or [f"v{v}" for v in range(data.V)]
    ent = entry_point()
    ent.set_data_options(scale_views=False, scale_groups=False, center_groups=False, use_float32=True)
    ent.set_data_matrix(Yn, views_names=list(names), groups_names=["all"],
                        samples_names=[[str(s) for s in (data.sample_ids or range(data.N))]],
                        features_names=[[f"{n}:{i}" for i in range(p)] for n, p in zip(names, data.p)])
    ent.set_model_options(factors=n_factors, spikeslab_weights=spikeslab, ard_weights=True, ard_factors=False)
    ent.set_train_options(iter=n_iter, convergence_mode="fast", dropR2=None, gpu_mode=gpu, seed=seed,
                          verbose=False, quiet=not verbose, startELBO=1, freqELBO=5)
    ent.build()
    ent.run()
    nodes = ent.model.nodes
    Z = nodes["Z"].getExpectation()
    Z2 = nodes["Z"].getExpectations()["E2"]
    W = nodes["W"].getExpectation()
    tau = nodes["Tau"].getExpectation()
    return MOFAWrapper(data, Z, Z2 - Z ** 2, W, mu, tau, device=device, active_r2=active_r2)


def _block_type(omes, tissues):
    if len(omes) == 0:
        return None
    if len(omes) == 1 and len(tissues) == 1:
        return "V"
    if len(omes) == 1:
        return "O"
    if len(tissues) == 1:
        return "T"
    return "S"


class MOFAWrapper:
    def __init__(self, data, Z, Zvar, W, mu, tau, device="cuda", active_r2=0.005):
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.device = device
        self.mean, self.var = f(Z), f(Zvar)
        self.W = [f(w) for w in W]
        self.mu = [f(u) for u in mu]
        self.psi = [1.0 / f(t).reshape(-1, f(t).shape[-1]).mean(0) if np.ndim(t) > 1 else 1.0 / f(t) for t in tau]
        self.ome, self.tissue, self.p = list(data.ome), list(data.tissue), data.p
        X = data.X.to(device, torch.float32)
        self.B = torch.linalg.lstsq(X, self.mean).solution.T  # K x d, two-stage covariate effects
        # per view x factor fraction of (observed, centered) variance explained, as in MOFA
        K = self.mean.shape[1]
        r2 = np.zeros((data.V, K))
        for v in range(data.V):
            m = data.M[v].to(device, torch.float32)
            yc = (data.Y[v].to(device, torch.float32) - self.mu[v]) * m
            tot = (yc ** 2).sum()
            for k in range(K):
                pred = self.mean[:, k:k + 1] @ self.W[v][:, k:k + 1].T
                r2[v, k] = (1 - ((yc - pred * m) ** 2).sum() / tot).item()
        self.r2 = r2
        self.factor_type = []
        for k in range(K):
            act = np.where(r2[:, k] > active_r2)[0]
            self.factor_type.append(_block_type({self.ome[v] for v in act}, {self.tissue[v] for v in act}))

    @property
    def L(self):
        return self.W

    def transform(self, data=None):
        return self.mean

    @torch.no_grad()
    def predict(self, data=None, blocks=None):
        if blocks is None:
            return [self.mu[v] + self.mean @ self.W[v].T for v in range(len(self.W))]
        c = self.block_components(types=blocks)
        return [sum(c[t][v] for t in blocks) for v in range(len(self.W))]

    def _type_mask(self, t):
        return torch.tensor([ft == t for ft in self.factor_type], device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def block_components(self, data=None, types="SOTV"):
        return {t: [(self.mean * self._type_mask(t)) @ w.T for w in self.W] for t in types}

    @torch.no_grad()
    def effects(self, coef_idx):
        return [w @ self.B[:, coef_idx] for w in self.W]

    @torch.no_grad()
    def block_effects(self, coef_idx):
        return {t: [(w * self._type_mask(t)) @ self.B[:, coef_idx] for w in self.W] for t in "SOTV"}

    @torch.no_grad()
    def variance_explained(self, data):
        comps = self.block_components()
        rows = []
        for v in range(data.V):
            m = data.M[v].to(self.device, torch.float32)
            tot = (((data.Y[v].to(self.device, torch.float32) - self.mu[v]) * m) ** 2).sum().item()
            row = {"view": data.view_names[v] if data.view_names else v, "ome": data.ome[v], "tissue": data.tissue[v]}
            for t in "SOTV":
                row[t] = ((comps[t][v] ** 2) * m).sum().item() / max(tot, 1e-12)
            rows.append(row)
        return pd.DataFrame(rows)

    def state_dict(self):
        sd = {"Z": self.mean, "Zvar": self.var, "B": self.B}
        for v in range(len(self.W)):
            sd[f"W{v}"], sd[f"mu{v}"] = self.W[v], self.mu[v]
        return {k: t.detach().cpu().contiguous() for k, t in sd.items()}

    def factor_table(self, view_names):
        return pd.DataFrame(self.r2, index=view_names, columns=[f"F{k}" for k in range(self.r2.shape[1])])
