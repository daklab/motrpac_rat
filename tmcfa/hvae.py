"""Hierarchical tMCFA: a structured VAE with per-view embeddings.

Generative model, for animal n and view v (p_v features, embedding dimension q_v):
    f_n ~ N(B chi_n, I_K)                                   top level: shared / ome / tissue / view blocks
    u_nv | f_n ~ N(Lambda_v f_n^(v), D_v)                   middle: view embedding, D_v diagonal (q_v x q_v)
    y_nv | u_nv ~ N(mu_v + W_v u_nv [+ phi_v(u_nv)], Psi_v)  bottom: per-view (P)PCA decoder, Psi_v diagonal

Inference (structured VAE, Johnson et al. 2016): each view sends a Gaussian recognition potential on u_nv,
    exp(-1/2 u^T P_nv u + t_nv^T u),  P_nv = R_v^T diag(m_nv rho_v) R_v,  t_nv = R_v^T (m_nv rho_v (y_nv - mu_v)),
computed by PPCA-style aggregation over the observed features only (m_nv = observation mask). With R_v = W_v and
rho_v = 1/psi_v (tied, default) this is the exact likelihood of u for the linear decoder. Integrating u_nv out
gives a Gaussian message on a = Lambda_v f with precision J_nv = D^-1 - D^-1 (P_nv + D^-1)^-1 D^-1 and natural
parameter h_nv = D^-1 (P_nv + D^-1)^-1 t_nv, so q(f_n) is computed exactly; q(u_nv | f_n) is Gaussian with
precision P_nv + D^-1. The ELBO uses reparameterized samples of f and u and analytic entropies. For a linear decoder
q equals the exact posterior (variational EM); with an MLP residual decoder it is a structured VAE.

Information that a view carries about f is bounded by Lambda_v^T D_v^-1 Lambda_v however many features it has,
so views with many features cannot dominate, and missing features contribute nothing (no imputation).
"""
import math

import numpy as np
import torch
import torch.nn as nn

from .blocks import BlockStructure


def _pca_init(Y, M, q):
    """Top-q principal axes of a view (mean-imputed, standardized data). Returns W (p x q) and scores (N x q)."""
    X = Y * M
    rows = M.sum(1) > 0
    Xo = X[rows]
    U, S, Vt = torch.linalg.svd(Xo, full_matrices=False)
    n = rows.sum().item()
    W = Vt[:q].T * S[:q] / math.sqrt(n)
    return W


class HierarchicalTMCFA(nn.Module):
    def __init__(self, data, q, k_shared=10, k_ome=5, k_tissue=5, k_view=3, decoder="linear", dec_hidden=64,
                 tied=True, b_prior=1.0, w_prior=1.0, psi_floor=0.1, psi_prior=(5.0, 2.5), d_floor=1e-3, lam_init=0.1,
                 d_fixed=None, d_prior=None, encoder="exact", enc_kw=None):
        super().__init__()
        self.bs = bs = BlockStructure(data.ome, data.tissue, k_shared, k_ome, k_tissue, k_view)
        self.p, self.q = list(data.p), list(q)
        V, d = data.V, data.X.shape[1]
        self.decoder_type, self.tied = decoder, tied
        self.b_prior, self.w_prior = b_prior, w_prior
        self.psi_floor, self.psi_prior, self.d_floor = psi_floor, psi_prior, d_floor
        # D_v: learned (default), fixed at d_fixed (forces embedding variance through the factors), or learned with
        # an inverse-gamma(a, b) prior d_prior that shrinks the view-private residual
        self.d_fixed, self.d_prior = d_fixed, d_prior
        # q(f): exact Gaussian given the view messages (default), or amortized by the partial-VAE PPCA encoder
        # (q(u_v | f, y_v) stays exact in both cases)
        self.encoder, self.enc_kw = encoder, enc_kw
        if encoder == "ppca":
            from .pvae import PartialVAE
            self.enc = PartialVAE(data, k_shared, k_ome, k_tissue, k_view, pool="ppca", ard=False, **(enc_kw or {}))
            for name in ("W", "mu", "B"):  # decoder / prior parameters of the partial VAE are not used
                delattr(self.enc, name)
            self.offsets = np.cumsum([0] + list(data.p))
        if encoder == "hier":
            # hierarchical amortized encoder: exact per-view messages on Lambda_v f, combined within each block into a
            # block-diagonal Gaussian; a shared network per block type adds a residual to its mean and log variance
            ekw = dict(hidden=64, block_emb=8)
            ekw.update({k: v for k, v in (enc_kw or {}).items() if k in ekw})
            names = [b[0] for b in bs.blocks]
            memb = torch.zeros(len(bs.blocks), V)
            for v in range(V):
                for b in bs.view_blocks[v]:
                    memb[names.index(b[0]), v] = 1
            self.register_buffer("memb", memb)
            blk_k = torch.zeros(bs.K, dtype=torch.long)
            pos_k = torch.zeros(bs.K, dtype=torch.long)
            bd = torch.zeros(bs.K, bs.K)
            for i, b in enumerate(bs.blocks):
                blk_k[b[2]:b[2] + b[3]] = i
                pos_k[b[2]:b[2] + b[3]] = torch.arange(b[3])
                bd[b[2]:b[2] + b[3], b[2]:b[2] + b[3]] = 1
            self.register_buffer("blk_k", blk_k)
            self.register_buffer("pos_k", pos_k)
            self.register_buffer("bdmask", bd)
            self.kmax = max(b[3] for b in bs.blocks)
            self.block_type = [b[1] for b in bs.blocks]
            for t in "SOTV":
                self.register_buffer(f"type_idx_{t}", torch.tensor([i for i, bt in enumerate(self.block_type) if bt == t],
                                                                   dtype=torch.long))
            self.block_emb = nn.Parameter(0.1 * torch.randn(len(bs.blocks), ekw["block_emb"]))
            nin = 3 * self.kmax + 1 + d + ekw["block_emb"]
            heads = {}
            for t in "SOTV":
                last = nn.Linear(ekw["hidden"], 2 * self.kmax)
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
                heads[t] = nn.Sequential(nn.Linear(nin, ekw["hidden"]), nn.ReLU(), last)
            self.enc_heads = nn.ModuleDict(heads)
        self.W = nn.ParameterList([nn.Parameter(_pca_init(data.Y[v], data.M[v], q[v]).float()) for v in range(V)])
        if not tied:
            self.R = nn.ParameterList([nn.Parameter(w.detach().clone()) for w in self.W])
        self.mu = nn.ParameterList([nn.Parameter(torch.zeros(p)) for p in data.p])
        self.log_psi = nn.ParameterList([nn.Parameter(torch.zeros(p)) for p in data.p])
        self.L = nn.ParameterList([nn.Parameter(lam_init * torch.randn(q[v], len(bs.cols[v]))) for v in range(V)])
        self.log_d = nn.ParameterList([nn.Parameter(torch.zeros(q[v])) for v in range(V)])
        self.B = nn.Parameter(torch.zeros(bs.K, d))
        if decoder == "mlp":
            self.dec_mlp = nn.ModuleList([nn.Sequential(nn.Linear(q[v], dec_hidden), nn.Tanh(), nn.Linear(dec_hidden, p))
                                          for v, p in enumerate(data.p)])
        self.register_buffer("alpha", torch.ones(bs.K))
        for v in range(V):
            self.register_buffer(f"cols{v}", bs.cols[v])
        # padded layout for batched per-view algebra: q padded to qm, K_v padded to km with dummy column index K
        self.qm, self.km = max(q), max(len(c) for c in bs.cols)
        colpad = torch.full((V, self.km), bs.K, dtype=torch.long)
        qmask = torch.zeros(V, self.qm)
        for v in range(V):
            colpad[v, :len(bs.cols[v])] = bs.cols[v]
            qmask[v, :q[v]] = 1
        self.register_buffer("colpad", colpad)
        self.register_buffer("qmask", qmask)

    def cols(self, v):
        return getattr(self, f"cols{v}")

    def psi(self, v):
        return self.psi_floor + torch.nn.functional.softplus(self.log_psi[v])

    def dvar(self, v):
        if self.d_fixed is not None:
            return torch.full_like(self.log_d[v], self.d_fixed)
        return self.d_floor + torch.exp(self.log_d[v])

    # ------------------------------------------------------------------ inference
    def potentials(self, Y, M):
        """Recognition potentials (P_nv, t_nv) on each view embedding, from observed features only."""
        out = []
        for v in range(len(self.p)):
            R = self.W[v] if self.tied else self.R[v]
            rho = 1.0 / self.psi(v)
            if self.tied:
                rho = rho.detach()
            w = M[v] * rho[None, :]
            P = torch.einsum("pq,np,pr->nqr", R, w, R)
            t = (w * (Y[v] - self.mu[v])) @ R
            out.append((P, t))
        return out

    def _padded(self):
        """Stack Lambda_v (V, qm, km) and D_v^-1 (V, qm) with zero / unit padding."""
        V = len(self.p)
        Lp = torch.zeros(V, self.qm, self.km, device=self.B.device, dtype=self.B.dtype)
        Dinv = torch.ones(V, self.qm, device=self.B.device, dtype=self.B.dtype)
        for v in range(V):
            Lp[v, :self.q[v], :self.L[v].shape[1]] = self.L[v]
            Dinv[v, :self.q[v]] = 1.0 / self.dvar(v)
        return Lp, Dinv

    def view_cache(self, Y, M, N):
        """Per-view quantities: Cholesky of A_nv = P_nv + D_v^-1, A^-1 t, A^-1 D^-1, and the messages (J, h) on Lambda_v f."""
        V, qm = len(self.p), self.qm
        X = self.B
        pots = self.potentials(Y, M)
        P = torch.zeros(V, N, qm, qm, device=X.device, dtype=X.dtype)
        t = torch.zeros(V, N, qm, device=X.device, dtype=X.dtype)
        for v, (Pv, tv) in enumerate(pots):
            P[v, :, :self.q[v], :self.q[v]] = Pv
            t[v, :, :self.q[v]] = tv
        Lp, Dinv = self._padded()
        Dm = torch.diag_embed(Dinv)[:, None]  # (V, 1, qm, qm)
        A = P + Dm  # padded dims: precision 1, no evidence -> decoupled
        LA = torch.linalg.cholesky(A)
        Ainv_t = torch.cholesky_solve(t[..., None], LA)[..., 0]
        Ainv_D = torch.cholesky_solve(Dm.expand(-1, N, -1, -1), LA)
        J = Dm - Dinv[:, None, :, None] * Ainv_D  # zero on padded dims
        h = Dinv[:, None, :] * Ainv_t
        return LA, Ainv_t, Ainv_D, Lp, J, h

    def posterior(self, Y, M, X, Mu=None):
        """q(f) and the per-view cache for q(u | f). Exact Gaussian q(f) (Lf = Cholesky of its precision), or, with
        encoder='ppca', the amortized diagonal Gaussian (Lf = ('diag', log variances)). Mu: mask used for q(u | f, y)
        (default M)."""
        bs = self.bs
        N, K = X.shape[0], bs.K
        if self.encoder == "ppca":
            LA, Ainv_t, Ainv_D, Lp, _, _ = self.view_cache(Y, M if Mu is None else Mu, N)
            rho = torch.cat([1.0 / self.psi(v) for v in range(len(self.p))]).detach()
            mf, logv = self.enc.encode(torch.cat(list(Y), 1), torch.cat(list(M), 1), X, rho=rho, prior=X @ self.B.T)
            return mf, ("diag", logv), (LA, Ainv_t, Ainv_D, Lp)
        LA, Ainv_t, Ainv_D, Lp, J, h = self.view_cache(Y, M, N)
        Prec, hvec = self._f_natural(J, h, Lp, X)
        if self.encoder == "hier":
            cache = (LA, Ainv_t, Ainv_D, Lp) if Mu is None else self.view_cache(Y, Mu, N)[:4]
            mf, logv = self._hier_encode(Prec, hvec, M, X, residual=(self.enc_kw or {}).get("residual", True))
            return mf, ("diag", logv), cache
        Lf = torch.linalg.cholesky(Prec)
        mf = torch.cholesky_solve(hvec[..., None], Lf)[..., 0]
        return mf, Lf, (LA, Ainv_t, Ainv_D, Lp)

    def _hier_encode(self, Prec, hvec, M, X, residual=True):
        """Block-diagonal Gaussian from the view messages, plus a learned residual (zero at initialization)."""
        N, K = hvec.shape
        Lbd = torch.linalg.cholesky(Prec * self.bdmask)
        mean0 = torch.cholesky_solve(hvec[..., None], Lbd)[..., 0]
        eye = torch.eye(K, device=X.device, dtype=X.dtype).expand(N, -1, -1)
        logv0 = torch.log(torch.diagonal(torch.cholesky_solve(eye, Lbd), dim1=1, dim2=2))
        if (self.enc_kw or {}).get("mf", False):  # mean-field: exact means, block-diagonal variances
            mean0 = torch.cholesky_solve(hvec[..., None], torch.linalg.cholesky(Prec))[..., 0]
        if not residual:  # decoupled block-diagonal Gaussian (diagonal variances) only
            return mean0, logv0
        prior = X @ self.B.T
        nblk = self.memb.shape[0]

        def to_blocks(z):  # (N, K) -> (N, nblk, kmax), zero padded
            out = torch.zeros(N, nblk, self.kmax, device=z.device, dtype=z.dtype)
            out[:, self.blk_k, self.pos_k] = z
            return out

        vobs = torch.stack([(m.sum(1) > 0).float() for m in M], 1)  # (N, V)
        nb = torch.einsum("bv,nv->nb", self.memb, vobs)
        inp = torch.cat([to_blocks(mean0), to_blocks(logv0), to_blocks(prior), torch.log1p(nb)[..., None],
                         X[:, None, :].expand(-1, nblk, -1), self.block_emb[None].expand(N, -1, -1)], -1)
        out = torch.zeros(N, nblk, 2 * self.kmax, device=X.device, dtype=X.dtype)
        for t in "SOTV":
            idx = getattr(self, f"type_idx_{t}")
            if len(idx):
                out = out.index_copy(1, idx, self.enc_heads[t](inp[:, idx]))
        dm = out[:, self.blk_k, self.pos_k]
        dl = out[:, self.blk_k, self.kmax + self.pos_k]
        return mean0 + dm, (logv0 + dl).clamp(-12, 5)

    def _f_natural(self, J, h, Lp, X):
        """Precision (N, K, K) and natural parameter (N, K) of the exact q(f) from the view messages."""
        N, K = X.shape[0], self.bs.K
        LJL = torch.einsum("vqk,vnqr,vrl->vnkl", Lp, J, Lp)  # (V, N, km, km)
        hL = torch.einsum("vnq,vqk->vnk", h, Lp)
        Prec = torch.zeros(N, K + 1, K + 1, device=X.device, dtype=X.dtype)
        ci = self.colpad[:, :, None].expand(-1, -1, self.km)
        cj = self.colpad[:, None, :].expand(-1, self.km, -1)
        flat = (ci * (K + 1) + cj).reshape(-1)  # (V*km*km)
        Prec.view(N, -1).index_add_(1, flat, LJL.permute(1, 0, 2, 3).reshape(N, -1))
        hv = torch.zeros(N, K + 1, device=X.device, dtype=X.dtype).index_add_(1, self.colpad.reshape(-1), hL.permute(1, 0, 2).reshape(N, -1))
        Prec = Prec[:, :K, :K] + torch.eye(K, device=X.device, dtype=X.dtype)
        hvec = X @ self.B.T + hv[:, :K]
        return Prec, hvec

    def _u_given_f(self, f, cache, noise=True):
        LA, Ainv_t, Ainv_D, Lp = cache
        N = f.shape[0]
        fpad = torch.cat([f, torch.zeros(N, 1, device=f.device, dtype=f.dtype)], 1)
        fv = fpad[:, self.colpad]  # (N, V, km)
        Lf_ = torch.einsum("vqk,nvk->vnq", Lp, fv)
        mean_u = Ainv_t + (Ainv_D @ Lf_[..., None])[..., 0]  # (V, N, qm)
        if noise:
            e = torch.randn_like(mean_u)
            mean_u = mean_u + torch.linalg.solve_triangular(LA.transpose(-1, -2), e[..., None], upper=True)[..., 0]
        return mean_u, Lf_

    def sample(self, mf, Lf, cache):
        """Reparameterized f ~ q(f), u ~ q(u | f) (u returned padded, (V, N, qm))."""
        eps = torch.randn_like(mf)
        if isinstance(Lf, tuple):
            f = mf + torch.exp(0.5 * Lf[1]) * eps
        else:
            f = mf + torch.linalg.solve_triangular(Lf.transpose(1, 2), eps[..., None], upper=True)[..., 0]
        u, Lf_ = self._u_given_f(f, cache)
        return f, u, Lf_

    def decode(self, us):
        """us: padded tensor (V, N, qm) or list of (N, q_v)."""
        out = []
        for v in range(len(self.p)):
            u = us[v][:, :self.q[v]]
            y = self.mu[v] + u @ self.W[v].T
            if self.decoder_type == "mlp":
                y = y + self.dec_mlp[v](u)
            out.append(y)
        return out

    # ------------------------------------------------------------------ objective
    def elbo(self, Y, M, X, Min=None, Mu=None):
        """Negative ELBO (plus priors). Min: encoder-input mask (defaults to M), for input dropout; Mu: mask for
        q(u | f, y) with the amortized encoder (defaults to Min)."""
        Min = M if Min is None else Min
        mf, Lf, cache = self.posterior(Y, Min, X, Mu)
        f, us, Lf_ = self.sample(mf, Lf, cache)
        yh = self.decode(us)
        N = X.shape[0]
        rec = 0.0
        for v in range(len(self.p)):
            psi = self.psi(v)
            rec = rec + 0.5 * (M[v] * ((Y[v] - yh[v]) ** 2 / psi + torch.log(2 * math.pi * psi))).sum()
        # log p(u | f) and log p(f) at the samples, entropies analytic (padded dims masked out)
        LA = cache[0]
        _, Dinv = self._padded()
        qmask = self.qmask[:, None, :]
        r = (us - Lf_) * qmask
        lpu = -0.5 * (r ** 2 * Dinv[:, None, :]).sum() + 0.5 * N * (torch.log(Dinv) * self.qmask).sum() \
            - 0.5 * N * self.qmask.sum() * math.log(2 * math.pi)
        ent = -(torch.log(torch.diagonal(LA, dim1=-2, dim2=-1)) * qmask).sum() \
            + 0.5 * N * self.qmask.sum() * (1 + math.log(2 * math.pi))
        prior_mean = X @ self.B.T
        K = f.shape[1]
        lpf = -0.5 * ((f - prior_mean) ** 2).sum() - 0.5 * N * K * math.log(2 * math.pi)
        if isinstance(Lf, tuple):
            ent = ent + 0.5 * Lf[1].sum() + 0.5 * N * K * (1 + math.log(2 * math.pi))
        else:
            ent = ent + (-torch.log(torch.diagonal(Lf, dim1=1, dim2=2)).sum() + 0.5 * N * K * (1 + math.log(2 * math.pi)))
        kl_like = -(lpu + lpf + ent)
        reg = 0.5 * self.b_prior * (self.B[:, 1:] ** 2).sum()
        for v in range(len(self.p)):
            reg = reg + 0.5 * (self.L[v] ** 2 * self.alpha[self.cols(v)][None, :]).sum()
            reg = reg + 0.5 * self.w_prior * (self.W[v] ** 2).sum()
            a, b = self.psi_prior  # inverse-gamma prior on noise variances
            psi = self.psi(v)
            reg = reg + ((a + 1) * torch.log(psi) + b / psi).sum()
            if self.d_prior is not None and self.d_fixed is None:
                a, b = self.d_prior
                dv = self.dvar(v)
                reg = reg + ((a + 1) * torch.log(dv) + b / dv).sum()
        return rec + kl_like + reg, rec, kl_like

    @torch.no_grad()
    def update_alpha(self, a0=1e-3, b0=1e-3):
        """Block-pooled ARD precisions; each view contributes q_v (not p_v) loadings per factor."""
        num = torch.zeros(self.bs.K, device=self.alpha.device)
        den = torch.zeros(self.bs.K, device=self.alpha.device)
        for v in range(len(self.p)):
            c = self.cols(v)
            num[c] += self.q[v]
            den[c] += (self.L[v] ** 2).sum(0)
        self.alpha.copy_(((num + 2 * a0) / (den + 2 * b0)).clamp(max=1e6))


def fit_hvae(data, q, n_steps=3000, lr=5e-3, view_drop=0.0, elem_drop=0.0, u_mask="input", device="cuda", seed=0,
             ard_every=50, ard_start=0, ard=True, verbose=False, callback=None, **kw):
    """u_mask='input': q(u | f, y) uses the dropout-masked data (a dropped view is reconstructed from f only);
    'full': it uses all observed data of the view (dropout only affects the amortized q(f))."""
    torch.manual_seed(seed)
    d = data.to(device)
    model = HierarchicalTMCFA(d, q, **kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    hist = []
    for step in range(n_steps):
        Min = d.M
        if view_drop > 0 or elem_drop > 0:
            keep = (torch.rand(d.N, d.V, device=device) > view_drop).float()
            Min = [m * keep[:, v:v + 1] * (torch.rand_like(m) > elem_drop).float() for v, m in enumerate(d.M)]
        loss, rec, kl = model.elbo(d.Y, d.M, d.X, Min, Mu=d.M if u_mask == "full" else None)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if ard and step > ard_start and step % ard_every == 0:
            model.update_alpha()
        if callback is not None:
            callback(step, model)
        hist.append(loss.item())
        if verbose and step % 200 == 0:
            print(step, round(loss.item(), 1), round(rec.item(), 1), round(kl.item(), 1), flush=True)
    model.history = hist
    model.eval()
    return HVAEWrapper(model, device)


class HVAEWrapper:
    """Prediction / interpretation interface shared with TMCFA and the partial VAE."""

    def __init__(self, model, device):
        self.model, self.device, self.bs = model, device, model.bs

    @torch.no_grad()
    def posterior_means(self, data):
        d = data.to(self.device)
        m = self.model
        mf, Lf, cache = m.posterior(d.Y, d.M, d.X)
        mu_u, _ = m._u_given_f(mf, cache, noise=False)
        return mf, mu_u

    @torch.no_grad()
    def transform(self, data):
        return self.posterior_means(data)[0]

    @torch.no_grad()
    def predict(self, data, blocks=None):
        """Posterior-mean reconstruction of every view (u at its posterior mean; nonlinear decoder plug-in)."""
        mf, mu_u = self.posterior_means(data)
        if blocks is None:
            return self.model.decode(mu_u)
        return self.block_components(data, types=blocks, summed=True)

    @torch.no_grad()
    def feature_loadings(self, v):
        """Feature-level loadings of view v on its latent factors, W_v Lambda_v (p_v x K_v)."""
        return self.model.W[v] @ self.model.L[v]

    @torch.no_grad()
    def block_components(self, data, types="SOTV", summed=False):
        mf, _ = self.posterior_means(data)
        comps = {t: [] for t in types}
        for v in range(len(self.model.p)):
            c = self.bs.cols[v].to(self.device)
            Fl = self.feature_loadings(v)
            for t in types:
                acc = torch.zeros(mf.shape[0], self.model.p[v], device=self.device)
                for name, pos in self.bs.view_block_pos[v].items():
                    if self.bs.block_type_of(name) == t:
                        pos = pos.to(self.device)
                        acc += mf[:, c[pos]] @ Fl[:, pos].T
                comps[t].append(acc)
        if summed:
            return [sum(comps[t][v] for t in types) for v in range(len(self.model.p))]
        return comps

    @torch.no_grad()
    def effects(self, coef_idx):
        return [self.feature_loadings(v) @ self.model.B[self.bs.cols[v].to(self.device)][:, coef_idx]
                for v in range(len(self.model.p))]

    @torch.no_grad()
    def block_effects(self, coef_idx):
        res = {t: [] for t in "SOTV"}
        for v in range(len(self.model.p)):
            c = self.bs.cols[v].to(self.device)
            Fl = self.feature_loadings(v)
            for t in "SOTV":
                e = torch.zeros(self.model.p[v], len(coef_idx), device=self.device)
                for name, pos in self.bs.view_block_pos[v].items():
                    if self.bs.block_type_of(name) == t:
                        pos = pos.to(self.device)
                        e += Fl[:, pos] @ self.model.B[c[pos]][:, coef_idx]
                res[t].append(e)
        return res

    @torch.no_grad()
    def group_effects(self, covariate_names):
        """Sex-specific training effects (p_v x 8) by decoding the prior mean of u for each sex x group."""
        import pandas as pd

        from .data import design_matrix
        groups = ["control", "1w", "2w", "4w", "8w"]
        rats = pd.DataFrame([(s, g) for s in ["female", "male"] for g in groups], columns=["sex", "group"])
        Xd = torch.tensor(design_matrix(rats, interaction="male:1w" in covariate_names)[covariate_names].values,
                          dtype=torch.float32, device=self.device)
        f = Xd @ self.model.B.T
        us = [f[:, self.model.cols(v)] @ self.model.L[v].T for v in range(len(self.model.p))]
        y = self.model.decode(us)
        return [torch.cat([yv[1:5] - yv[0:1], yv[6:10] - yv[5:6]], 0).T for yv in y]

    @torch.no_grad()
    def variance_explained(self, data):
        import pandas as pd
        d = data.to(self.device)
        comps = self.block_components(d)
        rows = []
        for v in range(d.V):
            tot = ((d.Y[v] - self.model.mu[v]) ** 2 * d.M[v]).sum().item()
            row = {"view": d.view_names[v] if d.view_names else v, "ome": d.ome[v], "tissue": d.tissue[v]}
            for t in "SOTV":
                row[t] = ((comps[t][v] ** 2) * d.M[v]).sum().item() / max(tot, 1e-12)
            rows.append(row)
        return pd.DataFrame(rows)
