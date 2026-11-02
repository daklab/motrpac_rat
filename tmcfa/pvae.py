"""Partial VAE (Ma et al. 2019, EDDI) adapted to tensor-structured multi-view data.

Encoder: each observed element (feature i of view v) is embedded as s_i = [y_i, e_i] with a learned feature
embedding e_i, passed through a shared network h, and pooled (mean) within each view (point-net / PNP encoder,
which handles arbitrary missing features). View summaries are then summed over the views that share each latent
block, so that the shared block pools all observed views, an ome block pools the observed views of that ome, a
tissue block pools that tissue, and a view block uses only its view. A block-type specific network with a learned
block embedding maps the pooled summary (and covariates) to a Gaussian q(f_b | y_obs).

Decoder: identical to tMCFA, y_v = mu_v + Lambda_v f[blocks(v)] + eps, eps ~ N(0, Psi_v), with
prior f ~ N(B chi, I) and block-pooled ARD priors on the loadings (closed-form alpha updates).
Training maximizes the ELBO with additional random view/element dropout of the encoder input (as in the partial VAE).
"""
import math

import numpy as np
import torch
import torch.nn as nn

from .blocks import BlockStructure


class PartialVAE(nn.Module):
    def __init__(self, data, k_shared=10, k_ome=5, k_tissue=5, k_view=3, d_emb=16, hidden=64, block_emb=8,
                 ard=True, decoder="linear", dec_hidden=64, pool="mean", n_heads=4,
                 ppca_lambda=1.0, frame_gamma=0.01, ppca_dim=16, ppca_iters=None):
        super().__init__()
        self.bs = bs = BlockStructure(data.ome, data.tissue, k_shared, k_ome, k_tissue, k_view)
        self.p = data.p
        V, P, d = data.V, sum(data.p), data.X.shape[1]
        self.register_buffer("view_of", torch.cat([torch.full((p,), v, dtype=torch.long) for v, p in enumerate(data.p)]))
        self.emb = nn.Parameter(0.1 * torch.randn(P, d_emb))
        self.h = nn.Sequential(nn.Linear(d_emb + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.pool = pool
        if pool == "ppca":
            self.ppca_b = nn.Linear(d_emb, ppca_dim, bias=False)  # b_i = phi_b(e_i)
            self.ppca_out = nn.Linear(ppca_dim, hidden)
            self.ppca_lambda, self.frame_gamma, self.ppca_iters = ppca_lambda, frame_gamma, ppca_iters
        if pool == "attention":
            assert hidden % n_heads == 0
            self.n_heads = n_heads
            self.att_score = nn.Linear(hidden, n_heads)  # within-view: per-head scores (learned query)
            self.att_value = nn.Linear(hidden, hidden)
            dk = hidden // n_heads
            self.blk_query = nn.Linear(block_emb, n_heads * dk)  # across views: block embedding as query
            self.blk_key = nn.Linear(hidden, n_heads * dk)
            self.blk_value = nn.Linear(hidden, hidden)
        # view -> block membership matrix (n_blocks x V)
        self.block_names = [b[0] for b in bs.blocks]
        memb = torch.zeros(len(bs.blocks), V)
        for v in range(V):
            for b in bs.view_blocks[v]:
                memb[self.block_names.index(b[0])][v] = 1
        self.register_buffer("memb", memb)
        self.block_emb = nn.Parameter(0.1 * torch.randn(len(bs.blocks), block_emb))
        kmax = max(b[3] for b in bs.blocks)
        self.kmax = kmax
        self.heads = nn.ModuleDict({t: nn.Sequential(nn.Linear(hidden + 1 + d + block_emb, hidden), nn.ReLU(),
                                                     nn.Linear(hidden, 2 * kmax)) for t in "SOTV"})
        self.block_type = [b[1] for b in bs.blocks]
        self.block_size = [b[3] for b in bs.blocks]
        self.block_start = [b[2] for b in bs.blocks]
        for t in "SOTV":
            self.register_buffer(f"type_idx_{t}", torch.tensor([i for i, bt in enumerate(self.block_type) if bt == t], dtype=torch.long))
        # decoder
        self.decoder_type = decoder
        Wmask = torch.zeros(P, bs.K)
        off = np.cumsum([0] + list(data.p))
        for v in range(V):
            Wmask[off[v]:off[v + 1], bs.cols[v]] = 1
        self.register_buffer("Wmask", Wmask)
        self.offsets = off
        self.W = nn.Parameter(0.1 * torch.randn(P, bs.K))
        self.mu = nn.Parameter(torch.zeros(P))
        self.log_psi = nn.Parameter(torch.zeros(P))
        # latent k -> (block index, position within block)
        blk_k = torch.zeros(bs.K, dtype=torch.long)
        pos_k = torch.zeros(bs.K, dtype=torch.long)
        for i, b in enumerate(bs.blocks):
            blk_k[b[2]:b[2] + b[3]] = i
            pos_k[b[2]:b[2] + b[3]] = torch.arange(b[3])
        self.register_buffer("blk_k", blk_k)
        self.register_buffer("pos_k", pos_k)
        if decoder == "mlp":  # nonlinear residual decoder on top of the linear one
            self.dec_mlp = nn.ModuleList([nn.Sequential(nn.Linear(len(bs.cols[v]), dec_hidden), nn.Tanh(),
                                                        nn.Linear(dec_hidden, p)) for v, p in enumerate(data.p)])
        self.B = nn.Parameter(torch.zeros(bs.K, d))
        self.ard = ard
        self.register_buffer("alpha", torch.ones(bs.K))
        for v in range(V):
            self.register_buffer(f"cols{v}", bs.cols[v])
            self.register_buffer(f"vblk{v}", torch.tensor([self.block_names.index(bb[0]) for bb in bs.view_blocks[v]], dtype=torch.long))
        if pool == "ppca":
            self._setup_buckets(data.p, n_buckets=6)

    def _setup_buckets(self, p, n_buckets=6):
        """Group views of similar size; pad features within a bucket (dummy feature index P) and block slots to 4
        (dummy block index n_blocks), so the PCG matvec runs as a few batched contractions per bucket."""
        V, P, nblk = len(p), int(sum(p)), len(self.block_names)
        order = np.argsort(p)
        groups = np.array_split(order, min(n_buckets, V))
        self.n_buckets = 0
        for gi, g in enumerate(groups):
            if len(g) == 0:
                continue
            pmax = max(p[v] for v in g)
            fidx = torch.full((len(g), pmax), P, dtype=torch.long)
            bidx = torch.full((len(g), 4), nblk, dtype=torch.long)
            for j, v in enumerate(g):
                fidx[j, :p[v]] = torch.arange(self.offsets[v], self.offsets[v + 1])
                vb = self.view_blocks_idx[v]
                bidx[j, :len(vb)] = vb
            self.register_buffer(f"bk_f{self.n_buckets}", fidx)
            self.register_buffer(f"bk_b{self.n_buckets}", bidx)
            self.n_buckets += 1

    @property
    def view_blocks_idx(self):
        return [getattr(self, f"vblk{v}") for v in range(len(self.p))]

    @property
    def type_idx(self):
        return {t: getattr(self, f"type_idx_{t}") for t in "SOTV"}

    @property
    def L(self):
        Wm = self.W * self.Wmask
        return [Wm[self.offsets[v]:self.offsets[v + 1], getattr(self, f"cols{v}")] for v in range(len(self.p))]

    # -------------------------------------------------------------- encoder
    def _ppca_pool(self, Ycat, Mcat):
        """PPCA-inspired missingness-aware aggregation: posterior mean of a local latent state per block,
        h_nb = P_nb^-1 t_nb, P_nb = lambda I + sum_{observed i in views of b} rho_i b_i b_i^T, t_nb = sum rho_i b_i y_i.
        ppca_iters=None: exact solve; k >= 0: k steps of diagonally preconditioned conjugate gradient (matrix-free),
        initialized at the diagonal solve D^-1 t (k=0 is the diagonal approximation)."""
        N = Ycat.shape[0]
        V = len(self.p)
        off = self.offsets
        b = self.ppca_b(self.emb)  # (P, d)
        d = b.shape[1]
        lam = self.ppca_lambda
        rho = torch.exp(-self.log_psi.detach())  # feature precisions from the decoder noise model
        w = Mcat * rho[None, :]
        sl = [slice(off[v], off[v + 1]) for v in range(V)]
        tv = torch.stack([(w * Ycat)[:, s_] @ b[s_] for s_ in sl], 1)  # (N, V, d)
        tb = torch.einsum("bv,nvd->nbd", self.memb, tv)
        if self.ppca_iters is None:
            outer = (b[:, :, None] * b[:, None, :]).reshape(-1, d * d)
            Pv = torch.stack([w[:, s_] @ outer[s_] for s_ in sl], 1).view(N, V, d, d)
            Pb = torch.einsum("bv,nvde->nbde", self.memb, Pv) + lam * torch.eye(d, device=Ycat.device)
            return self.ppca_out(torch.linalg.solve(Pb, tb[..., None])[..., 0])
        Dv = torch.stack([w[:, s_] @ (b[s_] ** 2) for s_ in sl], 1)
        Db = torch.einsum("bv,nvd->nbd", self.memb, Dv) + lam  # diagonal preconditioner

        nblk = len(self.block_names)
        bpad = torch.cat([b, torch.zeros(1, d, device=b.device, dtype=b.dtype)], 0)
        wpad = torch.cat([w, torch.zeros(N, 1, device=w.device, dtype=w.dtype)], 1)
        buckets = [(getattr(self, f"bk_f{k}"), getattr(self, f"bk_b{k}")) for k in range(self.n_buckets)]
        Bb = [bpad[fi] for fi, _ in buckets]  # (V_b, pmax, d)
        Wb = [wpad[:, fi] for fi, _ in buckets]  # (N, V_b, pmax)

        def matvec(x):  # x: (N, nb, d) -> P_nb x_nb, matrix-free, batched over views within size buckets
            xpad = torch.cat([x, torch.zeros(N, 1, d, device=x.device, dtype=x.dtype)], 1)
            out = torch.zeros_like(xpad)
            for (fi, bi), B_, W_ in zip(buckets, Bb, Wb):
                xb = xpad[:, bi]  # (N, V_b, 4, d)
                z = torch.einsum("nvkd,vpd->nvkp", xb, B_) * W_[:, :, None, :]
                out = out.index_add(1, bi.reshape(-1), torch.einsum("nvkp,vpd->nvkd", z, B_).reshape(N, -1, d))
            return lam * x + out[:, :nblk]

        x = tb / Db
        r = tb - matvec(x)
        zr = r / Db
        pdir = zr
        rz = (r * zr).sum(-1, keepdim=True)
        for _ in range(self.ppca_iters):
            Ap = matvec(pdir)
            alpha = rz / (pdir * Ap).sum(-1, keepdim=True).clamp(min=1e-12)
            x = x + alpha * pdir
            r = r - alpha * Ap
            zr = r / Db
            rz_new = (r * zr).sum(-1, keepdim=True)
            pdir = zr + (rz_new / rz.clamp(min=1e-12)) * pdir
            rz = rz_new
        return self.ppca_out(x)

    def frame_penalty(self):
        if self.pool != "ppca" or self.frame_gamma == 0:
            return 0.0
        b = self.ppca_b(self.emb)
        G, d = b.shape
        return self.frame_gamma * ((b.T @ b / G - torch.eye(d, device=b.device) / d) ** 2).sum()

    def encode(self, Ycat, Mcat, X):
        N, P = Ycat.shape
        V = len(self.p)
        cnt = torch.zeros(N, V, device=Ycat.device).index_add_(1, self.view_of, Mcat)
        vobs = (cnt > 0).float()
        nb = torch.einsum("bv,nv->nb", self.memb, vobs)
        if self.pool == "ppca":
            cb = self._ppca_pool(Ycat, Mcat)
        else:
            s = torch.cat([Ycat[:, :, None], self.emb[None].expand(N, -1, -1)], -1)
            hs = self.h(s) * Mcat[:, :, None]  # (N, P, H)
            H = hs.shape[-1]
        if self.pool == "attention":
            cv, cb = self._attention_pool(hs, Mcat, vobs)
        elif self.pool == "mean":
            sums = torch.zeros(N, V, H, device=Ycat.device).index_add_(1, self.view_of, hs)
            cv = sums / cnt.clamp(min=1)[:, :, None]
            cb = torch.einsum("bv,nvh->nbh", self.memb, cv)  # (N, nblocks, H)
            cb = cb / nb.clamp(min=1)[:, :, None]
        nbs = torch.log1p(nb)[:, :, None]
        nblk = len(self.block_names)
        inp = torch.cat([cb, nbs, X[:, None, :].expand(-1, nblk, -1), self.block_emb[None].expand(N, -1, -1)], -1)
        out = torch.zeros(N, nblk, 2 * self.kmax, device=Ycat.device)
        for t in "SOTV":
            idx = self.type_idx[t]
            if len(idx):
                out = out.index_copy(1, idx, self.heads[t](inp[:, idx]))
        mean = out[:, self.blk_k, self.pos_k]
        logv = out[:, self.blk_k, self.kmax + self.pos_k].clamp(-10, 5)
        # posterior = prior when no view of the block is observed
        prior = X @ self.B.T
        blk_obs = (nb[:, self.blk_k] > 0).float()
        mean = blk_obs * mean + (1 - blk_obs) * prior
        logv = blk_obs * logv
        return mean, logv

    def _attention_pool(self, hs, Mcat, vobs):
        """Multi-head attention pooling: over observed elements within each view (learned per-head query),
        then over observed views sharing each block (block embedding as query)."""
        N, P, H = hs.shape
        V, nh = len(self.p), self.n_heads
        dk = H // nh
        sc = self.att_score(hs).masked_fill(Mcat[:, :, None] == 0, -1e9)  # (N, P, nh)
        idx = self.view_of[None, :, None].expand(N, P, nh)
        mx = torch.full((N, V, nh), -1e9, device=hs.device).scatter_reduce(1, idx, sc, "amax", include_self=True)
        e = torch.exp(sc - mx.gather(1, idx)) * Mcat[:, :, None]
        den = torch.zeros(N, V, nh, device=hs.device).index_add_(1, self.view_of, e)
        w = e / den.gather(1, idx).clamp(min=1e-12)  # (N, P, nh)
        val = self.att_value(hs).view(N, P, nh, dk) * w[..., None]
        cv = torch.zeros(N, V, nh, dk, device=hs.device).index_add_(1, self.view_of, val).view(N, V, H)
        # across views within each block
        q = self.blk_query(self.block_emb).view(-1, nh, dk)  # (nb, nh, dk)
        k = self.blk_key(cv).view(N, V, nh, dk)
        logits = torch.einsum("bhd,nvhd->nbvh", q, k) / math.sqrt(dk)
        allowed = (self.memb[None, :, :] * vobs[:, None, :])[..., None] > 0  # (N, nb, V, 1)
        logits = logits.masked_fill(~allowed, -1e9)
        a = torch.softmax(logits, dim=2) * allowed
        vv = self.blk_value(cv).view(N, V, nh, dk)
        cb = torch.einsum("nbvh,nvhd->nbhd", a, vv).reshape(N, -1, H)
        return cv, cb

    def decode_cat(self, f):
        y = self.mu + f @ (self.W * self.Wmask).T
        if self.decoder_type == "mlp":
            y = y + torch.cat([self.dec_mlp[v](f[:, getattr(self, f"cols{v}")]) for v in range(len(self.p))], 1)
        return y

    def decode(self, f):
        y = self.decode_cat(f)
        return [y[:, self.offsets[v]:self.offsets[v + 1]] for v in range(len(self.p))]

    def elbo(self, Ycat, Mcat, X, Ycat_in, Mcat_in, n_samples=1):
        mean, logv = self.encode(Ycat_in, Mcat_in, X)
        prior = X @ self.B.T
        kl = 0.5 * ((logv.exp() + (mean - prior) ** 2) - 1 - logv).sum()
        rec = 0.0
        lp = self.log_psi
        for _ in range(n_samples):
            f = mean + torch.randn_like(mean) * (0.5 * logv).exp()
            yh = self.decode_cat(f)
            rec = rec + 0.5 * (Mcat * ((Ycat - yh) ** 2 * torch.exp(-lp) + lp + math.log(2 * math.pi))).sum()
        rec = rec / n_samples
        reg = 0.5 * ((self.W * self.Wmask) ** 2 * self.alpha[None, :]).sum() + self.frame_penalty()
        return rec + kl + reg, rec, kl

    @torch.no_grad()
    def update_alpha(self, a0=1e-3, b0=1e-3):
        num = self.Wmask.sum(0)
        den = ((self.W * self.Wmask) ** 2).sum(0)
        self.alpha.copy_(((num + 2 * a0) / (den + 2 * b0)).clamp(max=1e6))


def fit_pvae(data, n_steps=3000, lr=5e-3, view_drop=0.2, elem_drop=0.2, device="cuda", seed=0, verbose=False,
             ard_every=50, **kw):
    torch.manual_seed(seed)
    d = data.to(device)
    model = PartialVAE(d, **kw).to(device)
    # initialize B to zero, loadings small; optimizer
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    Ycat, Mcat = d.concat()
    view_of = model.view_of
    hist = []
    for step in range(n_steps):
        # partial-VAE style artificial missingness on the encoder input
        keep_view = (torch.rand(d.N, d.V, device=device) > view_drop).float()
        keep = keep_view[:, view_of] * (torch.rand_like(Mcat) > elem_drop).float()
        Min = Mcat * keep
        loss, rec, kl = model.elbo(Ycat, Mcat, d.X, Ycat * Min, Min)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if model.ard and step > 0 and step % ard_every == 0:
            model.update_alpha()
        hist.append(loss.item())
        if verbose and step % 200 == 0:
            print(step, loss.item(), rec.item(), kl.item(), flush=True)
    model.history = hist
    model.eval()
    return PVAEWrapper(model, device)


class PVAEWrapper:
    """Common prediction interface (matching TMCFA)."""

    def __init__(self, model, device):
        self.model, self.device = model, device
        self.bs = model.bs

    @torch.no_grad()
    def transform(self, data):
        d = data.to(self.device)
        Ycat, Mcat = d.concat()
        return self.model.encode(Ycat, Mcat, d.X)[0]

    @torch.no_grad()
    def predict(self, data, blocks=None):
        f = self.transform(data)
        if blocks is None:
            return self.model.decode(f)
        return self.block_components(data, f=f, types=blocks, summed=True)

    @torch.no_grad()
    def block_components(self, data, f=None, types="SOTV", summed=False):
        if f is None:
            f = self.transform(data)
        comps = {t: [] for t in types}
        Ls = self.model.L
        for v in range(len(self.model.p)):
            c = self.bs.cols[v].to(self.device)
            for t in types:
                acc = torch.zeros(f.shape[0], self.model.p[v], device=self.device)
                for name, pos in self.bs.view_block_pos[v].items():
                    if self.bs.block_type_of(name) == t:
                        pos = pos.to(self.device)
                        acc += f[:, c[pos]] @ Ls[v][:, pos].T
                comps[t].append(acc)
        if summed:
            return [sum(comps[t][v] for t in types) for v in range(len(self.model.p))]
        return comps

    @torch.no_grad()
    def group_effects(self, covariate_names):
        """Sex-specific training effects (p_v x 8: female 1w..8w, male 1w..8w) computed by decoding the prior mean
        B chi of each sex x group and differencing against sex-matched controls. Equals Lambda B C for a linear decoder."""
        import pandas as pd
        from .data import design_matrix
        groups = ["control", "1w", "2w", "4w", "8w"]
        rats = pd.DataFrame([(s, g) for s in ["female", "male"] for g in groups], columns=["sex", "group"])
        Xd = design_matrix(rats, interaction="male:1w" in covariate_names)[covariate_names]
        Xd = torch.tensor(Xd.values, dtype=torch.float32, device=self.device)
        y = self.model.decode(Xd @ self.model.B.T)
        out = []
        for yv in y:
            f = yv[1:5] - yv[0:1]
            m = yv[6:10] - yv[5:6]
            out.append(torch.cat([f, m], 0).T)
        return out

    @torch.no_grad()
    def effects(self, coef_idx):
        out = []
        Ls = self.model.L
        for v in range(len(self.model.p)):
            c = self.bs.cols[v].to(self.device)
            out.append(Ls[v] @ self.model.B[c][:, coef_idx])
        return out

    @torch.no_grad()
    def variance_explained(self, data):
        import pandas as pd
        d = data.to(self.device)
        comps = self.block_components(d)
        rows = []
        for v in range(d.V):
            mu_v = self.model.mu[self.model.offsets[v]:self.model.offsets[v + 1]]
            tot = ((d.Y[v] - mu_v) ** 2 * d.M[v]).sum().item()
            row = {"view": d.view_names[v] if d.view_names else v, "ome": d.ome[v], "tissue": d.tissue[v]}
            for t in "SOTV":
                row[t] = ((comps[t][v] ** 2) * d.M[v]).sum().item() / max(tot, 1e-12)
            rows.append(row)
        return pd.DataFrame(rows)
