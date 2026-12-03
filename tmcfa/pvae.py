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

Count views (data.extra["dm"], LeafCutter intron clusters): the decoder output eta = mu + Lambda f is a vector of
intron logits, and the junction counts y_nc of cluster c follow a Dirichlet-multinomial with alpha_nj =
kappa_c softmax_c(eta_n)_j (one concentration kappa_c per cluster). The encoder input of these views is still the
standardized intron usage ratio; predictions are the expected ratios softmax_c(eta), standardized in the same way.

Depth-aware precision (data.extra["depth"], either likelihood): the encoder precision of a count-derived entry is
rho_ni = rho_i n_nc / (n_nc + c), with n_nc the reads of the entry's cluster c in sample n and a learned c > 0, so
ratios from few reads contribute less to the pooled posterior.

Options for heterogeneous views: ard="view" gives each view its own ARD precision per latent column (alpha_vk instead
of one alpha_k shared by all views loading on k), so the loadings of a weak view on a shared or tissue factor can be
shrunk without shrinking those of the other views. pool_temper=True multiplies the PPCA pooling weights of view v by
a learned tau_v > 0 (initialized at 1). pool="ppca+mean" adds the PPCA and mean-pool summaries of each block.

lik="laplace": continuous features follow a Laplace with location y_hat and per-feature scale b_i (log_psi = log b_i)
instead of a Gaussian; PPCA pooling uses the matching precision 1 / (2 b_i^2), so the encoder is unchanged.
lik="t": Student-t with per-feature scale s_i (log_psi = log s_i) and per-view degrees of freedom nu_v > 2 (learned,
initialized at 4); PPCA pooling uses the precision (nu_v - 2) / (nu_v s_i^2).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint

from .blocks import BlockStructure


class PartialVAE(nn.Module):
    def __init__(self, data, k_shared=10, k_ome=5, k_tissue=5, k_view=3, d_emb=16, hidden=64, block_emb=8,
                 ard=True, decoder="linear", dec_hidden=64, pool="mean", n_heads=4,
                 ppca_lambda=1.0, frame_gamma=0.01, ppca_dim=16, ppca_iters=None, b_prior=0.0, dm_kappa_init=30.0,
                 depth_c_init=10.0, pool_temper=False, lik="gaussian"):
        super().__init__()
        assert lik in ("gaussian", "laplace", "t")
        self.lik = lik  # continuous features: Gaussian (log_psi = log variance) or Laplace (log_psi = log scale)
        self.b_prior = b_prior  # precision of a N(0, 1 / b_prior) prior on B (non-intercept columns); 0 = flat
        self.bs = bs = BlockStructure(data.ome, data.tissue, k_shared, k_ome, k_tissue, k_view)
        self.p = data.p
        V, P, d = data.V, sum(data.p), data.X.shape[1]
        self.register_buffer("view_of", torch.cat([torch.full((p,), v, dtype=torch.long) for v, p in enumerate(data.p)]))
        self.emb = nn.Parameter(0.1 * torch.randn(P, d_emb))
        self.h = nn.Sequential(nn.Linear(d_emb + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.pool = pool
        if pool in ("ppca", "ppca+mean"):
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
        self.register_buffer("is_vblk", torch.tensor([b[1] == "V" for b in bs.blocks], dtype=torch.float32))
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
        # packed loadings: row i holds feature i's loadings on the (<= kc) latent columns of its view,
        # avoiding a dense P x K matrix (mostly structural zeros)
        off = np.cumsum([0] + list(data.p))
        self.offsets = off
        kc = max(len(c) for c in bs.cols)
        self.kc = kc
        self.W = nn.Parameter(0.1 * torch.randn(P, kc))  # padded entries are unused (sliced out in L)
        self.mu = nn.Parameter(torch.zeros(P))
        self.log_psi = nn.Parameter(torch.zeros(P))
        if lik == "t":  # Student-t degrees of freedom per view, nu_v = 2 + exp(log_nu2), initialized at 4
            self.log_nu2 = nn.Parameter(torch.full((V,), math.log(2.0)))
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
        if pool in ("ppca", "mean", "ppca+mean"):
            self._setup_chunks(data.p)
        self.pool_temper = pool_temper
        if pool_temper:
            assert pool in ("ppca", "ppca+mean")
            self.log_tau = nn.Parameter(torch.zeros(V))
        if ard == "view":
            self.register_buffer("alpha_v", torch.ones(V, bs.K))
        self._setup_dm(data.extra.get("dm") if data.extra else None, dm_kappa_init)
        self._setup_depth(data.extra.get("depth") if data.extra else None, depth_c_init)

    def _setup_depth(self, depth, c_init=10.0):
        """Read depth of count-derived entries (data.extra["depth"]): the PPCA pooling weight of entry (n, i) is
        multiplied by n_ni / (n_ni + c), with n_ni the reads of feature i's cluster in sample n and c > 0 learned."""
        self.has_depth = depth is not None and any(x is not None for x in depth)
        if not self.has_depth:
            return
        assert self.pool in ("ppca", "ppca+mean"), "depth-aware precision is implemented for PPCA pooling"
        idx = [torch.arange(int(self.offsets[v]), int(self.offsets[v]) + x.shape[1]) for v, x in enumerate(depth)
               if x is not None]
        self.register_buffer("dep_idx", torch.cat(idx))  # global feature index of the depth-weighted columns
        self.register_buffer("dep_n", torch.cat([x for x in depth if x is not None], 1))  # N x n_dep cluster reads
        self.log_depth_c = nn.Parameter(torch.tensor(math.log(c_init)))

    def _setup_dm(self, dm, kappa_init=30.0):
        """Global index buffers for the Dirichlet-multinomial count views (see module docstring)."""
        self.has_dm = dm is not None and any(x is not None for x in dm)
        P = int(self.offsets[-1])
        is_dm = torch.zeros(P, dtype=torch.bool)
        if not self.has_dm:
            self.register_buffer("is_dm", is_dm)
            return
        idx, clu, cview, counts, sel_idx, pm, ps = [], [], [], [], [], [], []
        nclu = 0
        for v, x in enumerate(dm):
            if x is None:
                continue
            o = int(self.offsets[v])
            p = self.p[v]
            idx.append(torch.arange(o, o + p))
            clu.append(x["clu"] + nclu)
            k = int(x["clu"].max()) + 1
            cview.append(torch.full((k,), v, dtype=torch.long))
            nclu += k
            counts.append(x["counts"])
            sel_idx.append(torch.arange(o, o + x["n_sel"]))
            pm.append(x["psi_mean"])
            ps.append(x["psi_sd"])
        idx, clu = torch.cat(idx), torch.cat(clu)
        is_dm[idx] = True
        self.register_buffer("is_dm", is_dm)
        self.register_buffer("dm_idx", idx)  # global feature index of every count column
        self.register_buffer("dm_clu", clu)  # cluster of every count column
        self.register_buffer("dm_cview", torch.cat(cview))  # view of every cluster
        self.register_buffer("dm_counts", torch.cat(counts, 1))  # N x n_dm
        self.register_buffer("dm_sel", torch.cat(sel_idx))  # global index of the selected introns (have Y)
        self.register_buffer("dm_psi_mean", torch.cat(pm))
        self.register_buffer("dm_psi_sd", torch.cat(ps))
        self.n_clu = nclu
        # initialize intron logits at the pooled log proportions and the concentrations at kappa_init
        tot = self.dm_counts.sum(0)
        ctot = torch.zeros(nclu).index_add_(0, clu, tot)
        with torch.no_grad():
            self.mu[idx] = torch.log((tot + 0.5) / (ctot[clu] + 1.0))
        self.log_kappa = nn.Parameter(torch.full((nclu,), math.log(kappa_init)))

    def _dm_logp(self, eta):
        """Within-cluster log softmax of the intron logits eta (N x n_dm)."""
        N = eta.shape[0]
        mx = torch.full((N, self.n_clu), -1e30, device=eta.device).scatter_reduce(
            1, self.dm_clu[None].expand(N, -1), eta.detach(), "amax", include_self=True)
        e = torch.exp(eta - mx[:, self.dm_clu])
        z = torch.zeros(N, self.n_clu, device=eta.device).index_add(1, self.dm_clu, e)
        return eta - mx[:, self.dm_clu] - torch.log(z[:, self.dm_clu])

    def dm_loglik(self, eta, rows):
        """Dirichlet-multinomial log-likelihood (up to the multinomial coefficient) of the junction counts.
        eta: N x n_dm intron logits; rows: N x n_clu, 1 where the cluster's view is observed for the animal."""
        y = self.dm_counts
        N = y.shape[0]
        kappa = self.log_kappa.exp()
        a = kappa[self.dm_clu][None] * self._dm_logp(eta).exp()
        n = torch.zeros(N, self.n_clu, device=y.device).index_add(1, self.dm_clu, y)
        per_clu = torch.lgamma(kappa)[None] - torch.lgamma(kappa[None] + n)
        per_col = torch.lgamma(a + y) - torch.lgamma(a)
        per_clu = per_clu + torch.zeros_like(per_clu).index_add(1, self.dm_clu, per_col)
        return (rows * per_clu).sum()

    def _setup_chunks(self, p, chunk=65536):
        """(view, start, end) feature chunks, so per-chunk intermediates (N x 4 x chunk, chunk x d^2) stay small."""
        self.chunks = [(v, s_, min(s_ + chunk, self.offsets[v + 1]))
                       for v in range(len(p)) for s_ in range(int(self.offsets[v]), int(self.offsets[v + 1]), chunk)]

    @property
    def view_blocks_idx(self):
        return [getattr(self, f"vblk{v}") for v in range(len(self.p))]

    @property
    def type_idx(self):
        return {t: getattr(self, f"type_idx_{t}") for t in "SOTV"}

    @property
    def L(self):
        return [self.W[self.offsets[v]:self.offsets[v + 1], :len(getattr(self, f"cols{v}"))] for v in range(len(self.p))]

    # -------------------------------------------------------------- encoder
    def _ppca_pool(self, Ycat, Mcat, rho=None, memb_n=None):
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
        if rho is None:
            # feature precisions from the decoder noise model; count features have no Gaussian noise model, so their
            # precision is a free parameter trained through the encoder
            lp = torch.where(self.is_dm, self.log_psi, self.log_psi.detach())
            rho = torch.exp(-lp)
            if self.lik == "laplace":  # precision 1 / (2 b^2) of a Laplace with scale b (count features unchanged)
                rho = torch.where(self.is_dm, rho, 0.5 * rho ** 2)
            elif self.lik == "t":  # precision (nu - 2) / (nu s^2) of a Student-t with scale s
                nu = 2 + self.log_nu2.detach().exp()[self.view_of]
                rho = torch.where(self.is_dm, rho, rho ** 2 * (nu - 2) / nu)
        w = Mcat * rho[None, :]
        if self.has_depth:  # rho_ni = rho_i n_ni / (n_ni + c)
            assert w.shape[0] == self.dep_n.shape[0], "depth weights are tied to the training samples"
            g = self.dep_n / (self.dep_n + self.log_depth_c.exp())
            w = w.index_copy(1, self.dep_idx, w[:, self.dep_idx] * g)
        if self.pool_temper:
            w = w * self.log_tau.exp()[self.view_of][None, :]
        ck = torch.utils.checkpoint.checkpoint
        nblk = len(self.block_names)
        tv = torch.zeros(N, V, d, device=Ycat.device, dtype=b.dtype)
        Dv = torch.zeros(N, V, d, device=Ycat.device, dtype=b.dtype)
        for v, s_, e_ in self.chunks:
            wc, bc = w[:, s_:e_], b[s_:e_]
            tv[:, v] += (wc * Ycat[:, s_:e_]) @ bc
            Dv[:, v] += wc @ (bc ** 2)
        tb = (torch.einsum("bv,nvd->nbd", self.memb, tv) if memb_n is None
              else torch.einsum("nbv,nvd->nbd", memb_n, tv))
        if self.ppca_iters is None:
            def pchunk(wc, bc):
                return wc @ (bc[:, :, None] * bc[:, None, :]).reshape(-1, d * d)
            Pv = torch.zeros(N, V, d * d, device=Ycat.device, dtype=b.dtype)
            for v, s_, e_ in self.chunks:
                Pv[:, v] += ck(pchunk, w[:, s_:e_], b[s_:e_], use_reentrant=False)
            Pv = Pv.view(N, V, d, d)
            Pb = (torch.einsum("bv,nvde->nbde", self.memb, Pv) if memb_n is None
                  else torch.einsum("nbv,nvde->nbde", memb_n, Pv)) + lam * torch.eye(d, device=Ycat.device)
            return self.ppca_out(torch.linalg.solve(Pb, tb[..., None])[..., 0])
        assert memb_n is None, "view_keep is implemented for the exact PPCA solve"
        Db = torch.einsum("bv,nvd->nbd", self.memb, Dv) + lam  # diagonal preconditioner
        vblk = self.view_blocks_idx

        def mchunk(xv, wc, bc):  # sum_i w_ni b_i (b_i . x_nk) over a feature chunk; xv: (N, k, d)
            return torch.einsum("nkp,pd->nkd", torch.einsum("nkd,pd->nkp", xv, bc) * wc[:, None, :], bc)

        def matvec(x):  # x: (N, nb, d) -> P_nb x_nb, matrix-free over view/feature chunks (checkpointed)
            out = lam * x
            for v, s_, e_ in self.chunks:
                out = out.index_add(1, vblk[v], ck(mchunk, x[:, vblk[v]], w[:, s_:e_], b[s_:e_], use_reentrant=False))
            return out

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
        if self.pool not in ("ppca", "ppca+mean") or self.frame_gamma == 0:
            return 0.0
        b = self.ppca_b(self.emb)
        G, d = b.shape
        return self.frame_gamma * ((b.T @ b / G - torch.eye(d, device=b.device) / d) ** 2).sum()

    def encode(self, Ycat, Mcat, X, rho=None, prior=None, view_keep=None):
        """q(f | y_obs) = N(mean, diag exp(logv)). rho: feature precisions for PPCA pooling (default: own decoder);
        prior: prior mean of f (default X B^T), used for blocks with no observed view. view_keep (N x V, 0/1): views
        hidden from the shared, ome and tissue blocks but still seen by their own view block (training-time view
        dropout that leaves view-specific factors identifiable)."""
        N, P = Ycat.shape
        V = len(self.p)
        cnt = torch.zeros(N, V, device=Ycat.device).index_add_(1, self.view_of, Mcat)
        vobs = (cnt > 0).float()
        memb_n = None
        if view_keep is None:
            nb = torch.einsum("bv,nv->nb", self.memb, vobs)
        else:
            iv = self.is_vblk[None, :, None]
            memb_n = self.memb[None] * (iv + (1 - iv) * view_keep[:, None, :])
            nb = torch.einsum("nbv,nv->nb", memb_n, vobs)
        if self.pool == "ppca":
            cb = self._ppca_pool(Ycat, Mcat, rho, memb_n)
        elif self.pool == "mean":
            cb = self._mean_pool(Ycat, Mcat, cnt, nb, memb_n)
        elif self.pool == "ppca+mean":
            cb = self._ppca_pool(Ycat, Mcat, rho, memb_n) + self._mean_pool(Ycat, Mcat, cnt, nb, memb_n)
        else:
            assert view_keep is None, "view_keep is implemented for PPCA and mean pooling"
            s = torch.cat([Ycat[:, :, None], self.emb[None].expand(N, -1, -1)], -1)
            hs = self.h(s) * Mcat[:, :, None]  # (N, P, H)
            H = hs.shape[-1]
        if self.pool == "attention":
            cv, cb = self._attention_pool(hs, Mcat, vobs)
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
        prior = X @ self.B.T if prior is None else prior
        blk_obs = (nb[:, self.blk_k] > 0).float()
        mean = blk_obs * mean + (1 - blk_obs) * prior
        logv = blk_obs * logv
        return mean, logv

    def _mean_pool(self, Ycat, Mcat, cnt, nb, memb_n=None):
        """Average of h([y, e]) over observed elements of each view, then over the views of each block. Summed over
        view/feature chunks with recomputation in the backward pass, so the (N, P, H) embeddings are never stored."""
        N, V = Ycat.shape[0], len(self.p)

        def chunk_sum(yc, mc, ec):
            s_ = torch.cat([yc[:, :, None], ec[None].expand(yc.shape[0], -1, -1)], -1)
            return (self.h(s_) * mc[:, :, None]).sum(1)

        sums = [0.0] * V
        for v, s_, e_ in self.chunks:
            sums[v] = sums[v] + torch.utils.checkpoint.checkpoint(chunk_sum, Ycat[:, s_:e_], Mcat[:, s_:e_],
                                                                  self.emb[s_:e_], use_reentrant=False)
        cv = torch.stack(sums, 1) / cnt.clamp(min=1)[:, :, None]  # (N, V, H)
        cb = torch.einsum("bv,nvh->nbh", self.memb, cv) if memb_n is None else torch.einsum("nbv,nvh->nbh", memb_n, cv)
        return cb / nb.clamp(min=1)[:, :, None]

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

    def decode_cat(self, f, raw=False):
        """Decoder mean (N x P). For count views: raw=True gives the intron logits, otherwise the expected usage
        ratios, standardized as the data (selected introns; 'other' columns get the ratio itself)."""
        Ls = self.L
        parts = []
        for v in range(len(self.p)):
            fv = f[:, getattr(self, f"cols{v}")]
            yv = fv @ Ls[v].T
            if self.decoder_type == "mlp":
                yv = yv + self.dec_mlp[v](fv)
            parts.append(yv)
        y = self.mu + torch.cat(parts, 1)
        if raw or not self.has_dm:
            return y
        psi = self._dm_logp(y[:, self.dm_idx]).exp()
        y = y.index_copy(1, self.dm_idx, psi)
        z = (y[:, self.dm_sel] - self.dm_psi_mean) / self.dm_psi_sd
        return y.index_copy(1, self.dm_sel, z)

    def decode(self, f):
        y = self.decode_cat(f)
        return [y[:, self.offsets[v]:self.offsets[v + 1]] for v in range(len(self.p))]

    def elbo(self, Ycat, Mcat, X, Ycat_in, Mcat_in, n_samples=1, view_keep=None):
        mean, logv = self.encode(Ycat_in, Mcat_in, X, view_keep=view_keep)
        prior = X @ self.B.T
        kl = 0.5 * ((logv.exp() + (mean - prior) ** 2) - 1 - logv).sum()
        rec = 0.0
        lp = self.log_psi
        if self.has_dm:  # count likelihood for the animals whose view is observed (in the training mask)
            cnt = torch.zeros(Mcat.shape[0], len(self.p), device=Mcat.device).index_add_(1, self.view_of, Mcat)
            rows = (cnt > 0).float()[:, self.dm_cview]
        for _ in range(n_samples):
            f = mean + torch.randn_like(mean) * (0.5 * logv).exp()
            yh = self.decode_cat(f, raw=True)
            Mg = Mcat * (~self.is_dm).float()[None]
            if self.lik == "laplace":
                rec = rec + (Mg * ((Ycat - yh).abs() * torch.exp(-lp) + lp + math.log(2))).sum()
            elif self.lik == "t":
                nu = 2 + self.log_nu2.exp()[self.view_of][None, :]
                c = torch.lgamma(nu / 2) - torch.lgamma((nu + 1) / 2) + 0.5 * torch.log(nu * math.pi)
                rec = rec + (Mg * (c + lp + 0.5 * (nu + 1) * torch.log1p((Ycat - yh) ** 2 * torch.exp(-2 * lp) / nu))).sum()
            else:
                rec = rec + 0.5 * (Mg * ((Ycat - yh) ** 2 * torch.exp(-lp) + lp + math.log(2 * math.pi))).sum()
            if self.has_dm:
                rec = rec - self.dm_loglik(yh[:, self.dm_idx], rows)
        rec = rec / n_samples
        reg = 0.5 * sum((L_ ** 2 * self.alpha_of(v)[None, :]).sum() for v, L_ in enumerate(self.L))
        reg = reg + 0.5 * self.b_prior * (self.B[:, 1:] ** 2).sum()
        reg = reg + self.frame_penalty()
        return rec + kl + reg, rec, kl

    @torch.no_grad()
    def update_B(self, Ycat, Mcat, X, ridge=1e-6):
        """Closed-form B given q: B_k = regression of the encoder means of factor k on X (ridge b_prior on the
        non-intercept columns), over the animals with at least one view of k's block observed (for the others the
        encoder returns the prior X B^T itself)."""
        mean, _ = self.encode(Ycat, Mcat, X)
        cnt = torch.zeros(X.shape[0], len(self.p), device=X.device).index_add_(1, self.view_of, Mcat)
        obs = (torch.einsum("bv,nv->nb", self.memb, (cnt > 0).float()) > 0).float()[:, self.blk_k]  # N x K
        pen = torch.full((X.shape[1],), self.b_prior + ridge, device=X.device)
        pen[0] = ridge
        A = torch.einsum("nk,nd,ne->kde", obs, X, X) + torch.diag(pen)
        rhs = torch.einsum("nk,nd,nk->kd", obs, X, mean)
        self.B.copy_(torch.linalg.solve(A, rhs))

    @torch.no_grad()
    def alpha_of(self, v):
        """ARD precisions of the latent columns of view v."""
        c = getattr(self, f"cols{v}")
        return self.alpha_v[v, c] if self.ard == "view" else self.alpha[c]

    def update_alpha(self, a0=1e-3, b0=1e-3):
        if self.ard == "view":
            for v, L_ in enumerate(self.L):
                c = getattr(self, f"cols{v}")
                self.alpha_v[v, c] = ((L_.shape[0] + 2 * a0) / ((L_ ** 2).sum(0) + 2 * b0)).clamp(max=1e6)
            return
        K = self.alpha.shape[0]
        num = torch.zeros(K + 1, device=self.W.device)
        den = torch.zeros(K + 1, device=self.W.device)
        for v, L_ in enumerate(self.L):
            c = getattr(self, f"cols{v}")
            num.index_add_(0, c, torch.full((len(c),), float(L_.shape[0]), device=L_.device))
            den.index_add_(0, c, (L_ ** 2).sum(0))
        num, den = num[:K], den[:K]
        self.alpha.copy_(((num + 2 * a0) / (den + 2 * b0)).clamp(max=1e6))


def fit_pvae(data, n_steps=3000, lr=5e-3, view_drop=0.5, elem_drop=0.2, device="cuda", seed=0, verbose=False,
             ard_every=50, b_update="final", b_every=10, dm_kappa_warmup=0.3, own_view=False, **kw):
    """B is fitted with the other parameters by Adam; it then stays far from its optimum given the encoder (which also
    takes X as input), and L B is a shrunk, distorted estimate of the training effects. b_update="final" sets B to its
    closed form given the trained encoder (update_B) after the last step; "grad" keeps the Adam estimate; "iter" sets
    B in closed form every b_every steps (B not trained by Adam). With a flat prior on B (b_prior = 0), "iter" drifts
    until the factors are explained by X alone: the scale of the group effect L B moves into the unpenalized B while
    the ARD prior shrinks L. Count views: the cluster concentrations stay at their initial value (dm_kappa_init) for
    the first dm_kappa_warmup fraction of the steps, then are learned. own_view=True: view dropout hides a view from
    the shared, ome and tissue blocks only; its own view block still sees it, so the reconstruction of a dropped view
    does not penalize its view-specific loadings."""
    torch.manual_seed(seed)
    d = data.to(device)
    model = PartialVAE(d, **kw).to(device)
    # initialize B to zero, loadings small; optimizer
    if b_update == "iter":
        model.B.requires_grad_(False)
    opt = torch.optim.Adam([p_ for p_ in model.parameters() if p_.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    Ycat, Mcat = d.concat()
    view_of = model.view_of
    hist = []
    for step in range(n_steps):
        # partial-VAE style artificial missingness on the encoder input
        keep_view = (torch.rand(d.N, d.V, device=device) > view_drop).float()
        keep_elem = (torch.rand_like(Mcat) > elem_drop).float()
        if own_view:  # dropped views stay visible to their own view block
            Min = Mcat * keep_elem
            loss, rec, kl = model.elbo(Ycat, Mcat, d.X, Ycat * Min, Min, view_keep=keep_view)
        else:
            Min = Mcat * keep_view[:, view_of] * keep_elem
            loss, rec, kl = model.elbo(Ycat, Mcat, d.X, Ycat * Min, Min)
        opt.zero_grad()
        loss.backward()
        if model.has_dm and step < dm_kappa_warmup * n_steps:
            model.log_kappa.grad = None  # Adam skips parameters without a gradient
        opt.step()
        sched.step()
        if model.ard and step > 0 and step % ard_every == 0:
            model.update_alpha()
        if b_update == "iter" and step % b_every == b_every - 1:
            model.update_B(Ycat, Mcat, d.X)
        hist.append(loss.item())
        if verbose and step % 200 == 0:
            print(step, loss.item(), rec.item(), kl.item(), flush=True)
    model.history = hist
    model.eval()
    if b_update in ("final", "iter"):
        model.update_B(Ycat, Mcat, d.X)
    return PVAEWrapper(model, device)


class PVAEWrapper:
    """Common prediction interface (matching TMCFA)."""

    def __init__(self, model, device):
        self.model, self.device = model, device
        self.bs = model.bs

    # ---- TMCFA-compatible interface for interpretation (linear decoder)
    @property
    def L(self):
        return [l.detach() for l in self.model.L]

    @property
    def B(self):
        return self.model.B.detach()

    @torch.no_grad()
    def posterior(self, data):
        """Encoder mean and variance of f with all observed data as input (N x K each); cached as .mean, .var."""
        d = data.to(self.device)
        Ycat, Mcat = d.concat()
        mean, logv = self.model.encode(Ycat, Mcat, d.X)
        self.mean, self.var = mean, logv.exp()
        return mean, self.var

    @torch.no_grad()
    def block_effects(self, coef_idx):
        """Dict block_type -> list over views of p_v x len(coef_idx) effects through that block type."""
        res = {t: [] for t in "SOTV"}
        Ls, B = self.L, self.B
        for v in range(len(Ls)):
            c = self.bs.cols[v].to(self.device)
            for t in "SOTV":
                e = torch.zeros(Ls[v].shape[0], len(coef_idx), device=self.device)
                for name, pos in self.bs.view_block_pos[v].items():
                    if self.bs.block_type_of(name) == t:
                        pos = pos.to(self.device)
                        e += Ls[v][:, pos] @ B[c[pos]][:, coef_idx]
                res[t].append(e)
        return res

    @torch.no_grad()
    def project_features(self, v, Ynew, Mnew, n_iter=10, psi_floor=1e-2):
        """Loadings for additional features of view v (N x q data, mask) given the encoder posterior q(f)
        (call posterior() first): one regression step with the fitted ARD precisions, alternated with the noise
        variance. Returns (mu (q,), Lambda (q, K_v), psi (q,))."""
        Ynew, Mnew = Ynew.to(self.device, torch.float32), Mnew.to(self.device, torch.float32)
        c = self.bs.cols[v].to(self.device)
        N = Ynew.shape[0]
        Ef = torch.cat([torch.ones(N, 1, device=self.device), self.mean[:, c]], 1)
        Et = Ef[:, :, None] * Ef[:, None, :]
        Et[:, 1:, 1:] += torch.diag_embed(self.var[:, c])
        A = torch.einsum("np,nkl->pkl", Mnew, Et)
        b = (Mnew * Ynew).T @ Ef
        reg = torch.cat([torch.full((1,), 1e-6, device=self.device), self.model.alpha_of(v)])
        psi = torch.ones(Ynew.shape[1], device=self.device)
        for _ in range(n_iter):
            w = torch.linalg.solve(A + torch.diag_embed(psi[:, None] * reg[None, :]), b[:, :, None])[:, :, 0]
            sse = (Mnew * Ynew ** 2).sum(0) - 2 * (w * b).sum(1) + torch.einsum("pk,pkl,pl->p", w, A, w)
            psi = (sse / Mnew.sum(0).clamp(min=1)).clamp(min=psi_floor)
        return w[:, 0], w[:, 1:], psi

    def state_dict(self):
        return {k: t.detach().cpu().contiguous() for k, t in self.model.state_dict().items()}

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
