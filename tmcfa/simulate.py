"""Simulate data from the tMCFA generative model with a given view structure and missingness pattern."""
import numpy as np
import torch

from .blocks import BlockStructure
from .data import MultiViewData


def simulate(ome, tissue, p, X, masks, k_shared=3, k_ome=2, k_tissue=2, k_view=2, effect_scale=1.0,
             noise=1.0, block_scale=None, view_dropout=0.3, nonlinear=0.0, seed=0):
    """Returns (data, truth). truth['comp'][t][v] is the N x p_v signal contributed by block type t.

    block_scale  : dict of loading s.d. per block type
    view_dropout : probability that a view does not load on a given shared/ome/tissue factor (structured sparsity)
    nonlinear    : if > 0, adds nonlinear (tanh) distortion of the signal with this weight (misspecification)
    """
    rng = np.random.default_rng(seed)
    bs = BlockStructure(ome, tissue, k_shared, k_ome, k_tissue, k_view)
    block_scale = block_scale or {"S": 0.5, "O": 0.5, "T": 0.5, "V": 0.5}
    N, d = X.shape
    Xn = X.numpy().astype(np.float64)
    B = rng.normal(0, effect_scale, (bs.K, d))
    B[:, 0] = 0.0
    F = Xn @ B.T + rng.normal(0, 1, (N, bs.K))
    Y, L_true = [], []
    comp = {t: [] for t in "SOTV"}
    for v in range(len(ome)):
        Lv = []
        cv = {t: np.zeros((N, p[v])) for t in "SOTV"}
        for name, typ, s, k in bs.view_blocks[v]:
            lam = rng.normal(0, block_scale[typ], (p[v], k))
            if typ != "V":
                lam *= (rng.random(k) > view_dropout)[None, :]
            Lv.append(lam)
            cv[typ] += F[:, s:s + k] @ lam.T
        L_true.append(np.concatenate(Lv, 1))
        signal = sum(cv.values())
        if nonlinear > 0:
            signal = (1 - nonlinear) * signal + nonlinear * np.tanh(signal) * 2
        y = signal + rng.normal(0, 1, (N, p[v])) * noise * rng.uniform(0.5, 1.5, p[v])[None, :]
        m = masks[v].numpy()
        Y.append(torch.tensor(y * m, dtype=torch.float32))
        for t in "SOTV":
            comp[t].append(cv[t])
    data = MultiViewData(Y, [m.clone().float() for m in masks], list(ome), list(tissue), X.clone().float(),
                         view_names=[f"{o}_{t}" for o, t in zip(ome, tissue)])
    truth = {"B": B, "F": F, "L": L_true, "comp": comp, "bs": bs,
             "Ytrue": [sum(comp[t][v] for t in "SOTV") for v in range(len(ome))]}
    return data, truth
