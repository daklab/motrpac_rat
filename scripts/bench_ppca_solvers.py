"""Accuracy and speed of PPCA aggregation solvers (exact Cholesky vs diagonally preconditioned CG)."""
import sys, os, time, warnings
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.data import load_processed
from tmcfa.pvae import PartialVAE
warnings.filterwarnings("ignore")
root = sys.argv[1] if len(sys.argv) > 1 else "data/processed_sel"
d = load_processed(root).to("cuda")
Y, M = d.concat()
print("features", Y.shape[1], flush=True)
for dim in [16, 32, 64]:
    torch.manual_seed(0)
    m = PartialVAE(d, k_shared=10, k_ome=5, k_tissue=5, k_view=5, pool="ppca", ppca_dim=dim).cuda()
    ref = None
    for it in [None, 0, 3, 10]:
        m.ppca_iters = it
        try:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
            for _ in range(3):
                out = m._ppca_pool(Y, M)
                out.sum().backward()
            torch.cuda.synchronize()
            dt = (time.time() - t) / 3
            mem = torch.cuda.max_memory_allocated() / 2**30
            if it is None:
                ref = out.detach()
            err = ((out.detach() - ref).norm() / ref.norm()).item() if ref is not None else float("nan")
            print(f"d={dim} solver={'exact' if it is None else f'pcg{it}'} fwd+bwd {dt:.3f}s peak {mem:.1f}GB rel.err vs exact {err:.3g}", flush=True)
        except torch.OutOfMemoryError:
            print(f"d={dim} solver={'exact' if it is None else f'pcg{it}'} OOM", flush=True)
            ref = None
        m.zero_grad(set_to_none=True); torch.cuda.empty_cache()
