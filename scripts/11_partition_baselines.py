"""Variance partition into shared / ome / tissue / view structure from BIDIFAC+ (fixed tMCFA modules, and the
module search), fitted to all data, for comparison with the partial VAE and MOFA+ (03_fit_motrpac.py).
Outputs results/fit_bidifac{,_fixed}/: variance_explained.tsv, modules.tsv."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tmcfa.bidifac import BIDIFACPlus
from tmcfa.data import load_processed

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/processed_sel")
ap.add_argument("--suffix", default="", help="appended to the output directory names")
args = ap.parse_args()
d = load_processed(args.root)
for mode, out in [("fixed", f"results/fit_bidifac_fixed{args.suffix}"), ("search", f"results/fit_bidifac{args.suffix}")]:
    os.makedirs(out, exist_ok=True)
    m = BIDIFACPlus(modules=mode, verbose=True).fit(d)
    m.variance_explained(d).to_csv(f"{out}/variance_explained.tsv", sep="\t", index=False)
    m.module_table(d.view_names).to_csv(f"{out}/modules.tsv", sep="\t", index=False)
    print(mode, "modules", len(m.mods), "iterations", m.n_iter, flush=True)
    del m
