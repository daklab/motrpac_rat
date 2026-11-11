"""LeafCutter intron clustering per tissue from regtools junction files (scripts/15_bam_junctions_vm.sh).

Uses leafcutter_cluster_regtools.py from github.com/davidaknowles/leafcutter (clustering/), run once per tissue on
that tissue's PASS1B vials (PHENO viallabels; reference/QC vials are dropped). Output per tissue in
data/leafcutter/<TISSUE>/: leafcutter_perind_numers.counts.gz (introns x vials, read counts) and
leafcutter_perind.counts.gz (numerator/denominator strings).
"""
import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyreadr

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
ap.add_argument("--leafcutter", default=os.path.expanduser("~/tools/leafcutter/clustering/leafcutter_cluster_regtools.py"))
ap.add_argument("--minclureads", type=int, default=30)
ap.add_argument("--mincluratio", type=float, default=0.01)
ap.add_argument("--maxintronlen", type=int, default=500000)
ap.add_argument("--jobs", type=int, default=8)
args = ap.parse_args()

L = os.path.join(args.root, "leafcutter")
pheno = next(iter(pyreadr.read_r(os.path.join(args.root, "MotrpacRatTraining6moData/data/PHENO.rda")).values()))
pheno["viallabel"] = pheno["viallabel"].astype(str)
vial_tissue = dict(zip(pheno["viallabel"], pheno["tissue"].astype(str).str.replace("-", "")))
juncs = [f[: -len(".junc.gz")] for f in os.listdir(os.path.join(L, "junc")) if f.endswith(".junc.gz")]
by_tissue = pd.Series({v: vial_tissue[v] for v in juncs if v in vial_tissue}).groupby(lambda v: vial_tissue[v])


def run(tissue, vials):
    out = os.path.join(L, tissue)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "leafcutter_perind_numers.counts.gz")):
        return tissue, "exists"
    lst = os.path.join(out, "juncfiles.txt")
    with open(lst, "w") as f:
        f.writelines(os.path.abspath(os.path.join(L, "junc", f"{v}.junc.gz")) + "\n" for v in sorted(vials))
    cmd = ["python3", args.leafcutter, "-j", os.path.abspath(lst), "-r", os.path.abspath(out), "-o", "leafcutter",
           "-m", str(args.minclureads), "-p", str(args.mincluratio), "-l", str(args.maxintronlen)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    with open(os.path.join(out, "cluster.log"), "w") as f:
        f.write(" ".join(cmd) + "\n" + r.stdout + r.stderr)
    return tissue, f"exit {r.returncode}, {len(vials)} vials"


with ThreadPoolExecutor(args.jobs) as ex:
    for t, msg in ex.map(lambda kv: run(kv[0], list(kv[1].index)), by_tissue):
        print(t, msg, flush=True)
