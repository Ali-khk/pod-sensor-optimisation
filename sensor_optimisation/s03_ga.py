"""GA runs (parallel). Jobs: (R, pool, k, sigma, seed)."""
import json, os, sys
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from joblib import Parallel, delayed

KS = [6, 8, 10, 12, 15, 20, 25, 30, 40]
JOBS = [(15, p, k, 0.0, s) for p in ["sheet", "edges"] for k in KS for s in range(3)]
JOBS += [(R, "sheet", k, 0.0, s) for R in [10, 20, 30] for k in KS for s in range(3) if 3 * k >= R]
JOBS += [(15, "sheet", k, 1e-3, s) for k in KS for s in range(3)]


def run(R, pool, k, sigma, seed):
    from opt import Objective, ga, BOUNDARY
    obj = Objective(R, sigma)
    r = ga(obj, k, pool=BOUNDARY if pool == "edges" else None, pop=120, gens=500, patience=100, seed=seed)
    r.update(R=R, pool=pool, k=k, sigma=sigma, seed=seed)
    print(R, pool, k, sigma, seed, round(r["J"], 4), r["gens"], round(r["time_s"]), flush=True)
    return r


if __name__ == "__main__":
    from opt import build_cache, RES
    for R in [10, 15, 20, 30]:
        build_cache(R)
    res = Parallel(n_jobs=20, verbose=0)(delayed(run)(*j) for j in JOBS)
    json.dump(res, open(RES / "ga_runs.json", "w"))
