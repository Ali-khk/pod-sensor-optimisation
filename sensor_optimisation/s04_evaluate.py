"""
s04_evaluate.py - evaluate every selected sensor set on the 26 TEST cases.
All choices (best GA seed, which k/R to recommend) use the CV objective only; test is reported.
Outputs results/eval_sets.csv, results/noise.csv, results/sets_final.json
"""
import csv, json
import numpy as np
from common import *
from opt import Objective

KS = [6, 8, 10, 12, 15, 20, 25, 30, 40]
gq = json.load(open(RES / "greedy_qdeim_sets.json"))
ga = json.load(open(RES / "ga_runs.json"))
base177 = np.load(RES / "baseline177_nodes.npy")

# best GA seed per configuration (by CV objective)
best = {}
for r in ga:
    key = (r["R"], r["pool"], r["k"], r["sigma"])
    if key not in best or r["J"] < best[key]["J"]:
        best[key] = r
ga_spread = {}
for r in ga:
    key = (r["R"], r["pool"], r["k"], r["sigma"])
    ga_spread.setdefault(key, []).append(r["J"])

sets = []          # (method, pool, R, k, nodes, cv, time_s)
for R in [10, 15, 20, 30]:
    g = gq[str(R)]
    for k in KS:
        if 3 * k < R:
            continue
        for m in ["qdeim", "greedy"]:
            for p in ["sheet", "edges"]:
                sets.append((m, p, R, k, g[f"{m}_{p}"][:k], None, g["time_s"][f"{m}_{p}"] * k / 50 if m == "greedy" else g["time_s"][f"{m}_{p}"]))
        for p in ["sheet", "edges"]:
            for sig, nm in [(0.0, "ga"), (1e-3, "ga_robust")]:
                if (R, p, k, sig) in best:
                    b = best[(R, p, k, sig)]
                    sets.append((nm, p, R, k, b["sel"], b["J"], b["time_s"]))
for R in [10, 15, 20, 30]:
    sets.append(("manual", "edges", R, 73, EDGE73.tolist(), None, 0))
    sets.append(("manual", "edges+fold", R, 177, base177.tolist(), None, 0))

Ut = snapshots(TEST)
NOISE = [0.0, 1e-4, 3e-4, 1e-3, 3e-3]
rows, noise_rows = [], []
for R in [10, 15, 20, 30]:
    mean, phi, w, energy = pod_basis(DESIGN, R)
    obj = Objective(R)
    floor = rmse_mm(Ut - mean[:, None] - phi @ (phi.T @ (Ut - mean[:, None])))
    for (m, p, RR, k, sel, cv, ts) in sets:
        if RR != R:
            continue
        sel = np.asarray(sel)
        Us = sensor_values(Ut, sel)
        E = reconstruct(phi, mean, sel, Us) - Ut
        e3 = E.reshape(N, 3, len(TEST), T)
        rows.append({"method": m, "pool": p, "R": R, "k": k, "cv_rmse_mm": obj(sel) if cv is None else cv,
                     "test_rmse_mm": rmse_mm(E), "test_mae_mm": 1e3 * float(np.abs(E).mean()),
                     "test_rmse_z_mm": rmse_mm(e3[:, 2]),
                     "max_err_final_mm": 1e3 * float(np.linalg.norm(e3[..., -1], axis=1).max(0).mean()),
                     "cond": cond(phi, sel), "n_on_edge": int(np.isin(sel, BOUNDARY).sum()),
                     "time_s": ts, "floor_mm": floor})
        if R == 15 and (k in (10, 12, 20) or k in (73, 177)):
            rng = np.random.RandomState(0)
            for s in NOISE:
                vals = [rmse_mm(reconstruct(phi, mean, sel, Us + s * rng.randn(*Us.shape)) - Ut)
                        for _ in range(1 if s == 0 else 10)]
                noise_rows.append({"method": m, "pool": p, "k": k, "sigma_mm": 1e3 * s,
                                   "rmse_mm": float(np.mean(vals)), "std": float(np.std(vals))})
    print("done R", R, flush=True)

# random placement reference (median of 20) at R=15
mean, phi, _, _ = pod_basis(DESIGN, 15)
rng = np.random.RandomState(1)
for k in KS:
    v = [rmse_mm(reconstruct(phi, mean, s, sensor_values(Ut, s)) - Ut)
         for s in [rng.choice(N, k, replace=False) for _ in range(20)]]
    rows.append({"method": "random", "pool": "sheet", "R": 15, "k": k, "test_rmse_mm": float(np.median(v)),
                 "test_mae_mm": np.nan, "cv_rmse_mm": np.nan})

with open(RES / "eval_sets.csv", "w", newline="") as fh:
    keys = list(rows[0].keys())
    wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); wr.writeheader()
    for r in rows:
        wr.writerow({k: r.get(k, "") for k in keys})
with open(RES / "noise.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(noise_rows[0])); wr.writeheader(); wr.writerows(noise_rows)
json.dump([{"method": m, "pool": p, "R": R, "k": k, "nodes": [int(x) for x in s], "node_ids": [int(NODE_IDS[x]) for x in s]}
           for (m, p, R, k, s, _, _) in sets], open(RES / "sets_final.json", "w"))
json.dump({f"{k[0]}_{k[1]}_{k[2]}_{k[3]}": v for k, v in ga_spread.items()}, open(RES / "ga_seed_spread.json", "w"), indent=0)
print("saved")
