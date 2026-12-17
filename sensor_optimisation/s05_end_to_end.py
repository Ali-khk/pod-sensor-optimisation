"""End-to-end: RF predicts sensor displacements from forming inputs, gappy POD rebuilds the sheet.
RF predictions are cached per node set; reconstruction evaluated for R in {10,15,20,30}."""
import json, sys, csv
import numpy as np
from common import *
from rf_end_to_end import rf_predict_sensors, to_sensor_matrix

ga = json.load(open(RES / "ga_runs.json"))
best = {}
for r in ga:
    key = (r["R"], r["pool"], r["k"], r["sigma"])
    if key not in best or r["J"] < best[key]["J"]:
        best[key] = r
sets = {"manual_177": np.load(RES / "baseline177_nodes.npy"), "manual_73": EDGE73}
for (R, p, k, s) in [(15, "sheet", 10, 0), (15, "sheet", 12, 0), (15, "sheet", 20, 0), (15, "edges", 12, 0),
                     (15, "edges", 20, 0), (15, "sheet", 12, 1e-3), (15, "sheet", 20, 1e-3), (15, "sheet", 40, 1e-3),
                     (20, "sheet", 20, 0), (30, "sheet", 20, 0), (30, "sheet", 40, 0)]:
    nm = f"{'ga_robust' if s else 'ga'}_{p}_R{R}_k{k}"
    sets[nm] = np.array(best[(R, p, k, s)]["sel"])
if len(sys.argv) > 1:                       # extra sets from sets_final.json: method_pool_R_k
    sf = json.load(open(RES / "sets_final.json"))
    for a in sys.argv[1:]:
        m, p, R, k = a.split("_")
        for s in sf:
            if s["method"] == m and s["pool"] == p and s["R"] == int(R) and s["k"] == int(k):
                sets[f"{m}_{p}_R{R}_k{k}"] = np.array(s["nodes"])

PRED = RES / "rf_pred"; PRED.mkdir(exist_ok=True)
Ut = snapshots(TEST)
bases = {R: pod_basis(DESIGN, R)[:2] for R in [10, 15, 20, 30]}
rows = []
fn = RES / "end_to_end.csv"
done = set()
if fn.exists():
    rows = list(csv.DictReader(open(fn)))
    done = {r["set"] for r in rows}
for nm, sel in sets.items():
    if nm in done:
        continue
    f = PRED / f"{nm}.npz"
    if f.exists():
        z = np.load(f); p, t, tt, tp = z["p"], z["t"], float(z["tt"]), float(z["tp"])
    else:
        p, t, tt, tp = rf_predict_sensors(sel, n_jobs=12)
        np.savez(f, p=p, t=t, tt=tt, tp=tp)
    sp = 1e3 * float(np.sqrt(np.mean((p - t) ** 2)))
    for R, (mean, phi) in bases.items():
        if 3 * len(sel) < R:
            continue
        e2e = rmse_mm(reconstruct(phi, mean, sel, to_sensor_matrix(p)) - Ut)
        orc = rmse_mm(reconstruct(phi, mean, sel, to_sensor_matrix(t)) - Ut)
        rows.append({"set": nm, "k": len(sel), "R": R, "sparse_rmse_mm": sp, "oracle_mm": orc, "end_to_end_mm": e2e,
                     "cond": cond(phi, sel), "rf_train_s": tt, "rf_pred_ms_per_step": 1e3 * tp})
        print(nm, len(sel), R, round(sp, 2), round(orc, 3), round(e2e, 2), flush=True)
    with open(fn, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
