"""Reproduce the Paper III baseline sensor sets on the 26 test cases."""
import json, numpy as np
from common import *

tr = trajectory_nodes(10)
print("trajectory nodes:", len(tr))
base177 = np.concatenate([EDGE73, tr])
np.save(RES / "baseline177_nodes.npy", base177)
Ut = snapshots(TEST)
out = {}
for basis_name, idx in [("design104", DESIGN)]:
    for r in [5, 10, 15, 20, 30]:
        mean, phi, w, en = pod_basis(idx, r)
        for nm, sel in [("edge73", EDGE73), ("base177", base177)]:
            e = reconstruct(phi, mean, sel, sensor_values(Ut, sel)) - Ut
            out[f"{basis_name}_R{r}_{nm}"] = (rmse_mm(e), cond(phi, sel))
        floor = rmse_mm(Ut - mean[:, None] - phi @ (phi.T @ (Ut - mean[:, None])))
        out[f"{basis_name}_R{r}_floor"] = floor
for k, v in out.items(): print(k, v)
json.dump({"n_traj": int(len(tr)), **{k: v for k, v in out.items()}}, open(RES / "baseline.json", "w"), indent=1)
