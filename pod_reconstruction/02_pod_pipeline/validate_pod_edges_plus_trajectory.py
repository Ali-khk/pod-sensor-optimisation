"""
validate_pod_edges_plus_trajectory.py
-------------------------------------
Identify trajectory mesh nodes by applying your K-NN-to-tool-origin logic to
the full-sheet npz data, then re-run the edges-only POD oracle with these
added as extra sensors, and compare.
"""

import os
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# CONFIG
# =====================================================

CASES_DIR = Path(os.environ.get("POD_DATA_DIR", "data/npz_cases_full"))
OUT_DIR   = Path("outputs") / "pod_validation_traj"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Tool origin (same as your trajectory script)
TOOL_ORIGIN = np.array([0.0, 0.0, 0.0])
K_NEAREST   = 10        # same as your weighted-knn parameter

# Edge node IDs (same 73 as before)
EDGE_NODE_IDS = [
    4211, 4323, 4328, 4332, 4337, 4342, 4347, 4352, 4357, 4362, 4367,
    4372, 4377, 4382, 4387,
    4213, 4212,
    4396, 4401, 4406, 4411, 4416, 4421, 4426, 4431, 4436, 4441, 4446,
    4451, 4456, 4461,
    4214, 4314, 4309, 4305, 4300, 4295, 4290, 4285, 4280, 4275, 4270,
    4265, 4260, 4255, 4250, 4245, 4240, 4235, 4230, 4225, 4220,
    4469, 4474, 4479, 4484, 4489, 4494, 4499, 4504, 4509, 4514, 4519,
    4524, 4529, 4534, 4539, 4541, 4546, 4551, 4556, 4561, 4566,
]

R_SWEEP      = [3, 5, 7, 10, 15, 20, 30]
LAMBDA_RIDGE = 1e-8
W_XY, W_Z    = 1.0, 1.0

TEST_FRACTION = 0.20
RANDOM_SEED   = 42

# =====================================================
# LOAD CASES
# =====================================================

case_files = sorted(CASES_DIR.glob("case_*.npz"),
                    key=lambda p: int(p.stem.split("_")[1]))
case_ids   = [int(p.stem.split("_")[1]) for p in case_files]

rng = np.random.RandomState(RANDOM_SEED)
perm = rng.permutation(len(case_files))
n_test = int(len(case_files) * TEST_FRACTION)
test_idx  = sorted(perm[:n_test].tolist())
train_idx = sorted(perm[n_test:].tolist())

train_files = [case_files[i] for i in train_idx]
test_files  = [case_files[i] for i in test_idx]
test_ids    = [case_ids[i]  for i in test_idx]

d0 = np.load(train_files[0])
N  = d0["X0"].shape[0]
T  = d0["time"].shape[0]
node_ids = d0["node_ids"]
node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
print(f"N={N}, T={T}, train={len(train_files)}, test={len(test_files)}")


# =====================================================
# IDENTIFY TRAJECTORY MESH NODES
# (apply your K-NN-to-tool-origin logic; collect union)
# =====================================================

print("\n--- Identifying trajectory mesh nodes via K-NN to tool origin ---")
traj_counts = np.zeros(N, dtype=int)   # how often each node appears in K-NN

# We use ALL cases (train + test) to discover the set of nodes that can
# participate. This is just node identification, not a learned thing.
for f in case_files:
    d = np.load(f)
    X0  = d["X0"]
    U   = d["U"]
    for t in range(T):
        deformed_xy = X0[:, :2] + U[t, :, :2]
        dists = np.linalg.norm(deformed_xy - TOOL_ORIGIN[:2], axis=1)
        knn   = np.argsort(dists)[:K_NEAREST]
        traj_counts[knn] += 1

traj_indices = np.where(traj_counts > 0)[0]
traj_node_ids = node_ids[traj_indices]
print(f"unique trajectory mesh nodes: {len(traj_indices)}")
print(f"top 10 most-frequent trajectory nodes "
      f"(node_id : count):")
order = np.argsort(-traj_counts[traj_indices])
for k in order[:10]:
    gi = traj_indices[k]
    print(f"  {int(node_ids[gi]):5d} : {int(traj_counts[gi])}")

# remove any nodes already in edge set, to avoid double-counting in P_s
edge_id_set = set(int(x) for x in EDGE_NODE_IDS)
traj_indices = np.array([gi for gi in traj_indices
                         if int(node_ids[gi]) not in edge_id_set])
print(f"after removing edge-overlap: {len(traj_indices)} trajectory nodes")


# =====================================================
# VISUALIZE TRAJECTORY NODES vs EDGES on undeformed sheet
# =====================================================

X0 = d0["X0"]
edge_indices = np.array([node_to_idx[i] for i in EDGE_NODE_IDS if i in node_to_idx])

fig = plt.figure(figsize=(13, 5))

ax = fig.add_subplot(121)
ax.scatter(X0[:, 0], X0[:, 1], s=1, c="lightgrey", label="sheet (undeformed)")
ax.scatter(X0[edge_indices, 0], X0[edge_indices, 1], s=15,
           c="tab:blue", label=f"edges (N={len(edge_indices)})")
ax.scatter(X0[traj_indices, 0], X0[traj_indices, 1], s=15,
           c="tab:red", label=f"trajectory (N={len(traj_indices)})")
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
ax.set_title("Sensor placement on undeformed sheet (XY view)")
ax.legend(loc="best", fontsize=9)
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)

ax = fig.add_subplot(122)
# colour-code trajectory nodes by frequency of K-NN participation
sc = ax.scatter(X0[traj_indices, 0], X0[traj_indices, 1],
                c=traj_counts[traj_indices], s=20, cmap="plasma")
fig.colorbar(sc, ax=ax, label="K-NN selection count\n(across cases/timesteps)")
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
ax.set_title("Trajectory nodes coloured by activity")
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(OUT_DIR / "sensor_layout.png", dpi=150)
plt.close(fig)
print(f"saved sensor layout: {OUT_DIR/'sensor_layout.png'}")


# =====================================================
# BUILD POD BASIS FROM TRAIN
# =====================================================

print("\n--- Building POD basis from training cases ---")
S_train = len(train_files) * T
X = np.empty((3 * N, S_train), dtype=np.float64)
s = 0
for f in train_files:
    d = np.load(f)
    X[:, s:s+T] = d["U"].reshape(T, 3*N).astype(np.float64).T
    s += T

mean = X.mean(axis=1)
Xc   = X - mean[:, None]

K = Xc.T @ Xc
eigvals, eigvecs = np.linalg.eigh(K)
eigvals = eigvals[::-1]; eigvecs = eigvecs[:, ::-1]
eigvals = np.clip(eigvals, 0.0, None)
sigma   = np.sqrt(eigvals)
tol     = sigma.max() * 1e-12
keep    = sigma > tol
Phi_full = (Xc @ eigvecs[:, keep]) / sigma[keep][None, :]
sigma   = sigma[keep]
energy  = np.cumsum(sigma**2) / np.sum(sigma**2)


# =====================================================
# DOF LISTS
# =====================================================

def node_indices_to_dofs(ix):
    return np.concatenate([[3*i, 3*i+1, 3*i+2] for i in ix])

edge_dofs = node_indices_to_dofs(edge_indices)
traj_dofs = node_indices_to_dofs(traj_indices)
both_dofs = np.concatenate([edge_dofs, traj_dofs])

print(f"DOFs: edges={len(edge_dofs)}, trajectory={len(traj_dofs)}, "
      f"both={len(both_dofs)}")


# =====================================================
# RECONSTRUCT (oracle: true sensor displacements)
# =====================================================

def reconstruct(U_test, Phi, mean, sensor_dofs, w_diag, lam):
    Tt, Nn, _ = U_test.shape
    Phi_s   = Phi[sensor_dofs, :]
    mean_s  = mean[sensor_dofs]
    R       = Phi.shape[1]
    A       = (Phi_s.T * w_diag) @ Phi_s + lam * np.eye(R)
    A_inv   = np.linalg.inv(A)
    B       = Phi_s.T * w_diag
    U_pred  = np.empty_like(U_test, dtype=np.float64)
    for t in range(Tt):
        u_full_true = U_test[t].reshape(-1)
        u_s = u_full_true[sensor_dofs]
        a = A_inv @ (B @ (u_s - mean_s))
        U_pred[t] = (mean + Phi @ a).reshape(Nn, 3)
    return U_pred, float(np.linalg.cond(Phi_s)), float(np.linalg.cond(A))


def make_weights(n_dofs):
    w = np.empty(n_dofs)
    w[0::3] = W_XY; w[1::3] = W_XY; w[2::3] = W_Z
    return w


def rmse(a, b):
    return float(np.sqrt(np.mean((a-b)**2)))


sensor_configs = {
    "edges-only":       edge_dofs,
    "edges+trajectory": both_dofs,
}

all_results = {name: [] for name in sensor_configs}

for name, sensor_dofs in sensor_configs.items():
    w_diag = make_weights(len(sensor_dofs))
    print(f"\n=== {name}  ({len(sensor_dofs)} DOFs) ===")
    for R in R_SWEEP:
        if R > len(sigma):
            continue
        Phi = Phi_full[:, :R].astype(np.float64)
        ef, ex, ey, ez = [], [], [], []
        # also collect per-node error maps for the bend region analysis
        per_node_errs = []
        cond_phi = cond_a = None
        for f in test_files:
            d = np.load(f)
            U_true = d["U"].astype(np.float64)
            U_pred, cond_phi, cond_a = reconstruct(
                U_true, Phi, mean, sensor_dofs, w_diag, LAMBDA_RIDGE
            )
            ef.append(rmse(U_true, U_pred))
            ex.append(rmse(U_true[..., 0], U_pred[..., 0]))
            ey.append(rmse(U_true[..., 1], U_pred[..., 1]))
            ez.append(rmse(U_true[..., 2], U_pred[..., 2]))
            # per-node L2 error, max over time (worst hot-spot per node)
            err_t = np.linalg.norm(U_true - U_pred, axis=2)  # (T, N)
            per_node_errs.append(err_t.max(axis=0))

        per_node_err_mean = np.mean(per_node_errs, axis=0)  # (N,)
        res = {
            "R": R,
            "energy_pct":      100*float(energy[R-1]),
            "RMSE_full":       float(np.mean(ef)),
            "RMSE_z":          float(np.mean(ez)),
            "RMSE_x":          float(np.mean(ex)),
            "RMSE_y":          float(np.mean(ey)),
            "cond_PhiE":       cond_phi,
            "max_per_node":    float(np.max(per_node_err_mean)),
            "p95_per_node":    float(np.percentile(per_node_err_mean, 95)),
            "per_node_err":    per_node_err_mean,   # kept for plotting
        }
        all_results[name].append(res)
        print(f"  R={R:3d}: RMSE={res['RMSE_full']:.3e}  "
              f"z={res['RMSE_z']:.3e}  "
              f"max_node={res['max_per_node']:.3e}  "
              f"κ(Φ_s)={res['cond_PhiE']:.2e}")


# =====================================================
# COMPARISON FIGURE
# =====================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

Rs_e = [r["R"] for r in all_results["edges-only"]]
Rs_b = [r["R"] for r in all_results["edges+trajectory"]]

# (1) full-field RMSE
axes[0].semilogy([r["R"] for r in all_results["edges-only"]],
                 [r["RMSE_full"] for r in all_results["edges-only"]],
                 "o-", lw=2, label="edges only")
axes[0].semilogy([r["R"] for r in all_results["edges+trajectory"]],
                 [r["RMSE_full"] for r in all_results["edges+trajectory"]],
                 "s-", lw=2, label="edges + trajectory")
axes[0].set_xlabel("R")
axes[0].set_ylabel("full-field RMSE (m)")
axes[0].set_title("Full-field reconstruction error")
axes[0].grid(True, alpha=0.3); axes[0].legend()

# (2) Z RMSE
axes[1].semilogy([r["R"] for r in all_results["edges-only"]],
                 [r["RMSE_z"] for r in all_results["edges-only"]],
                 "o-", lw=2, label="edges only")
axes[1].semilogy([r["R"] for r in all_results["edges+trajectory"]],
                 [r["RMSE_z"] for r in all_results["edges+trajectory"]],
                 "s-", lw=2, label="edges + trajectory")
axes[1].set_xlabel("R")
axes[1].set_ylabel("Z RMSE (m)")
axes[1].set_title("Z-component error")
axes[1].grid(True, alpha=0.3); axes[1].legend()

# (3) Worst-node error (the bend region!)
axes[2].semilogy([r["R"] for r in all_results["edges-only"]],
                 [r["max_per_node"] for r in all_results["edges-only"]],
                 "o-", lw=2, label="edges only")
axes[2].semilogy([r["R"] for r in all_results["edges+trajectory"]],
                 [r["max_per_node"] for r in all_results["edges+trajectory"]],
                 "s-", lw=2, label="edges + trajectory")
axes[2].set_xlabel("R")
axes[2].set_ylabel("max per-node error over test set (m)")
axes[2].set_title("Worst-node error (bend region)")
axes[2].grid(True, alpha=0.3); axes[2].legend()

fig.tight_layout()
fig.savefig(OUT_DIR / "edges_vs_edges_plus_trajectory.png", dpi=150)
plt.close(fig)
print(f"\nSaved comparison: {OUT_DIR/'edges_vs_edges_plus_trajectory.png'}")


# =====================================================
# PER-NODE ERROR MAP (best R for each sensor set)
# =====================================================

best_edge = min(all_results["edges-only"], key=lambda r: r["RMSE_full"])
best_both = min(all_results["edges+trajectory"], key=lambda r: r["RMSE_full"])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
vmax = max(best_edge["per_node_err"].max(), best_both["per_node_err"].max())

ax = axes[0]
sc = ax.scatter(X0[:, 0], X0[:, 1], c=best_edge["per_node_err"],
                s=4, cmap="viridis", vmin=0, vmax=vmax)
ax.scatter(X0[edge_indices, 0], X0[edge_indices, 1], s=6,
           edgecolors='red', facecolors='none', linewidths=0.5)
ax.set_title(f"edges only, R={best_edge['R']}\n"
             f"RMSE={best_edge['RMSE_full']:.2e}  "
             f"max-node={best_edge['max_per_node']:.2e}")
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
ax.set_aspect("equal")
fig.colorbar(sc, ax=ax, label="mean max-per-node error (m)")

ax = axes[1]
sc = ax.scatter(X0[:, 0], X0[:, 1], c=best_both["per_node_err"],
                s=4, cmap="viridis", vmin=0, vmax=vmax)
ax.scatter(X0[edge_indices, 0], X0[edge_indices, 1], s=6,
           edgecolors='red', facecolors='none', linewidths=0.5)
ax.scatter(X0[traj_indices, 0], X0[traj_indices, 1], s=6,
           edgecolors='magenta', facecolors='none', linewidths=0.5)
ax.set_title(f"edges + trajectory, R={best_both['R']}\n"
             f"RMSE={best_both['RMSE_full']:.2e}  "
             f"max-node={best_both['max_per_node']:.2e}")
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
ax.set_aspect("equal")
fig.colorbar(sc, ax=ax, label="mean max-per-node error (m)")

fig.tight_layout()
fig.savefig(OUT_DIR / "per_node_error_maps.png", dpi=150)
plt.close(fig)
print(f"Saved per-node maps: {OUT_DIR/'per_node_error_maps.png'}")

# Strip arrays for JSON dump
out = {name: [{k: v for k, v in r.items() if k != "per_node_err"} for r in lst]
       for name, lst in all_results.items()}
with open(OUT_DIR / "results.json", "w") as fp:
    json.dump({
        "edge_node_count": len(edge_indices),
        "trajectory_node_count": len(traj_indices),
        "results": out,
    }, fp, indent=2)
print(f"Saved JSON: {OUT_DIR/'results.json'}")
