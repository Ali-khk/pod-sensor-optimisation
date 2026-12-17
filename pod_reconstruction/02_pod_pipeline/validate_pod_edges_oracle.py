"""
validate_pod_edges_oracle.py
----------------------------
Edges-only POD reconstruction oracle.

Given the full-sheet .npz dataset, this script:
  1. Splits cases into TRAIN (basis construction) and TEST (held-out validation)
  2. Builds the POD basis Phi from the TRAIN cases only
  3. For each TEST case, uses the TRUE edge displacements as sensor readings
     (no LSTM involved) and reconstructs the full sheet via weighted-ridge
     gappy POD:
            a(t) = (Phi_e^T W Phi_e + lambda I)^-1 Phi_e^T W (u_e - mean_e)
            u_full(t) = mean + Phi @ a(t)
  4. Sweeps R (truncation rank) and reports:
        - RMSE full field, X, Y, Z
        - Condition number of Phi_e^T W Phi_e
  5. Saves an example reconstruction figure for one test case.

This is the BEST CASE your edges-only method can achieve.
If the trajectory branch is needed, this experiment will show it (poor Z error).
If edges-only is already accurate, you have your baseline result.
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
OUT_DIR   = Path("outputs") / "pod_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

# Reconstruction settings
R_SWEEP        = [3, 5, 7, 10, 15, 20, 30]
LAMBDA_RIDGE   = 1e-8           # very small; basis is well-conditioned
W_XY, W_Z      = 1.0, 1.0       # no Z-bias; we want honest results

# Train/test split fraction (by case)
TEST_FRACTION  = 0.20
RANDOM_SEED    = 42


# =====================================================
# LOAD & SPLIT
# =====================================================

case_files = sorted(CASES_DIR.glob("case_*.npz"),
                    key=lambda p: int(p.stem.split("_")[1]))
case_ids   = [int(p.stem.split("_")[1]) for p in case_files]
print(f"Total cases: {len(case_files)}")

rng = np.random.RandomState(RANDOM_SEED)
perm = rng.permutation(len(case_files))
n_test = int(len(case_files) * TEST_FRACTION)
test_idx  = sorted(perm[:n_test].tolist())
train_idx = sorted(perm[n_test:].tolist())

train_files = [case_files[i] for i in train_idx]
test_files  = [case_files[i] for i in test_idx]
train_ids   = [case_ids[i] for i in train_idx]
test_ids    = [case_ids[i] for i in test_idx]

print(f"Train: {len(train_files)} cases | Test: {len(test_files)} cases")
print(f"Test case IDs: {test_ids}")


# =====================================================
# BUILD POD BASIS FROM TRAIN ONLY
# =====================================================

d0 = np.load(train_files[0])
N  = d0["X0"].shape[0]
T  = d0["time"].shape[0]
node_ids = d0["node_ids"]

print(f"\nN = {N} nodes | T = {T} steps")
print("Loading train snapshots ...")

S_train = len(train_files) * T
X = np.empty((3 * N, S_train), dtype=np.float64)
s = 0
for f in train_files:
    d = np.load(f)
    X[:, s:s+T] = d["U"].reshape(T, 3*N).astype(np.float64).T
    s += T

print(f"Snapshot matrix: {X.shape}, {X.nbytes/1e9:.2f} GB")
mean = X.mean(axis=1)
Xc   = X - mean[:, None]

print("SVD via snapshot method ...")
K = Xc.T @ Xc
eigvals, eigvecs = np.linalg.eigh(K)
eigvals = eigvals[::-1]
eigvecs = eigvecs[:, ::-1]
eigvals = np.clip(eigvals, 0.0, None)
sigma   = np.sqrt(eigvals)

tol = sigma.max() * 1e-12
keep = sigma > tol
Phi_full = (Xc @ eigvecs[:, keep]) / sigma[keep][None, :]   # (3N, K)
sigma    = sigma[keep]
energy   = np.cumsum(sigma**2) / np.sum(sigma**2)
print(f"effective rank from train: {len(sigma)}")


# =====================================================
# EDGE DOF INDICES
# =====================================================

node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
edge_node_indices = []
missing = []
for nid in EDGE_NODE_IDS:
    if nid in node_to_idx:
        edge_node_indices.append(node_to_idx[nid])
    else:
        missing.append(nid)
if missing:
    print(f"[warn] {len(missing)} edge node IDs not found in mesh: {missing[:5]}...")

edge_dofs = np.concatenate([[3*i, 3*i+1, 3*i+2] for i in edge_node_indices])
print(f"edge nodes: {len(edge_node_indices)} | edge DOFs: {len(edge_dofs)}")

# Diagonal weights (interleaved x,y,z)
w_diag = np.empty(len(edge_dofs))
w_diag[0::3] = W_XY
w_diag[1::3] = W_XY
w_diag[2::3] = W_Z


# =====================================================
# RECONSTRUCT TEST CASES FOR EACH R
# =====================================================

def reconstruct(U_test, Phi, mean, edge_dofs, w_diag, lam):
    """Given (T,N,3) true displacement, return reconstructed (T,N,3)
    using edges as oracle sensors."""
    T, N, _ = U_test.shape
    Phi_e   = Phi[edge_dofs, :]               # (E, R)
    mean_e  = mean[edge_dofs]
    R       = Phi.shape[1]

    A = (Phi_e.T * w_diag) @ Phi_e + lam * np.eye(R)
    A_inv = np.linalg.inv(A)
    B = Phi_e.T * w_diag                       # (R, E)

    U_pred = np.empty_like(U_test, dtype=np.float64)
    cond_A = np.linalg.cond(A)
    cond_Phi_e = np.linalg.cond(Phi_e)

    for t in range(T):
        u_full_true = U_test[t].reshape(-1)    # (3N,)
        u_e = u_full_true[edge_dofs]
        a = A_inv @ (B @ (u_e - mean_e))
        u_rec = mean + Phi @ a
        U_pred[t] = u_rec.reshape(N, 3)

    return U_pred, cond_A, cond_Phi_e


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


print("\n=== EDGES-ONLY POD ORACLE: sweep over R ===")
results = []
for R in R_SWEEP:
    if R > len(sigma):
        continue
    Phi = Phi_full[:, :R].astype(np.float64)
    e_full_list, e_x_list, e_y_list, e_z_list = [], [], [], []
    cond_A = cond_Phi_e = None
    for f in test_files:
        d = np.load(f)
        U_true = d["U"].astype(np.float64)
        U_pred, cond_A, cond_Phi_e = reconstruct(
            U_true, Phi, mean, edge_dofs, w_diag, LAMBDA_RIDGE
        )
        e_full_list.append(rmse(U_true, U_pred))
        e_x_list.append(rmse(U_true[..., 0], U_pred[..., 0]))
        e_y_list.append(rmse(U_true[..., 1], U_pred[..., 1]))
        e_z_list.append(rmse(U_true[..., 2], U_pred[..., 2]))

    energy_R = float(energy[R-1])
    res = {
        "R": R,
        "energy_pct": 100*energy_R,
        "RMSE_full_mean":  float(np.mean(e_full_list)),
        "RMSE_full_p95":   float(np.percentile(e_full_list, 95)),
        "RMSE_x_mean":     float(np.mean(e_x_list)),
        "RMSE_y_mean":     float(np.mean(e_y_list)),
        "RMSE_z_mean":     float(np.mean(e_z_list)),
        "cond_PhiE":       float(cond_Phi_e),
        "cond_A":          float(cond_A),
    }
    results.append(res)
    print(f"R={R:3d} | E={res['energy_pct']:7.4f}% | "
          f"RMSE full={res['RMSE_full_mean']:.3e} "
          f"(x={res['RMSE_x_mean']:.2e}, y={res['RMSE_y_mean']:.2e}, "
          f"z={res['RMSE_z_mean']:.2e}) | "
          f"κ(Phi_e)={res['cond_PhiE']:.2e}")

with open(OUT_DIR / "edges_only_results.json", "w") as fp:
    json.dump({
        "test_ids": test_ids,
        "train_ids": train_ids,
        "lambda": LAMBDA_RIDGE,
        "W_XY": W_XY, "W_Z": W_Z,
        "results": results,
    }, fp, indent=2)
print(f"\nSaved: {OUT_DIR/'edges_only_results.json'}")


# =====================================================
# FIGURES
# =====================================================

# (1) RMSE vs R, per component
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

Rs    = [r["R"] for r in results]
e_f   = [r["RMSE_full_mean"] for r in results]
e_x   = [r["RMSE_x_mean"]    for r in results]
e_y   = [r["RMSE_y_mean"]    for r in results]
e_z   = [r["RMSE_z_mean"]    for r in results]
conds = [r["cond_PhiE"]      for r in results]

ax[0].semilogy(Rs, e_f, "o-", lw=2, label="full", color="black")
ax[0].semilogy(Rs, e_x, "s-", label="x", alpha=0.8)
ax[0].semilogy(Rs, e_y, "^-", label="y", alpha=0.8)
ax[0].semilogy(Rs, e_z, "v-", label="z", alpha=0.8)
ax[0].set_xlabel("POD modes R")
ax[0].set_ylabel("RMSE (m), test cases")
ax[0].set_title("Edges-only POD oracle: error vs R")
ax[0].grid(True, alpha=0.3)
ax[0].legend()

ax[1].semilogy(Rs, conds, "o-", lw=2, color="darkred")
ax[1].set_xlabel("POD modes R")
ax[1].set_ylabel("κ(Φ_e)")
ax[1].set_title("Conditioning of edge-subset basis")
ax[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(OUT_DIR / "edges_only_rmse_vs_R.png", dpi=150)
plt.close(fig)

# (2) Example reconstruction at best R for one test case (final time step)
R_best = max(Rs, key=lambda R: -dict(zip(Rs, e_f))[R])  # min RMSE
Phi_b  = Phi_full[:, :R_best].astype(np.float64)
example_file = test_files[0]
d = np.load(example_file)
U_true = d["U"].astype(np.float64)
X0     = d["X0"].astype(np.float64)
U_pred, _, _ = reconstruct(U_true, Phi_b, mean, edge_dofs, w_diag, LAMBDA_RIDGE)

t_show = T - 1                                  # final time step
C_true = X0 + U_true[t_show]
C_pred = X0 + U_pred[t_show]
err_per_node = np.linalg.norm(U_true[t_show] - U_pred[t_show], axis=1)

fig = plt.figure(figsize=(15, 5))
ax1 = fig.add_subplot(131, projection="3d")
ax2 = fig.add_subplot(132, projection="3d")
ax3 = fig.add_subplot(133, projection="3d")

ax1.scatter(C_true[:, 0], C_true[:, 1], C_true[:, 2], s=1, c="black")
ax1.set_title(f"TRUE  (case {int(d['case_id'])}, t=final)")

ax2.scatter(C_pred[:, 0], C_pred[:, 1], C_pred[:, 2], s=1, c="steelblue")
ax2.set_title(f"POD reconstruction  (R={R_best})")

sc = ax3.scatter(C_true[:, 0], C_true[:, 1], C_true[:, 2],
                 s=2, c=err_per_node, cmap="viridis")
ax3.set_title("per-node error  ||u_true - u_pred||")
fig.colorbar(sc, ax=ax3, shrink=0.6, label="error (m)")

for a in (ax1, ax2, ax3):
    a.view_init(20, 45)
    a.set_axis_off()

fig.tight_layout()
fig.savefig(OUT_DIR / "edges_only_example_reconstruction.png", dpi=150)
plt.close(fig)

print(f"\nDone. R_best={R_best}")
print(f"  best RMSE_full = {min(e_f):.3e} m")
print(f"  figures saved to {OUT_DIR}")
