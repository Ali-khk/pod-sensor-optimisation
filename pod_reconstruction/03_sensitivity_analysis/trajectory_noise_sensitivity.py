"""
trajectory_noise_sensitivity.py
-------------------------------
How accurate must the trajectory model be?

Given: oracle edges (true values) + noisy trajectory (true + Gaussian noise σ).
Sweep σ from 0 (oracle) up to ~1 cm and measure how reconstruction RMSE
degrades. Compare against the edges-only baseline to identify the
breakeven noise level — i.e. the maximum trajectory error that still beats
not using trajectory at all.

This tells us the *accuracy target* the trajectory model must hit.
"""

import os
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# CONFIG
# =====================================================

CASES_DIR = Path(os.environ.get("POD_DATA_DIR", "data/npz_cases_full"))
OUT_DIR   = Path("outputs") / "traj_noise_sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EDGE_NODE_IDS = [
    4211, 4323, 4328, 4332, 4337, 4342, 4347, 4352, 4357, 4362, 4367,
    4372, 4377, 4382, 4387, 4213, 4212,
    4396, 4401, 4406, 4411, 4416, 4421, 4426, 4431, 4436, 4441, 4446,
    4451, 4456, 4461, 4214, 4314, 4309, 4305, 4300, 4295, 4290, 4285,
    4280, 4275, 4270, 4265, 4260, 4255, 4250, 4245, 4240, 4235, 4230,
    4225, 4220, 4469, 4474, 4479, 4484, 4489, 4494, 4499, 4504, 4509,
    4514, 4519, 4524, 4529, 4534, 4539, 4541, 4546, 4551, 4556, 4561, 4566,
]

TOOL_ORIGIN = np.array([0.0, 0.0, 0.0])
K_NEAREST   = 10
ACTIVITY_THRESHOLD = 50

R_FOR_RECON  = 30
LAMBDA_RIDGE = 1e-8

TEST_FRACTION = 0.20
RANDOM_SEED   = 42

# Noise levels (meters of std. dev. on each component, isotropic Gaussian)
SIGMA_LEVELS  = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
N_TRIALS      = 10        # average over trials to remove noise of the noise


# =====================================================
# LOAD & SPLIT
# =====================================================

case_files = sorted(CASES_DIR.glob("case_*.npz"),
                    key=lambda p: int(p.stem.split("_")[1]))
rng = np.random.RandomState(RANDOM_SEED)
perm = rng.permutation(len(case_files))
n_test = int(len(case_files)*TEST_FRACTION)
test_files  = [case_files[i] for i in sorted(perm[:n_test].tolist())]
train_files = [case_files[i] for i in sorted(perm[n_test:].tolist())]

d0 = np.load(train_files[0])
N  = d0["X0"].shape[0]; T = d0["time"].shape[0]
node_ids = d0["node_ids"]
node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
edge_id_set = set(int(x) for x in EDGE_NODE_IDS)

# Trajectory identification
traj_counts = np.zeros(N, dtype=int)
for f in case_files:
    d = np.load(f)
    for t in range(T):
        deformed_xy = d["X0"][:, :2] + d["U"][t, :, :2]
        dists = np.linalg.norm(deformed_xy - TOOL_ORIGIN[:2], axis=1)
        knn   = np.argsort(dists)[:K_NEAREST]
        traj_counts[knn] += 1
traj_indices = np.where(traj_counts >= ACTIVITY_THRESHOLD)[0]
traj_indices = np.array([gi for gi in traj_indices
                         if int(node_ids[gi]) not in edge_id_set])
edge_indices = np.array([node_to_idx[i] for i in EDGE_NODE_IDS
                         if i in node_to_idx])
print(f"edges={len(edge_indices)}  traj={len(traj_indices)}")

# POD
print("Building POD basis ...")
S = len(train_files)*T
X = np.empty((3*N, S), dtype=np.float64); s = 0
for f in train_files:
    d = np.load(f)
    X[:, s:s+T] = d["U"].reshape(T, 3*N).astype(np.float64).T
    s += T
mean_pod = X.mean(axis=1); Xc = X - mean_pod[:, None]
K_mat = Xc.T @ Xc
ev, evec = np.linalg.eigh(K_mat)
ev = ev[::-1]; evec = evec[:, ::-1]
ev = np.clip(ev, 0.0, None); sig = np.sqrt(ev)
tol = sig.max()*1e-12; keep = sig > tol
Phi_full = (Xc @ evec[:, keep]) / sig[keep][None, :]
sig = sig[keep]

R = R_FOR_RECON
Phi = Phi_full[:, :R].astype(np.float64)

def dofs(ix): return np.concatenate([[3*i, 3*i+1, 3*i+2] for i in ix])
edge_dofs = dofs(edge_indices)
traj_dofs = dofs(traj_indices)
both_dofs = np.concatenate([edge_dofs, traj_dofs])

# Pre-compute reconstruction operators for both sensor sets
def build_op(sensor_dofs):
    Phi_s = Phi[sensor_dofs, :]
    mean_s = mean_pod[sensor_dofs]
    A = Phi_s.T @ Phi_s + LAMBDA_RIDGE * np.eye(R)
    A_inv = np.linalg.inv(A)
    return Phi_s, mean_s, A_inv

Phi_s_edge, mean_s_edge, A_inv_edge = build_op(edge_dofs)
Phi_s_both, mean_s_both, A_inv_both = build_op(both_dofs)

def rec(u_s, Phi_s, mean_s, A_inv):
    """u_s: (T, n_sens); returns (T, N, 3)."""
    rhs = (u_s - mean_s) @ Phi_s   # (T, R)
    a   = rhs @ A_inv.T            # (T, R)
    U   = (a @ Phi.T) + mean_pod   # (T, 3N)
    return U.reshape(u_s.shape[0], N, 3)

def rmse(a, b): return float(np.sqrt(np.mean((a-b)**2)))


# =====================================================
# SENSITIVITY SWEEP
# =====================================================

results = []
rng_noise = np.random.RandomState(2026)

# Pre-extract sensor data per test case
test_data = []
for f in test_files:
    d = np.load(f)
    U_true = d["U"].astype(np.float64)
    u_edge = U_true.reshape(T, 3*N)[:, edge_dofs].copy()
    u_traj = U_true.reshape(T, 3*N)[:, traj_dofs].copy()
    test_data.append((U_true, u_edge, u_traj))

# Edges-only baseline (no noise dependence; compute once)
e_edge_only = []
for U_true, u_edge, _ in test_data:
    U_rec = rec(u_edge, Phi_s_edge, mean_s_edge, A_inv_edge)
    e_edge_only.append([
        rmse(U_true, U_rec),
        rmse(U_true[..., 0], U_rec[..., 0]),
        rmse(U_true[..., 1], U_rec[..., 1]),
        rmse(U_true[..., 2], U_rec[..., 2]),
    ])
e_edge_only = np.array(e_edge_only).mean(0)
print(f"\nEdges-only baseline (oracle): "
      f"full={e_edge_only[0]:.3e}  x={e_edge_only[1]:.3e}  "
      f"y={e_edge_only[2]:.3e}  z={e_edge_only[3]:.3e}")

print("\nSweep over trajectory-noise sigma (uniform isotropic Gaussian) ...")
print(f"{'sigma (m)':>10s} {'full RMSE':>11s} {'X RMSE':>11s} "
      f"{'Y RMSE':>11s} {'Z RMSE':>11s} {'vs edges-only':>15s}")

for sigma in SIGMA_LEVELS:
    trial_errs = []
    for trial in range(N_TRIALS):
        case_errs = []
        for U_true, u_edge, u_traj in test_data:
            noise = rng_noise.standard_normal(u_traj.shape) * sigma
            u_traj_noisy = u_traj + noise
            u_s = np.concatenate([u_edge, u_traj_noisy], axis=1)
            U_rec = rec(u_s, Phi_s_both, mean_s_both, A_inv_both)
            case_errs.append([
                rmse(U_true, U_rec),
                rmse(U_true[..., 0], U_rec[..., 0]),
                rmse(U_true[..., 1], U_rec[..., 1]),
                rmse(U_true[..., 2], U_rec[..., 2]),
            ])
        trial_errs.append(np.mean(case_errs, axis=0))
    means = np.mean(trial_errs, axis=0)
    stds  = np.std(trial_errs, axis=0)
    ratio = means[0] / e_edge_only[0]   # >1 worse than edges-only
    print(f"{sigma:10.1e} {means[0]:11.3e} {means[1]:11.3e} "
          f"{means[2]:11.3e} {means[3]:11.3e} {ratio:15.2f}x")
    results.append({
        "sigma": sigma,
        "RMSE_full_mean": float(means[0]),
        "RMSE_full_std":  float(stds[0]),
        "RMSE_x":         float(means[1]),
        "RMSE_y":         float(means[2]),
        "RMSE_z":         float(means[3]),
        "ratio_vs_edges_only": float(ratio),
    })


# =====================================================
# FIND BREAKEVEN
# =====================================================

# Linear interpolation in log-log to find sigma where RMSE_full == e_edge_only[0]
sigmas = np.array([r["sigma"] for r in results])
rmses  = np.array([r["RMSE_full_mean"] for r in results])
mask = sigmas > 0
if (rmses[mask] > e_edge_only[0]).any() and (rmses[mask] < e_edge_only[0]).any():
    s_log = np.log10(sigmas[mask])
    r_log = np.log10(rmses[mask])
    target = np.log10(e_edge_only[0])
    # Find adjacent points crossing the target
    breakeven = None
    for i in range(len(s_log)-1):
        if (r_log[i] - target) * (r_log[i+1] - target) <= 0:
            f = (target - r_log[i]) / (r_log[i+1] - r_log[i])
            breakeven = 10**(s_log[i] + f * (s_log[i+1] - s_log[i]))
            break
    if breakeven:
        print(f"\nBREAKEVEN sigma (where edges+noisy_traj ≈ edges-only): "
              f"{breakeven:.2e} m  ({breakeven*1000:.2f} mm)")
else:
    breakeven = None


# =====================================================
# FIGURES
# =====================================================

fig, ax = plt.subplots(figsize=(8.5, 5.5))
positive_sigmas = sigmas[1:]
m_full = np.array([r["RMSE_full_mean"] for r in results[1:]])
m_z    = np.array([r["RMSE_z"]         for r in results[1:]])
s_full = np.array([r["RMSE_full_std"]  for r in results[1:]])

ax.loglog(positive_sigmas, m_full, "o-", lw=2, label="full RMSE")
ax.loglog(positive_sigmas, m_z, "s-", lw=2, label="Z RMSE", alpha=0.8)
ax.fill_between(positive_sigmas, m_full-s_full, m_full+s_full, alpha=0.2)

# Oracle reference (sigma=0)
oracle_full = results[0]["RMSE_full_mean"]
ax.axhline(oracle_full, color="green", ls=":", lw=1.5,
           label=f"oracle (σ=0): {oracle_full*1000:.2f} mm")
ax.axhline(e_edge_only[0], color="red", ls="--", lw=1.5,
           label=f"edges-only: {e_edge_only[0]*1000:.2f} mm")

# Where current MLP sits (rough)
mlp_traj_rmse = 3.6e-3   # from our earlier run
ax.axvline(mlp_traj_rmse, color="orange", ls="-.", lw=1.5,
           label=f"current MLP: σ ≈ {mlp_traj_rmse*1000:.2f} mm")

if breakeven:
    ax.axvline(breakeven, color="purple", ls="-.", lw=1.5, alpha=0.7,
               label=f"breakeven: σ ≈ {breakeven*1000:.2f} mm")

ax.set_xlabel("trajectory noise σ (m)")
ax.set_ylabel("full-field reconstruction RMSE (m)")
ax.set_title("How accurate must the trajectory model be?\n"
             "edges (oracle) + trajectory (true + Gaussian noise σ)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(OUT_DIR / "noise_sensitivity.png", dpi=150)
plt.close(fig)

with open(OUT_DIR / "results.json", "w") as fp:
    json.dump({
        "n_traj_nodes":          int(len(traj_indices)),
        "R":                     int(R),
        "edges_only_RMSE":       float(e_edge_only[0]),
        "oracle_RMSE":           float(results[0]["RMSE_full_mean"]),
        "breakeven_sigma":       breakeven,
        "sweep":                 results,
    }, fp, indent=2)
print(f"\nSaved: {OUT_DIR/'noise_sensitivity.png'}")
print(f"Saved: {OUT_DIR/'results.json'}")
