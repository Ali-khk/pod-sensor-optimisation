"""
final_paper_results.py
----------------------
Generates the complete set of clean, paper-ready figures and tables for the
edges-only POD reconstruction pipeline with trajectory work framed as analysis.

Produces in OUT_DIR:
  fig01_singular_value_decay.png    -- POD energy / mode justification (R)
  fig02_rmse_vs_R.png               -- error sweep, edges-only oracle
  fig03_per_node_error_map.png      -- where residual error concentrates
  fig04_noise_sensitivity.png       -- accuracy target for trajectory
  fig05_input_ambiguity.png         -- same cone angles, different outcomes
  fig06_per_case_rmse.png           -- final reconstruction quality per test case
  table01_results_summary.json      -- numbers for the paper
  gifs/                              -- best / median / worst case animations
"""

import os
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# =====================================================
# CONFIG
# =====================================================

CASES_DIR = Path(os.environ.get("POD_DATA_DIR", "data/npz_cases_full"))
OUT_DIR   = Path("outputs") / "paper_results"
GIF_DIR   = OUT_DIR / "gifs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GIF_DIR.mkdir(parents=True, exist_ok=True)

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
K_NEAREST = 10
ACTIVITY_THRESHOLD = 50

R_HEADLINE   = 15        # chosen rank for the main reported result
LAMBDA_RIDGE = 1e-8
R_SWEEP      = [3, 5, 7, 10, 12, 15, 18, 20, 25, 30]

TEST_FRACTION = 0.20
RANDOM_SEED   = 42

GIF_FPS = 5

# =====================================================
# LOAD CASES, SPLIT
# =====================================================

case_files = sorted(CASES_DIR.glob("case_*.npz"),
                    key=lambda p: int(p.stem.split("_")[1]))
rng = np.random.RandomState(RANDOM_SEED)
perm = rng.permutation(len(case_files))
n_test = int(len(case_files)*TEST_FRACTION)
test_files  = [case_files[i] for i in sorted(perm[:n_test].tolist())]
train_files = [case_files[i] for i in sorted(perm[n_test:].tolist())]

d0 = np.load(case_files[0])
N, T = d0["X0"].shape[0], d0["time"].shape[0]
node_ids = d0["node_ids"]
node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
X0_ref = d0["X0"]
print(f"N nodes = {N} | T steps = {T}")
print(f"train cases = {len(train_files)} | test cases = {len(test_files)}")

edge_indices = np.array([node_to_idx[i] for i in EDGE_NODE_IDS
                         if i in node_to_idx])
print(f"edge nodes = {len(edge_indices)}")

# Trajectory identification (for the figures only; not used in main pipeline)
edge_id_set = set(EDGE_NODE_IDS)
traj_counts = np.zeros(N, dtype=int)
for f in case_files:
    d = np.load(f)
    for t in range(T):
        dxy = d["X0"][:, :2] + d["U"][t, :, :2]
        knn = np.argsort(np.linalg.norm(dxy - TOOL_ORIGIN[:2], axis=1))[:K_NEAREST]
        traj_counts[knn] += 1
traj_indices = np.where(traj_counts >= ACTIVITY_THRESHOLD)[0]
traj_indices = np.array([gi for gi in traj_indices
                         if int(node_ids[gi]) not in edge_id_set])
print(f"trajectory nodes (activity ≥ {ACTIVITY_THRESHOLD}): {len(traj_indices)}")


# =====================================================
# BUILD POD BASIS FROM TRAIN
# =====================================================

print("\nBuilding POD basis from train cases ...")
S = len(train_files) * T
Xsnap = np.empty((3*N, S), dtype=np.float64); s = 0
for f in train_files:
    d = np.load(f)
    Xsnap[:, s:s+T] = d["U"].reshape(T, 3*N).astype(np.float64).T
    s += T
mean_pod = Xsnap.mean(axis=1)
Xc = Xsnap - mean_pod[:, None]
K_mat = Xc.T @ Xc
ev, evec = np.linalg.eigh(K_mat)
ev = ev[::-1]; evec = evec[:, ::-1]
ev = np.clip(ev, 0.0, None); sigma = np.sqrt(ev)
tol = sigma.max()*1e-12; keep = sigma > tol
Phi_full = (Xc @ evec[:, keep]) / sigma[keep][None, :]
sigma = sigma[keep]
energy = np.cumsum(sigma**2) / np.sum(sigma**2)

print(f"effective rank = {len(sigma)}")
for tgt in [0.90, 0.95, 0.99, 0.999, 0.9999, 0.99999]:
    r = int(np.searchsorted(energy, tgt) + 1)
    print(f"  R for {tgt*100:7.4f}% energy: {r:3d}")


# =====================================================
# RECONSTRUCTION FUNCTIONS
# =====================================================

def dofs(ix):
    return np.concatenate([[3*i, 3*i+1, 3*i+2] for i in ix])
edge_dofs = dofs(edge_indices)

def build_op(Phi, sensor_dofs, lam=LAMBDA_RIDGE):
    Phi_s = Phi[sensor_dofs, :]
    mean_s = mean_pod[sensor_dofs]
    R = Phi.shape[1]
    A = Phi_s.T @ Phi_s + lam * np.eye(R)
    A_inv = np.linalg.inv(A)
    return Phi_s, mean_s, A_inv

def reconstruct(Phi, U_test, sensor_dofs, lam=LAMBDA_RIDGE):
    Phi_s, mean_s, A_inv = build_op(Phi, sensor_dofs, lam)
    Tt = U_test.shape[0]
    u_full = U_test.reshape(Tt, -1)
    u_s = u_full[:, sensor_dofs]
    rhs = (u_s - mean_s) @ Phi_s
    a = rhs @ A_inv.T
    U_rec = (a @ Phi.T) + mean_pod
    return U_rec.reshape(Tt, N, 3), float(np.linalg.cond(Phi_s))

def rmse(a, b): return float(np.sqrt(np.mean((a-b)**2)))


# =====================================================
# FIG 1: SINGULAR VALUE DECAY  (justify R)
# =====================================================

print("\n--- FIG 1: singular value decay ---")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

axes[0].semilogy(np.arange(1, len(sigma)+1), sigma, ".-", color="steelblue")
axes[0].axvline(R_HEADLINE, color="red", ls="--", lw=1.5,
                label=f"R = {R_HEADLINE} (used)")
axes[0].set_xlabel("mode index")
axes[0].set_ylabel("singular value σ")
axes[0].set_title("(a) Singular value decay")
axes[0].set_xlim(0, 60)
axes[0].grid(True, alpha=0.3); axes[0].legend()

axes[1].plot(np.arange(1, len(energy)+1), 100*energy, ".-", color="darkgreen")
axes[1].axvline(R_HEADLINE, color="red", ls="--", lw=1.5,
                label=f"R = {R_HEADLINE}: {100*energy[R_HEADLINE-1]:.4f}%")
axes[1].axhline(99.0, color="orange", ls=":", lw=1, alpha=0.6)
axes[1].axhline(99.9, color="red", ls=":", lw=1, alpha=0.6)
axes[1].set_xlabel("mode index")
axes[1].set_ylabel("cumulative energy (%)")
axes[1].set_title("(b) Captured energy")
axes[1].set_xlim(0, 60)
axes[1].set_ylim(83, 100.05)
axes[1].grid(True, alpha=0.3); axes[1].legend()

fig.suptitle("POD basis spectrum (130 cases × 21 timesteps, ~2,700 snapshots)",
             y=1.02, fontsize=12)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig01_singular_value_decay.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)


# =====================================================
# FIG 2: RMSE vs R (edges-only oracle sweep)
# =====================================================

print("--- FIG 2: RMSE vs R ---")
results_by_R = []
for R in R_SWEEP:
    if R > len(sigma): continue
    Phi = Phi_full[:, :R].astype(np.float64)
    ef, ex, ey, ez = [], [], [], []
    cond_phi = None
    for f in test_files:
        d = np.load(f)
        U_true = d["U"].astype(np.float64)
        U_rec, cond_phi = reconstruct(Phi, U_true, edge_dofs)
        ef.append(rmse(U_true, U_rec))
        ex.append(rmse(U_true[..., 0], U_rec[..., 0]))
        ey.append(rmse(U_true[..., 1], U_rec[..., 1]))
        ez.append(rmse(U_true[..., 2], U_rec[..., 2]))
    results_by_R.append({
        "R": R,
        "energy_pct":  100*float(energy[R-1]),
        "RMSE_full": float(np.mean(ef)),
        "RMSE_x":    float(np.mean(ex)),
        "RMSE_y":    float(np.mean(ey)),
        "RMSE_z":    float(np.mean(ez)),
        "RMSE_full_std":  float(np.std(ef)),
        "cond_PhiE": cond_phi,
    })
    print(f"R={R:3d}: full={results_by_R[-1]['RMSE_full']*1000:.3f} mm  "
          f"z={results_by_R[-1]['RMSE_z']*1000:.3f} mm  "
          f"κ={cond_phi:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
Rs = [r["R"] for r in results_by_R]
ax = axes[0]
ax.semilogy(Rs, [r["RMSE_full"]*1000 for r in results_by_R], "ko-", lw=2,
            label="full", ms=7)
ax.semilogy(Rs, [r["RMSE_x"]*1000    for r in results_by_R], "s-", color="C0",
            label="x", alpha=0.85)
ax.semilogy(Rs, [r["RMSE_y"]*1000    for r in results_by_R], "^-", color="C1",
            label="y", alpha=0.85)
ax.semilogy(Rs, [r["RMSE_z"]*1000    for r in results_by_R], "v-", color="C2",
            label="z", alpha=0.85)
ax.axvline(R_HEADLINE, color="red", ls="--", lw=1, alpha=0.6)
ax.set_xlabel("POD modes R")
ax.set_ylabel("RMSE on test set (mm)")
ax.set_title("(a) Reconstruction error vs basis rank")
ax.grid(True, which="both", alpha=0.3); ax.legend()

ax = axes[1]
ax.semilogy(Rs, [r["cond_PhiE"] for r in results_by_R], "o-", color="darkred",
            lw=2, ms=7)
ax.axvline(R_HEADLINE, color="red", ls="--", lw=1, alpha=0.6)
ax.set_xlabel("POD modes R")
ax.set_ylabel("κ(Φ_e)")
ax.set_title("(b) Conditioning of edge-restricted basis")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig02_rmse_vs_R.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# =====================================================
# FIG 3: PER-NODE ERROR MAP at R_HEADLINE
# =====================================================

print(f"--- FIG 3: per-node error map at R={R_HEADLINE} ---")
Phi_main = Phi_full[:, :R_HEADLINE].astype(np.float64)
per_node_err_accum = np.zeros(N)
for f in test_files:
    d = np.load(f)
    U_true = d["U"].astype(np.float64)
    U_rec, _ = reconstruct(Phi_main, U_true, edge_dofs)
    err_t = np.linalg.norm(U_true - U_rec, axis=2)        # (T, N)
    per_node_err_accum += err_t.max(axis=0)
per_node_err_mean = per_node_err_accum / len(test_files)  # (N,)

fig, ax = plt.subplots(figsize=(8.5, 4.2))
sc = ax.scatter(X0_ref[:, 0], X0_ref[:, 1],
                c=per_node_err_mean*1000, s=5, cmap="viridis")
ax.scatter(X0_ref[edge_indices, 0], X0_ref[edge_indices, 1],
           s=12, marker="o", edgecolors="red", facecolors="none",
           linewidths=0.7, label=f"edge sensors (N={len(edge_indices)})")
ax.scatter(X0_ref[traj_indices, 0], X0_ref[traj_indices, 1],
           s=12, marker="s", edgecolors="magenta", facecolors="none",
           linewidths=0.7,
           label=f"potential trajectory sensors (N={len(traj_indices)})")
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
ax.set_aspect("equal")
ax.set_title(f"Per-node mean of max-over-time reconstruction error\n"
             f"edges-only, R={R_HEADLINE}, mean over 26 test cases")
fig.colorbar(sc, ax=ax, label="error (mm)")
ax.legend(loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig03_per_node_error_map.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)


# =====================================================
# FIG 4: NOISE SENSITIVITY (defines trajectory accuracy target)
# =====================================================

print("--- FIG 4: trajectory noise sensitivity ---")
SIGMA_LEVELS = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 5.7e-4, 1e-3, 3e-3, 1e-2]
N_TRIALS = 8
traj_dofs = dofs(traj_indices)
both_dofs = np.concatenate([edge_dofs, traj_dofs])
Phi_main_ed = Phi_main           # reuse R=15 basis
# Use R=30 for the noise-sensitivity experiment so we can see both-sensors benefit
Phi_ns = Phi_full[:, :30].astype(np.float64)

# edges-only baseline (R=30 for fair comparison)
Phi_s_e, mean_s_e, A_inv_e = build_op(Phi_ns, edge_dofs)
e_edge_only = []
for f in test_files:
    d = np.load(f)
    U_true = d["U"].astype(np.float64)
    u_s = U_true.reshape(T, -1)[:, edge_dofs]
    rhs = (u_s - mean_s_e) @ Phi_s_e
    a = rhs @ A_inv_e.T
    U_rec = ((a @ Phi_ns.T) + mean_pod).reshape(T, N, 3)
    e_edge_only.append(rmse(U_true, U_rec))
e_edge_only_mean = float(np.mean(e_edge_only))

# edges + noisy trajectory
Phi_s_b, mean_s_b, A_inv_b = build_op(Phi_ns, both_dofs)
rng_n = np.random.RandomState(2026)
ns_results = []
for sigma in SIGMA_LEVELS:
    trial_errs = []
    for _ in range(N_TRIALS):
        case_errs = []
        for f in test_files:
            d = np.load(f)
            U_true = d["U"].astype(np.float64)
            uf = U_true.reshape(T, -1)
            u_e = uf[:, edge_dofs]
            u_t = uf[:, traj_dofs]
            u_t_noisy = u_t + rng_n.standard_normal(u_t.shape) * sigma
            u_s = np.concatenate([u_e, u_t_noisy], axis=1)
            rhs = (u_s - mean_s_b) @ Phi_s_b
            a = rhs @ A_inv_b.T
            U_rec = ((a @ Phi_ns.T) + mean_pod).reshape(T, N, 3)
            case_errs.append(rmse(U_true, U_rec))
        trial_errs.append(np.mean(case_errs))
    ns_results.append({"sigma": sigma,
                       "rmse_mean": float(np.mean(trial_errs)),
                       "rmse_std":  float(np.std(trial_errs))})
    print(f"  σ={sigma:.1e}: RMSE={ns_results[-1]['rmse_mean']*1000:.3f} mm")

# Find breakeven via log-log interp
sigmas = np.array([r["sigma"] for r in ns_results])
rmses  = np.array([r["rmse_mean"] for r in ns_results])
mask = sigmas > 0
s_log, r_log = np.log10(sigmas[mask]), np.log10(rmses[mask])
target = np.log10(e_edge_only_mean)
breakeven = None
for i in range(len(s_log)-1):
    if (r_log[i] - target) * (r_log[i+1] - target) <= 0:
        f_ = (target - r_log[i]) / (r_log[i+1] - r_log[i])
        breakeven = 10**(s_log[i] + f_ * (s_log[i+1] - s_log[i]))
        break

fig, ax = plt.subplots(figsize=(8, 5))
ps = sigmas[1:]
rr = rmses[1:]
ax.loglog(ps*1000, rr*1000, "o-", color="steelblue", lw=2, ms=7,
          label="edges + noisy trajectory")
oracle_full = ns_results[0]["rmse_mean"]
ax.axhline(oracle_full*1000, color="green", ls=":", lw=1.5,
           label=f"oracle (σ=0): {oracle_full*1000:.2f} mm")
ax.axhline(e_edge_only_mean*1000, color="red", ls="--", lw=1.5,
           label=f"edges only: {e_edge_only_mean*1000:.2f} mm")
if breakeven:
    ax.axvline(breakeven*1000, color="purple", ls="-.", lw=1.5,
               label=f"breakeven: σ ≈ {breakeven*1000:.2f} mm")
ax.set_xlabel("trajectory sensor noise σ (mm)")
ax.set_ylabel("full-field reconstruction RMSE (mm)")
ax.set_title("Required trajectory accuracy for sensor augmentation to help\n"
             "edges (oracle) + trajectory (true + Gaussian noise σ); R=30")
ax.grid(True, which="both", alpha=0.3)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig04_noise_sensitivity.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)


# =====================================================
# FIG 5: INPUT AMBIGUITY (same cones, different outcomes)
# =====================================================

print("--- FIG 5: input ambiguity ---")
# For each case, compute (|theta_L|_final, |theta_R|_final, max |U_y|)
finals = []
node_global_probe = traj_indices[np.argmin(np.abs(X0_ref[traj_indices, 0] - 0.05))]
for f in case_files:
    d = np.load(f)
    finals.append((
        int(d["case_id"]),
        abs(d["angles"][-1, 0]),
        abs(d["angles"][-1, 1]),
        d["U"][-1, node_global_probe, 1] * 1000,  # u_y final for probe node, mm
        d["U"][-1, node_global_probe, 0] * 1000,
    ))
finals = np.array(finals)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ax = axes[0]
sc = ax.scatter(finals[:, 1], finals[:, 2], c=finals[:, 3], cmap="RdBu_r",
                s=35, edgecolors="k", linewidths=0.3, vmin=-150, vmax=150)
ax.set_xlabel("|θ_L| at final time (deg)")
ax.set_ylabel("|θ_R| at final time (deg)")
ax.set_title("(a) Each point = one simulation\n"
             "color = u_y of probe node at end (mm)")
fig.colorbar(sc, ax=ax, label="u_y final (mm)")
ax.grid(True, alpha=0.3)

# Highlight a band of cone angles to show spread
band = (finals[:, 1] > 268) & (finals[:, 1] < 273) & \
       (finals[:, 2] > 268) & (finals[:, 2] < 275)
ax.scatter(finals[band, 1], finals[band, 2], s=50, edgecolors="lime",
           facecolors="none", linewidths=1.6, label="highlighted band")
ax.legend(loc="upper left", fontsize=9)

ax = axes[1]
ax.hist(finals[band, 3], bins=15, color="tab:orange", edgecolor="black")
ax.set_xlabel("u_y of probe node at final time (mm)")
ax.set_ylabel("# of cases in band")
ax.set_title(f"(b) Spread within ≈ ±2° band\n"
             f"{int(band.sum())} cases, range = {finals[band, 3].max()-finals[band, 3].min():.0f} mm")
ax.grid(True, alpha=0.3)
fig.suptitle("Cone-angle inputs alone do not determine trajectory outcome",
             y=1.02, fontsize=12)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig05_input_ambiguity.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)


# =====================================================
# FIG 6: PER-CASE RMSE (final results, edges-only, R=R_HEADLINE)
# =====================================================

print(f"--- FIG 6: per-case RMSE at R={R_HEADLINE} ---")
per_case = []
for f in test_files:
    d = np.load(f)
    U_true = d["U"].astype(np.float64)
    U_rec, _ = reconstruct(Phi_main, U_true, edge_dofs)
    per_case.append({
        "case_id":     int(d["case_id"]),
        "RMSE_full":   rmse(U_true, U_rec),
        "RMSE_x":      rmse(U_true[..., 0], U_rec[..., 0]),
        "RMSE_y":      rmse(U_true[..., 1], U_rec[..., 1]),
        "RMSE_z":      rmse(U_true[..., 2], U_rec[..., 2]),
        "peak_per_node": float(np.linalg.norm(U_true - U_rec, axis=2).max()),
    })

per_case_sorted = sorted(per_case, key=lambda r: r["RMSE_full"])
ids = [r["case_id"] for r in per_case_sorted]
xs = np.arange(len(ids))

fig, ax = plt.subplots(figsize=(13, 4.5))
ax.bar(xs - 0.20, [r["RMSE_full"]*1000 for r in per_case_sorted],
       width=0.20, color="black", label="full")
ax.bar(xs - 0.0,  [r["RMSE_x"]*1000    for r in per_case_sorted],
       width=0.20, color="C0", label="x")
ax.bar(xs + 0.20, [r["RMSE_y"]*1000    for r in per_case_sorted],
       width=0.20, color="C1", label="y")
ax.bar(xs + 0.40, [r["RMSE_z"]*1000    for r in per_case_sorted],
       width=0.20, color="C2", label="z")
ax.set_xticks(xs); ax.set_xticklabels(ids, rotation=45, fontsize=8)
ax.set_xlabel("test case ID (sorted by full RMSE)")
ax.set_ylabel("RMSE (mm)")
ax.set_title(f"Edges-only POD reconstruction (R={R_HEADLINE}) on 26 held-out test cases")
ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "fig06_per_case_rmse.png", dpi=150,
            bbox_inches="tight")
plt.close(fig)


# =====================================================
# GIFs: best / median / worst on edges-only pipeline
# =====================================================

print("\nGenerating animations ...")
picks = [(per_case_sorted[0], "best"),
         (per_case_sorted[len(per_case_sorted)//2], "median"),
         (per_case_sorted[-1], "worst")]

def animate_case(case_id, label):
    f = [ff for ff in test_files if int(np.load(ff)["case_id"]) == case_id][0]
    d = np.load(f)
    U_true = d["U"].astype(np.float64)
    U_pred, _ = reconstruct(Phi_main, U_true, edge_dofs)
    X0c = d["X0"]; time = d["time"]

    all_true = np.stack([X0c + U_true[t] for t in range(T)], axis=0)
    all_pred = np.stack([X0c + U_pred[t] for t in range(T)], axis=0)
    mn = np.minimum(all_true.reshape(-1,3).min(0), all_pred.reshape(-1,3).min(0))
    mx = np.maximum(all_true.reshape(-1,3).max(0), all_pred.reshape(-1,3).max(0))
    ctr = (mn+mx)/2; half = (mx-mn).max()/2 * 1.05
    lims = np.stack([ctr-half, ctr+half], axis=1)

    fig = plt.figure(figsize=(13, 5.5))
    def upd(frame):
        fig.clf()
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        Pt = X0c + U_true[frame]; Pp = X0c + U_pred[frame]
        ax1.scatter(Pt[:,0], Pt[:,1], Pt[:,2], s=1.5, c=Pt[:,2],
                    cmap="viridis", vmin=lims[2,0], vmax=lims[2,1])
        ax2.scatter(Pp[:,0], Pp[:,1], Pp[:,2], s=1.5, c=Pp[:,2],
                    cmap="viridis", vmin=lims[2,0], vmax=lims[2,1])
        ax1.set_title("Actual (True)", fontsize=12)
        ax2.set_title(f"Predicted (edges-only POD, R={R_HEADLINE})", fontsize=12)
        fig.suptitle(f"Case {case_id}  |  t = {float(time[frame]):.2f} s   "
                     f"|  {label}",
                     fontsize=11, y=0.98)
        for ax in (ax1, ax2):
            ax.set_xlim(lims[0]); ax.set_ylim(lims[1]); ax.set_zlim(lims[2])
            ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
            try: ax.set_box_aspect((1,1,1))
            except Exception: pass
            ax.view_init(elev=22, azim=-60)
        return []

    anim = FuncAnimation(fig, upd, frames=T, interval=200, blit=False)
    path = GIF_DIR / f"case_{case_id}_{label}.gif"
    anim.save(path, writer=PillowWriter(fps=GIF_FPS))
    plt.close(fig)
    print(f"  saved: {path.name}")
    return str(path)

gif_paths = []
for rec, label in picks:
    gif_paths.append(animate_case(rec["case_id"], label))


# =====================================================
# SUMMARY TABLE
# =====================================================

summary = {
    "data": {
        "n_train_cases":  len(train_files),
        "n_test_cases":   len(test_files),
        "n_nodes":        int(N),
        "n_timesteps":    int(T),
        "n_snapshots":    int(len(train_files)*T),
        "n_edge_sensors": int(len(edge_indices)),
        "n_potential_traj_sensors": int(len(traj_indices)),
    },
    "POD_spectrum": {
        "modes_for_99pct":      int(np.searchsorted(energy, 0.99) + 1),
        "modes_for_99.9pct":    int(np.searchsorted(energy, 0.999) + 1),
        "modes_for_99.99pct":   int(np.searchsorted(energy, 0.9999) + 1),
        "modes_for_99.999pct":  int(np.searchsorted(energy, 0.99999) + 1),
        "energy_at_R_headline": float(energy[R_HEADLINE-1]),
    },
    "headline_result": {
        "R": R_HEADLINE,
        "mean_RMSE_full_mm":  float(np.mean([r["RMSE_full"]*1000 for r in per_case])),
        "mean_RMSE_x_mm":     float(np.mean([r["RMSE_x"]*1000    for r in per_case])),
        "mean_RMSE_y_mm":     float(np.mean([r["RMSE_y"]*1000    for r in per_case])),
        "mean_RMSE_z_mm":     float(np.mean([r["RMSE_z"]*1000    for r in per_case])),
        "median_RMSE_full_mm":  float(np.median([r["RMSE_full"]*1000 for r in per_case])),
        "worst_RMSE_full_mm": float(np.max([r["RMSE_full"]*1000 for r in per_case])),
        "best_RMSE_full_mm":  float(np.min([r["RMSE_full"]*1000 for r in per_case])),
        "mean_peak_per_node_mm": float(np.mean([r["peak_per_node"]*1000 for r in per_case])),
    },
    "trajectory_analysis": {
        "breakeven_sigma_mm":      None if breakeven is None else float(breakeven*1000),
        "oracle_with_traj_mm":     float(oracle_full*1000),
        "edges_only_baseline_mm":  float(e_edge_only_mean*1000),
        "ambiguity_max_uy_spread_mm_in_band":
            float(finals[band, 3].max() - finals[band, 3].min()),
        "ambiguity_n_cases_in_band": int(band.sum()),
    },
    "per_case": per_case,
    "results_by_R": results_by_R,
    "noise_sweep": ns_results,
    "gifs": gif_paths,
}
with open(OUT_DIR / "table01_results_summary.json", "w") as fp:
    json.dump(summary, fp, indent=2)

print("\n=" * 60)
print("HEADLINE NUMBERS")
print("=" * 60)
print(f"R = {R_HEADLINE} modes  ({100*energy[R_HEADLINE-1]:.4f}% energy)")
print(f"Mean full-field RMSE over 26 test cases : "
      f"{summary['headline_result']['mean_RMSE_full_mm']:.3f} mm")
print(f"  median: {summary['headline_result']['median_RMSE_full_mm']:.3f} mm")
print(f"  best  : {summary['headline_result']['best_RMSE_full_mm']:.3f} mm")
print(f"  worst : {summary['headline_result']['worst_RMSE_full_mm']:.3f} mm")
print(f"By component (mean): x={summary['headline_result']['mean_RMSE_x_mm']:.3f}, "
      f"y={summary['headline_result']['mean_RMSE_y_mm']:.3f}, "
      f"z={summary['headline_result']['mean_RMSE_z_mm']:.3f}")
print(f"\nTrajectory accuracy required to help: σ ≤ "
      f"{summary['trajectory_analysis']['breakeven_sigma_mm']:.2f} mm")
print(f"\nResults written to: {OUT_DIR}")
