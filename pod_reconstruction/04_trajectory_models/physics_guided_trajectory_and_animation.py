"""
physics_guided_trajectory_and_animation.py
------------------------------------------
1. Calibrate k from the FE data (no-slip rolling constant, deg/m).
2. Train a per-node-per-timestep MLP with physics-guided features:
     features:  [x0_i, theta_L(t), theta_R(t), t, s(t), s(t) - x0_i]
     target:    [u_x, u_y, u_z]
3. Evaluate trajectory prediction accuracy on held-out test cases.
4. Run end-to-end POD reconstruction (edges-oracle + trajectory-predicted).
5. Generate side-by-side animation GIFs (true vs reconstructed) for
   selected test cases.
"""

import os
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import torch
import torch.nn as nn

# =====================================================
# CONFIG
# =====================================================

CASES_DIR = Path(os.environ.get("POD_DATA_DIR", "data/npz_cases_full"))
OUT_DIR   = Path("outputs") / "physguided_traj"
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
K_NEAREST   = 10
ACTIVITY_THRESHOLD = 50

R_FOR_RECON  = 30
LAMBDA_RIDGE = 1e-8

TEST_FRACTION = 0.20
VAL_FRACTION  = 0.10
RANDOM_SEED   = 42

HIDDEN   = 128
N_LAYERS = 4
EPOCHS   = 120
BATCH    = 8192
LR       = 2e-3
WD       = 1e-6

N_GIFS = 3                # animate this many test cases
GIF_FPS = 5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"DEVICE = {DEVICE}")

# =====================================================
# LOAD CASES, SPLIT, IDENTIFY EDGES + TRAJECTORY
# =====================================================

case_files = sorted(CASES_DIR.glob("case_*.npz"),
                    key=lambda p: int(p.stem.split("_")[1]))
rng = np.random.RandomState(RANDOM_SEED)
perm = rng.permutation(len(case_files))
n_test  = int(len(case_files)*TEST_FRACTION)
n_val_t = int((len(case_files) - n_test) * VAL_FRACTION)
test_idx  = sorted(perm[:n_test].tolist())
val_idx   = sorted(perm[n_test:n_test+n_val_t].tolist())
train_idx = sorted(perm[n_test+n_val_t:].tolist())

train_files = [case_files[i] for i in train_idx]
val_files   = [case_files[i] for i in val_idx]
test_files  = [case_files[i] for i in test_idx]
print(f"train={len(train_files)}  val={len(val_files)}  test={len(test_files)}")

d0 = np.load(case_files[0])
N = d0["X0"].shape[0]; T = d0["time"].shape[0]
node_ids = d0["node_ids"]
node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
edge_id_set = set(int(x) for x in EDGE_NODE_IDS)

# K-NN trajectory identification
traj_counts = np.zeros(N, dtype=int)
for f in case_files:
    d = np.load(f)
    for t in range(T):
        deformed_xy = d["X0"][:, :2] + d["U"][t, :, :2]
        dists = np.linalg.norm(deformed_xy - TOOL_ORIGIN[:2], axis=1)
        knn = np.argsort(dists)[:K_NEAREST]
        traj_counts[knn] += 1
traj_indices = np.where(traj_counts >= ACTIVITY_THRESHOLD)[0]
traj_indices = np.array([gi for gi in traj_indices
                         if int(node_ids[gi]) not in edge_id_set])
edge_indices = np.array([node_to_idx[i] for i in EDGE_NODE_IDS
                         if i in node_to_idx])
N_traj = len(traj_indices)
N_edge = len(edge_indices)
print(f"edges={N_edge}  trajectory={N_traj}")

# Trajectory node x0 values (these are all at y~=0; x ranges over crease)
X0_first = d0["X0"]
traj_x0 = X0_first[traj_indices, 0].astype(np.float64)
traj_y0 = X0_first[traj_indices, 1].astype(np.float64)
traj_z0 = X0_first[traj_indices, 2].astype(np.float64)
print(f"trajectory x0 range: [{traj_x0.min():.4f}, {traj_x0.max():.4f}]")


# =====================================================
# STEP 1: CALIBRATE k FROM ALL CASES
# Fit  |theta_L(t)| = k * s_max(t)  where s_max(t) is the maximum x0 of
# trajectory nodes that have moved by time t.
# (Simpler: total |theta_L| at end vs total trajectory arc length.)
# Per user: k ≈ 731 deg/m. We'll verify.
# =====================================================

print("\nCalibrating k ...")
# Use the final-time-step magnitude vs total trajectory extent
theta_L_finals = []
arc_finals = []
for f in case_files:
    d = np.load(f)
    theta_L_finals.append(abs(d["angles"][-1, 0]))
    # The "drawn arc length" at end ≈ farthest trajectory node x0
    # Better: total path travelled along the trajectory at end ~ max x0 reached
    # Use max x0 in trajectory as a stable proxy:
    arc_finals.append(float(traj_x0.max()))
theta_L_finals = np.array(theta_L_finals)
arc_finals = np.array(arc_finals)
# Cases differ in final theta; arc reached differs by case. We need a per-case
# arc estimate. Use final positions of trajectory nodes:
per_case_arc = []
per_case_theta = []
for f in case_files:
    d = np.load(f)
    # final position of trajectory nodes (deformed)
    pos_final = d["X0"][traj_indices] + d["U"][-1, traj_indices]
    # path length along trajectory in deformed config:
    order = np.argsort(traj_x0)
    pos_sorted = pos_final[order]
    seg = np.linalg.norm(np.diff(pos_sorted, axis=0), axis=1)
    arc_len = seg.sum()
    per_case_arc.append(arc_len)
    per_case_theta.append(abs(d["angles"][-1, 0]))
per_case_arc = np.array(per_case_arc)
per_case_theta = np.array(per_case_theta)

k_data, _ = np.polyfit(per_case_arc, per_case_theta, 1, full=False)[:2] \
            if False else (None, None)
# Linear fit through origin:  theta = k * arc
k_calibrated = float(np.sum(per_case_theta * per_case_arc) /
                     np.sum(per_case_arc**2))
print(f"data-calibrated k = {k_calibrated:.1f} deg/m  (user said ~731)")
K_CONST = k_calibrated   # use the data-fit value


# =====================================================
# STEP 2: BUILD PER-NODE-PER-STEP DATASET
#   features:  [x0_i, theta_L, theta_R, t, s, delta]
#   target:    [u_x, u_y, u_z]
# =====================================================

def build_dataset(files):
    Xs, Ys = [], []
    for f in files:
        d = np.load(f)
        angles = d["angles"]                 # (T, 2)
        time   = d["time"]                   # (T,)
        U      = d["U"][:, traj_indices, :]  # (T, Ntraj, 3)
        # s(t) = |theta_L(t)| / k_calibrated  (meters)
        s_t = np.abs(angles[:, 0]) / K_CONST  # (T,)

        # Broadcast: features (T, Ntraj, 6)
        x0_b = np.broadcast_to(traj_x0[None, :], (T, N_traj))
        tL_b = np.broadcast_to(angles[:, 0:1], (T, N_traj))
        tR_b = np.broadcast_to(angles[:, 1:2], (T, N_traj))
        t_b  = np.broadcast_to(time[:, None], (T, N_traj))
        s_b  = np.broadcast_to(s_t[:, None], (T, N_traj))
        delta_b = s_b - x0_b
        feats = np.stack([x0_b, tL_b, tR_b, t_b, s_b, delta_b], axis=-1)  # (T,Ntraj,6)
        feats = feats.reshape(-1, 6)
        targs = U.reshape(-1, 3)
        Xs.append(feats.astype(np.float32))
        Ys.append(targs.astype(np.float32))
    return np.concatenate(Xs, 0), np.concatenate(Ys, 0)

print("\nBuilding train/val/test datasets ...")
X_tr, Y_tr = build_dataset(train_files)
X_va, Y_va = build_dataset(val_files)
X_te, Y_te = build_dataset(test_files)
print(f"X_tr={X_tr.shape}  X_va={X_va.shape}  X_te={X_te.shape}")

# Per-feature standardization (using train)
x_mu = X_tr.mean(0); x_sd = X_tr.std(0) + 1e-8
y_mu = Y_tr.mean(0); y_sd = Y_tr.std(0) + 1e-8
def stdize(X, Y): return (X - x_mu)/x_sd, (Y - y_mu)/y_sd
def unstdize_y(Y): return Y*y_sd + y_mu

Xn_tr, Yn_tr = stdize(X_tr, Y_tr)
Xn_va, Yn_va = stdize(X_va, Y_va)
Xn_te, Yn_te = stdize(X_te, Y_te)


# =====================================================
# STEP 3: MLP
# =====================================================

class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=128, n_layers=4):
        super().__init__()
        layers = [nn.Linear(n_in, hidden), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, n_out)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

model = MLP(6, 3, HIDDEN, N_LAYERS).to(DEVICE)
print(model)

opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.SmoothL1Loss()

Xt = torch.tensor(Xn_tr, device=DEVICE)
Yt = torch.tensor(Yn_tr, device=DEVICE)
Xv = torch.tensor(Xn_va, device=DEVICE)
Yv = torch.tensor(Yn_va, device=DEVICE)
Xe = torch.tensor(Xn_te, device=DEVICE)

best_val = float("inf"); best_state = None
history = []
n_tr = Xt.shape[0]
print(f"\nTraining {EPOCHS} epochs, {n_tr} samples/epoch ...")
for ep in range(EPOCHS):
    model.train()
    perm_b = torch.randperm(n_tr, device=DEVICE)
    tot_loss = 0.0; n_seen = 0
    for i in range(0, n_tr, BATCH):
        idx = perm_b[i:i+BATCH]
        x = Xt[idx]; y = Yt[idx]
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        tot_loss += loss.item() * x.shape[0]; n_seen += x.shape[0]
    sched.step()
    tr_loss = tot_loss / n_seen
    model.eval()
    with torch.no_grad():
        va_loss = loss_fn(model(Xv), Yv).item()
    history.append((ep, tr_loss, va_loss))
    if va_loss < best_val:
        best_val = va_loss
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if ep % 30 == 0 or ep == EPOCHS-1:
        print(f"  ep {ep:4d}  train={tr_loss:.4e}  val={va_loss:.4e}")

model.load_state_dict(best_state)
print(f"best val loss = {best_val:.4e}")


# =====================================================
# STEP 4: TRAJECTORY ACCURACY ON TEST SET
# =====================================================

model.eval()
with torch.no_grad():
    Yn_pred = model(Xe).cpu().numpy()
Y_pred = unstdize_y(Yn_pred)

rmse_full = float(np.sqrt(np.mean((Y_te - Y_pred)**2)))
rmse_x = float(np.sqrt(np.mean((Y_te[:,0]-Y_pred[:,0])**2)))
rmse_y = float(np.sqrt(np.mean((Y_te[:,1]-Y_pred[:,1])**2)))
rmse_z = float(np.sqrt(np.mean((Y_te[:,2]-Y_pred[:,2])**2)))
peak   = float(np.max(np.linalg.norm(Y_te - Y_pred, axis=1)))
print(f"\nPhysics-guided trajectory test RMSE:")
print(f"  full = {rmse_full*1000:.3f} mm")
print(f"  x    = {rmse_x*1000:.3f} mm")
print(f"  y    = {rmse_y*1000:.3f} mm")
print(f"  z    = {rmse_z*1000:.3f} mm")
print(f"  peak = {peak*1000:.3f} mm")

# breakeven was 0.57 mm; target was 0.10 mm
verdict = "HITS oracle target (≤0.1 mm)" if rmse_full < 1e-4 \
          else "BEATS breakeven (≤0.57 mm)" if rmse_full < 5.7e-4 \
          else "FAILS breakeven (>0.57 mm)"
print(f"  → {verdict}")


# =====================================================
# STEP 5: POD BASIS AND END-TO-END RECONSTRUCTION
# =====================================================

print("\nBuilding POD basis from train cases ...")
S = len(train_files) * T
X = np.empty((3*N, S), dtype=np.float64); s = 0
for f in train_files:
    d = np.load(f)
    X[:, s:s+T] = d["U"].reshape(T, 3*N).astype(np.float64).T
    s += T
mean_pod = X.mean(axis=1); Xc = X - mean_pod[:, None]
K_mat = Xc.T @ Xc
ev, evec = np.linalg.eigh(K_mat)
ev = ev[::-1]; evec = evec[:, ::-1]
ev = np.clip(ev, 0.0, None); sig_sv = np.sqrt(ev)
tol = sig_sv.max()*1e-12; keep = sig_sv > tol
Phi_full = (Xc @ evec[:, keep]) / sig_sv[keep][None, :]
sig_sv = sig_sv[keep]
R = R_FOR_RECON
Phi = Phi_full[:, :R].astype(np.float64)

def dofs(ix): return np.concatenate([[3*i, 3*i+1, 3*i+2] for i in ix])
edge_dofs = dofs(edge_indices)
traj_dofs = dofs(traj_indices)
both_dofs = np.concatenate([edge_dofs, traj_dofs])
Phi_s = Phi[both_dofs, :]
mean_s = mean_pod[both_dofs]
A = Phi_s.T @ Phi_s + LAMBDA_RIDGE * np.eye(R)
A_inv = np.linalg.inv(A)

# Reshape MLP predictions back to (case, T, N_traj, 3)
n_te_cases = len(test_files)
Y_pred_4d = Y_pred.reshape(n_te_cases, T, N_traj, 3)

def reconstruct(u_edge, u_traj_pred):
    u_s = np.concatenate([u_edge, u_traj_pred.reshape(T, -1)], axis=1)
    rhs = (u_s - mean_s) @ Phi_s
    a = rhs @ A_inv.T
    U = (a @ Phi.T) + mean_pod
    return U.reshape(T, N, 3)

def rmse(a, b): return float(np.sqrt(np.mean((a-b)**2)))

print("\nEnd-to-end test (oracle edges + physics-guided trajectory):")
per_case = []
for k, f in enumerate(test_files):
    d = np.load(f)
    U_true = d["U"].astype(np.float64)
    u_edge = U_true.reshape(T, 3*N)[:, edge_dofs]
    u_traj_pr = Y_pred_4d[k]
    U_rec = reconstruct(u_edge, u_traj_pr)
    e_full = rmse(U_true, U_rec)
    e_z    = rmse(U_true[..., 2], U_rec[..., 2])
    peak_per_node = float(np.linalg.norm(U_true - U_rec, axis=2).max())
    per_case.append({
        "case_id": int(d["case_id"]),
        "RMSE_full": e_full, "RMSE_z": e_z,
        "peak_per_node": peak_per_node,
    })
mean_full = float(np.mean([r["RMSE_full"] for r in per_case]))
mean_z    = float(np.mean([r["RMSE_z"]    for r in per_case]))
mean_peak = float(np.mean([r["peak_per_node"] for r in per_case]))
print(f"  mean RMSE full = {mean_full*1000:.3f} mm")
print(f"  mean RMSE Z    = {mean_z*1000:.3f} mm")
print(f"  mean peak err  = {mean_peak*1000:.3f} mm")


# =====================================================
# STEP 6: SAVE FIGURES
# =====================================================

# Training curve
hist = np.array(history)
fig, ax = plt.subplots(figsize=(7,4))
ax.semilogy(hist[:,0], hist[:,1], label="train")
ax.semilogy(hist[:,0], hist[:,2], label="val")
ax.set_xlabel("epoch"); ax.set_ylabel("loss")
ax.set_title("Physics-guided trajectory MLP training")
ax.legend(); ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "training_curve.png", dpi=140)
plt.close(fig)

# Per-case bar chart
fig, ax = plt.subplots(figsize=(13,4.5))
ids = [r["case_id"] for r in per_case]
xs = np.arange(len(ids))
ax.bar(xs, [r["RMSE_full"]*1000 for r in per_case], width=0.6, color="tab:blue",
       label="full RMSE")
ax.bar(xs, [r["RMSE_z"]*1000    for r in per_case], width=0.6, color="tab:orange",
       label="Z RMSE", alpha=0.7)
ax.set_xticks(xs); ax.set_xticklabels(ids, rotation=45, fontsize=8)
ax.set_xlabel("test case ID")
ax.set_ylabel("RMSE (mm)")
ax.set_title(f"End-to-end POD reconstruction on held-out cases\n"
             f"(oracle edges + physics-guided trajectory MLP)")
ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "per_case_rmse.png", dpi=140)
plt.close(fig)


# =====================================================
# STEP 7: ANIMATIONS
# =====================================================

# Pick test cases sorted by full RMSE: best, median, worst
sorted_by_rmse = sorted(zip(per_case, range(len(per_case))),
                       key=lambda x: x[0]["RMSE_full"])
picks = [sorted_by_rmse[0], sorted_by_rmse[len(sorted_by_rmse)//2],
         sorted_by_rmse[-1]][:N_GIFS]

print("\nGenerating animation GIFs ...")

def animate_case(case_idx_in_test, label):
    f = test_files[case_idx_in_test]
    d = np.load(f)
    case_id = int(d["case_id"])
    U_true = d["U"].astype(np.float64)
    u_edge = U_true.reshape(T, 3*N)[:, edge_dofs]
    u_traj_pr = Y_pred_4d[case_idx_in_test]
    U_pred = reconstruct(u_edge, u_traj_pr)
    X0c = d["X0"]
    time = d["time"]

    # bounding box across all frames for consistent axes
    all_pts_true = np.stack([X0c + U_true[t] for t in range(T)], axis=0)
    all_pts_pred = np.stack([X0c + U_pred[t] for t in range(T)], axis=0)
    mins = np.minimum(all_pts_true.reshape(-1,3).min(0),
                      all_pts_pred.reshape(-1,3).min(0))
    maxs = np.maximum(all_pts_true.reshape(-1,3).max(0),
                      all_pts_pred.reshape(-1,3).max(0))
    centers = (mins + maxs) / 2
    half = (maxs - mins).max() / 2 * 1.05
    lims = np.stack([centers - half, centers + half], axis=1)

    fig = plt.figure(figsize=(13, 5.5))

    def init():
        return []

    def update(frame):
        fig.clf()
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")

        Pt = X0c + U_true[frame]
        Pp = X0c + U_pred[frame]
        # color by Z to emphasize bend depth
        ax1.scatter(Pt[:,0], Pt[:,1], Pt[:,2], s=1.5, c=Pt[:,2],
                    cmap="viridis", vmin=lims[2,0], vmax=lims[2,1])
        ax2.scatter(Pp[:,0], Pp[:,1], Pp[:,2], s=1.5, c=Pp[:,2],
                    cmap="viridis", vmin=lims[2,0], vmax=lims[2,1])

        ax1.set_title("Actual (True)", fontsize=12)
        ax2.set_title("Predicted", fontsize=12)
        fig.suptitle(f"Case {case_id}  |  t = {float(time[frame]):.2f} s   "
                     f"|  {label}",
                     fontsize=11, y=0.98)
        for ax in (ax1, ax2):
            ax.set_xlim(lims[0]); ax.set_ylim(lims[1]); ax.set_zlim(lims[2])
            ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
            try:
                ax.set_box_aspect((1,1,1))
            except Exception:
                pass
            ax.view_init(elev=22, azim=-60)
        return []

    anim = FuncAnimation(fig, update, init_func=init, frames=T,
                         interval=200, blit=False)
    path = GIF_DIR / f"case_{case_id}_{label.replace(' ','_').lower()}.gif"
    anim.save(path, writer=PillowWriter(fps=GIF_FPS))
    plt.close(fig)
    print(f"  saved: {path.name}")
    return path

labels = ["best", "median", "worst"][:N_GIFS]
saved_gifs = []
for (rec, kidx), lab in zip(picks, labels):
    p = animate_case(kidx, lab)
    saved_gifs.append(str(p))


# =====================================================
# SAVE SUMMARY
# =====================================================

with open(OUT_DIR / "summary.json", "w") as fp:
    json.dump({
        "k_calibrated_deg_per_m":   K_CONST,
        "n_train": len(train_files), "n_val": len(val_files), "n_test": len(test_files),
        "n_traj_nodes": int(N_traj),
        "trajectory_RMSE_full_m":    rmse_full,
        "trajectory_RMSE_z_m":       rmse_z,
        "trajectory_peak_m":         peak,
        "trajectory_breakeven_pass": bool(rmse_full < 5.7e-4),
        "end_to_end_mean_RMSE_m":    mean_full,
        "end_to_end_mean_RMSE_z_m":  mean_z,
        "end_to_end_mean_peak_m":    mean_peak,
        "per_case":                  per_case,
        "gifs":                      saved_gifs,
    }, fp, indent=2)
print(f"\nSummary: {OUT_DIR/'summary.json'}")
