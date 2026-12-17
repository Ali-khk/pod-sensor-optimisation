"""
train_edge_lstm_and_eval_pod.py
-------------------------------
Train an edge-node LSTM from the full-sheet .npz data, evaluate in BOTH
teacher-forced and autoregressive modes, feed predictions into the gappy-POD
pipeline, and report the deployable accuracy.

Outputs in OUT_DIR:
    edge_lstm.pt               -- trained weights + scalers
    fig_training_curve.png
    fig_edge_lstm_rmse.png     -- edges-only LSTM error (TF vs AR), per axis
    fig_endtoend_compare.png   -- POD RMSE: oracle vs TF-LSTM vs AR-LSTM
    table_lstm_results.json
    gifs/                      -- AR-LSTM → POD reconstructions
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
OUT_DIR   = Path("outputs") / "lstm_in_loop"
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

# Train/test split (must match POD pipeline)
TEST_FRACTION = 0.20
VAL_FRACTION  = 0.10
RANDOM_SEED   = 42

# LSTM
HIDDEN      = 96
N_LAYERS    = 2
DROPOUT     = 0.0
EPOCHS      = 100
BATCH_CASES = 32
LR          = 3e-3
WD          = 1e-6

# POD
R_HEADLINE   = 15
LAMBDA_RIDGE = 1e-8

# Animation
GIF_FPS = 5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"DEVICE = {DEVICE}")


# =====================================================
# LOAD + SPLIT (identical to POD pipeline)
# =====================================================

case_files = sorted(CASES_DIR.glob("case_*.npz"),
                    key=lambda p: int(p.stem.split("_")[1]))
rng = np.random.RandomState(RANDOM_SEED)
perm = rng.permutation(len(case_files))
n_test = int(len(case_files) * TEST_FRACTION)
n_val  = int((len(case_files) - n_test) * VAL_FRACTION)
test_files  = [case_files[i] for i in sorted(perm[:n_test].tolist())]
val_files   = [case_files[i] for i in sorted(perm[n_test:n_test+n_val].tolist())]
train_files = [case_files[i] for i in sorted(perm[n_test+n_val:].tolist())]
print(f"train={len(train_files)} val={len(val_files)} test={len(test_files)}")

d0 = np.load(case_files[0])
N, T = d0["X0"].shape[0], d0["time"].shape[0]
node_ids = d0["node_ids"]
node_to_idx = {nid: i for i, nid in enumerate(node_ids)}

edge_indices = np.array([node_to_idx[i] for i in EDGE_NODE_IDS
                         if i in node_to_idx])
N_edge = len(edge_indices)
edge_X0 = d0["X0"][edge_indices]    # (N_edge, 3) initial positions, constant across cases
print(f"N_edge = {N_edge}  T = {T}")


# =====================================================
# BUILD CASE TENSORS  (one per case: X_case (N_edge, T, 9), Y_case (N_edge, T, 3))
# Features per step (consistent with your prior pipeline):
#   X0, Y0, Z0, X_prev, Y_prev, Z_prev, t, theta_L, theta_R
# Target per step:
#   u_x, u_y, u_z  (displacement of that edge node at that time)
# =====================================================

def build_case_arrays(files, teacher_force_prev=True):
    """
    Returns:
        X_all  : (n_cases, N_edge, T, 9) float32
        Y_all  : (n_cases, N_edge, T, 3) float32  (true displacements)
        cids   : list of case_ids
    teacher_force_prev=True: prev = X0 + U_true[t-1, edge]
    (Training always uses teacher-forced; AR evaluation rebuilds inputs step-by-step.)
    """
    Xs, Ys, cids = [], [], []
    for f in files:
        d = np.load(f)
        Tt = d["time"].shape[0]
        angles = d["angles"]                       # (T, 2)
        time   = d["time"]                          # (T,)
        U_edge = d["U"][:, edge_indices, :].astype(np.float32)   # (T, N_edge, 3)
        cids.append(int(d["case_id"]))

        X_case = np.zeros((N_edge, Tt, 9), dtype=np.float32)
        for e in range(N_edge):
            X0i = edge_X0[e]
            for t in range(Tt):
                if t == 0:
                    prev = X0i.copy()
                else:
                    prev = X0i + U_edge[t-1, e]   # teacher-forced
                X_case[e, t, :] = np.array([
                    X0i[0], X0i[1], X0i[2],
                    prev[0], prev[1], prev[2],
                    float(time[t]),
                    float(angles[t, 0]), float(angles[t, 1]),
                ], dtype=np.float32)
        # Reorder U_edge to (N_edge, T, 3) so it matches X_case axes
        Y_case = np.transpose(U_edge, (1, 0, 2))   # (T,N_edge,3) -> (N_edge,T,3)
        Xs.append(X_case)
        Ys.append(Y_case)
    return np.stack(Xs, 0), np.stack(Ys, 0), cids  # both (n_cases, N_edge, T, ...)

print("\nBuilding teacher-forced datasets ...")
X_tr, Y_tr, _      = build_case_arrays(train_files)
X_va, Y_va, _      = build_case_arrays(val_files)
X_te, Y_te, te_ids = build_case_arrays(test_files)
print(f"X_tr shape: {X_tr.shape}  Y_tr shape: {Y_tr.shape}")


# =====================================================
# SCALERS (per-feature, fit on training data)
# =====================================================

# Flatten all training (case, node, t) into rows for stats
Xtr_flat = X_tr.reshape(-1, 9)
Ytr_flat = Y_tr.reshape(-1, 3)
x_mu = Xtr_flat.mean(0).astype(np.float32); x_sd = (Xtr_flat.std(0) + 1e-8).astype(np.float32)
y_mu = Ytr_flat.mean(0).astype(np.float32); y_sd = (Ytr_flat.std(0) + 1e-8).astype(np.float32)

def std_x(X):  return (X - x_mu) / x_sd
def std_y(Y):  return (Y - y_mu) / y_sd
def inv_y(Yn): return Yn * y_sd + y_mu


# =====================================================
# MODEL
# =====================================================

class EdgeLSTM(nn.Module):
    def __init__(self, fin=9, hidden=128, n_layers=2, fout=3, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(fin, hidden, n_layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, fout)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out)

model = EdgeLSTM(9, HIDDEN, N_LAYERS, 3, DROPOUT).to(DEVICE)
print(model)
n_params = sum(p.numel() for p in model.parameters())
print(f"params: {n_params:,}")


# =====================================================
# TRAINING (case-batched, but each case contributes N_edge sequences in parallel)
# =====================================================

opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.SmoothL1Loss()

# Standardize once, build torch tensors
def to_torch(X, Y):
    Xn = std_x(X)
    Yn = std_y(Y)
    # Reshape to (n_cases * N_edge, T, 9) so each "sequence" is one (case, node)
    Xn = Xn.reshape(-1, T, 9)
    Yn = Yn.reshape(-1, T, 3)
    return (torch.tensor(Xn, dtype=torch.float32),
            torch.tensor(Yn, dtype=torch.float32))

Xt, Yt = to_torch(X_tr, Y_tr)
Xv, Yv = to_torch(X_va, Y_va)
Xt = Xt.to(DEVICE); Yt = Yt.to(DEVICE)
Xv = Xv.to(DEVICE); Yv = Yv.to(DEVICE)

# Mini-batches: BATCH_CASES * N_edge sequences per step
n_seq_train = Xt.shape[0]
batch_seq   = BATCH_CASES * N_edge
print(f"\nTraining: {n_seq_train} sequences/epoch, batch {batch_seq}")

history = []
best_val = float("inf"); best_state = None
for ep in range(EPOCHS):
    model.train()
    perm_b = torch.randperm(n_seq_train, device=DEVICE)
    total = 0.0; n_seen = 0
    for i in range(0, n_seq_train, batch_seq):
        idx = perm_b[i:i+batch_seq]
        x = Xt[idx]; y = Yt[idx]
        opt.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * x.shape[0]; n_seen += x.shape[0]
    sched.step()
    tr_loss = total / n_seen
    model.eval()
    with torch.no_grad():
        vl = loss_fn(model(Xv), Yv).item()
    history.append((ep, tr_loss, vl))
    if vl < best_val:
        best_val = vl
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if ep % 15 == 0 or ep == EPOCHS-1:
        print(f"  ep {ep:4d}  train={tr_loss:.4e}  val={vl:.4e}")

model.load_state_dict(best_state)
print(f"best val = {best_val:.4e}")

# Save model
torch.save({
    "state_dict": model.state_dict(),
    "x_mu": x_mu, "x_sd": x_sd, "y_mu": y_mu, "y_sd": y_sd,
    "config": {
        "HIDDEN": HIDDEN, "N_LAYERS": N_LAYERS, "DROPOUT": DROPOUT,
        "EDGE_NODE_IDS": EDGE_NODE_IDS,
    },
}, OUT_DIR / "edge_lstm.pt")


# =====================================================
# TEACHER-FORCED EVAL
# =====================================================

model.eval()
Xte_t = torch.tensor(std_x(X_te).reshape(-1, T, 9), dtype=torch.float32,
                     device=DEVICE)
with torch.no_grad():
    Yn_pred_tf = model(Xte_t).cpu().numpy()
Y_pred_tf = inv_y(Yn_pred_tf).reshape(len(test_files), N_edge, T, 3)


# =====================================================
# AUTOREGRESSIVE EVAL  (uses model's own previous prediction)
# =====================================================

print("\nRunning autoregressive evaluation (vectorized across test cases) ...")
n_test_cases = len(test_files)
Y_pred_ar = np.zeros((n_test_cases, N_edge, T, 3), dtype=np.float32)

# Pre-extract per-case (time, angles) for all test cases
times_all   = np.stack([np.load(f)["time"]   for f in test_files])     # (Nc, T)
angles_all  = np.stack([np.load(f)["angles"] for f in test_files])     # (Nc, T, 2)

# X0 features replicated across (case, edge): (Nc, N_edge, 3)
X0_b = np.broadcast_to(edge_X0[None, :, :], (n_test_cases, N_edge, 3)).copy()

# All (case, edge) sequences in parallel as one batch
B = n_test_cases * N_edge

with torch.no_grad():
    h = None
    u_prev = np.zeros((n_test_cases, N_edge, 3), dtype=np.float32)  # t=0 disp = 0
    for t in range(T):
        if t == 0:
            prev = X0_b.copy()
        else:
            prev = X0_b + u_prev   # (Nc, N_edge, 3)

        feat = np.empty((n_test_cases, N_edge, 9), dtype=np.float32)
        feat[..., 0:3] = X0_b
        feat[..., 3:6] = prev
        feat[..., 6]   = times_all[:, t:t+1]                          # (Nc, 1) broadcast
        feat[..., 7]   = angles_all[:, t, 0:1]
        feat[..., 8]   = angles_all[:, t, 1:2]

        feat_n = (feat - x_mu) / x_sd
        x_step = torch.tensor(feat_n.reshape(B, 1, 9),
                              dtype=torch.float32, device=DEVICE)
        out, h = model.lstm(x_step, h)
        y_step_n = model.head(out).cpu().numpy().reshape(n_test_cases, N_edge, 3)
        y_step = y_step_n * y_sd + y_mu
        Y_pred_ar[:, :, t, :] = y_step
        u_prev = y_step

print("AR done.")


# =====================================================
# EDGE-NODE PREDICTION ACCURACY (LSTM standalone)
# =====================================================

def rmse(a, b): return float(np.sqrt(np.mean((a-b)**2)))

# Y_te shape: (n_test, N_edge, T, 3)
tf_full = rmse(Y_te, Y_pred_tf)
ar_full = rmse(Y_te, Y_pred_ar)
tf_x = rmse(Y_te[..., 0], Y_pred_tf[..., 0])
tf_y = rmse(Y_te[..., 1], Y_pred_tf[..., 1])
tf_z = rmse(Y_te[..., 2], Y_pred_tf[..., 2])
ar_x = rmse(Y_te[..., 0], Y_pred_ar[..., 0])
ar_y = rmse(Y_te[..., 1], Y_pred_ar[..., 1])
ar_z = rmse(Y_te[..., 2], Y_pred_ar[..., 2])

print("\nLSTM edge-node prediction (mm):")
print(f"  teacher-forced  full={tf_full*1000:.3f}  x={tf_x*1000:.3f}  "
      f"y={tf_y*1000:.3f}  z={tf_z*1000:.3f}")
print(f"  autoregressive  full={ar_full*1000:.3f}  x={ar_x*1000:.3f}  "
      f"y={ar_y*1000:.3f}  z={ar_z*1000:.3f}")


# =====================================================
# POD BASIS + END-TO-END EVAL
# =====================================================

print("\nBuilding POD basis from train cases ...")
S = len(train_files) * T
Xsnap = np.empty((3*N, S), dtype=np.float64); s = 0
for f in train_files:
    d = np.load(f)
    Xsnap[:, s:s+T] = d["U"].reshape(T, 3*N).astype(np.float64).T
    s += T
mean_pod = Xsnap.mean(axis=1); Xc = Xsnap - mean_pod[:, None]
K_mat = Xc.T @ Xc
ev, evec = np.linalg.eigh(K_mat)
ev = ev[::-1]; evec = evec[:, ::-1]
ev = np.clip(ev, 0.0, None); sigma = np.sqrt(ev)
tol = sigma.max()*1e-12; keep = sigma > tol
Phi_full = (Xc @ evec[:, keep]) / sigma[keep][None, :]
sigma = sigma[keep]
energy = np.cumsum(sigma**2) / np.sum(sigma**2)

R = R_HEADLINE
Phi = Phi_full[:, :R].astype(np.float64)
print(f"POD R={R}  energy={energy[R-1]*100:.4f}%")

def dofs(ix): return np.concatenate([[3*i, 3*i+1, 3*i+2] for i in ix])
edge_dofs = dofs(edge_indices)
Phi_s = Phi[edge_dofs, :]
mean_s = mean_pod[edge_dofs]
A = Phi_s.T @ Phi_s + LAMBDA_RIDGE * np.eye(R)
A_inv = np.linalg.inv(A)

def reconstruct_from_edge(u_edge_TxE):
    """u_edge_TxE: (T, 3*N_edge) → (T, N, 3)."""
    rhs = (u_edge_TxE - mean_s) @ Phi_s
    a = rhs @ A_inv.T
    U = (a @ Phi.T) + mean_pod
    return U.reshape(T, N, 3)


# Run reconstruction for ORACLE / TF-LSTM / AR-LSTM
per_case = []
for ci, f in enumerate(test_files):
    d = np.load(f)
    U_true = d["U"].astype(np.float64)

    # ORACLE
    u_or = U_true.reshape(T, 3*N)[:, edge_dofs]
    U_or = reconstruct_from_edge(u_or)

    # TF-LSTM
    u_tf = Y_pred_tf[ci].transpose(1, 0, 2).reshape(T, 3*N_edge)
    U_tf = reconstruct_from_edge(u_tf)

    # AR-LSTM
    u_ar = Y_pred_ar[ci].transpose(1, 0, 2).reshape(T, 3*N_edge)
    U_ar = reconstruct_from_edge(u_ar)

    per_case.append({
        "case_id":      int(d["case_id"]),
        "RMSE_oracle":  rmse(U_true, U_or),
        "RMSE_TF":      rmse(U_true, U_tf),
        "RMSE_AR":      rmse(U_true, U_ar),
        "RMSE_z_oracle": rmse(U_true[..., 2], U_or[..., 2]),
        "RMSE_z_TF":     rmse(U_true[..., 2], U_tf[..., 2]),
        "RMSE_z_AR":     rmse(U_true[..., 2], U_ar[..., 2]),
        "peak_AR":       float(np.linalg.norm(U_true - U_ar, axis=2).max()),
    })

mean_or = float(np.mean([r["RMSE_oracle"] for r in per_case]))
mean_tf = float(np.mean([r["RMSE_TF"]     for r in per_case]))
mean_ar = float(np.mean([r["RMSE_AR"]     for r in per_case]))
print("\nEnd-to-end POD reconstruction (mean over 26 test cases, mm):")
print(f"  ORACLE edges  → POD : {mean_or*1000:.3f}")
print(f"  TF  LSTM edges → POD : {mean_tf*1000:.3f}")
print(f"  AR  LSTM edges → POD : {mean_ar*1000:.3f}   ← DEPLOYABLE")


# =====================================================
# FIGURES
# =====================================================

# Training curve
hist = np.array(history)
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogy(hist[:, 0], hist[:, 1], label="train")
ax.semilogy(hist[:, 0], hist[:, 2], label="val")
ax.set_xlabel("epoch"); ax.set_ylabel("Huber loss (standardized)")
ax.set_title("Edge LSTM training curve")
ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_training_curve.png", dpi=150)
plt.close(fig)

# LSTM edge accuracy: TF vs AR per axis
fig, ax = plt.subplots(figsize=(7, 4.5))
labels = ["full", "x", "y", "z"]
tf_vals = [tf_full, tf_x, tf_y, tf_z]
ar_vals = [ar_full, ar_x, ar_y, ar_z]
xs = np.arange(len(labels))
w = 0.36
ax.bar(xs - w/2, [v*1000 for v in tf_vals], width=w, label="teacher-forced")
ax.bar(xs + w/2, [v*1000 for v in ar_vals], width=w, label="autoregressive")
ax.set_xticks(xs); ax.set_xticklabels(labels)
ax.set_ylabel("Edge-node RMSE (mm)")
ax.set_title("LSTM standalone accuracy on 26 held-out test cases")
ax.grid(True, alpha=0.3, axis="y")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_edge_lstm_rmse.png", dpi=150)
plt.close(fig)

# End-to-end comparison: oracle vs TF vs AR per case + means
fig, ax = plt.subplots(figsize=(13, 4.5))
per_case_sorted = sorted(per_case, key=lambda r: r["RMSE_AR"])
ids = [r["case_id"] for r in per_case_sorted]
xs = np.arange(len(ids))
w = 0.27
ax.bar(xs - w, [r["RMSE_oracle"]*1000 for r in per_case_sorted], width=w,
       label=f"oracle edges (mean {mean_or*1000:.2f} mm)", color="tab:green")
ax.bar(xs,     [r["RMSE_TF"]*1000     for r in per_case_sorted], width=w,
       label=f"teacher-forced LSTM (mean {mean_tf*1000:.2f} mm)", color="tab:blue")
ax.bar(xs + w, [r["RMSE_AR"]*1000     for r in per_case_sorted], width=w,
       label=f"autoregressive LSTM (mean {mean_ar*1000:.2f} mm)",
       color="tab:orange")
ax.set_xticks(xs); ax.set_xticklabels(ids, rotation=45, fontsize=8)
ax.set_xlabel("test case ID (sorted by AR RMSE)")
ax.set_ylabel("Full-field RMSE (mm)")
ax.set_title(f"End-to-end POD reconstruction error per test case  (R={R})")
ax.grid(True, alpha=0.3, axis="y"); ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_endtoend_compare.png", dpi=150)
plt.close(fig)


# =====================================================
# ANIMATIONS  (AR-LSTM → POD vs TRUE, best/median/worst)
# =====================================================

print("\nGenerating animation GIFs ...")
picks = [(per_case_sorted[0], "best"),
         (per_case_sorted[len(per_case_sorted)//2], "median"),
         (per_case_sorted[-1], "worst")]

def animate(case_id, label):
    ci = [i for i, ff in enumerate(test_files)
          if int(np.load(ff)["case_id"]) == case_id][0]
    d = np.load(test_files[ci])
    U_true = d["U"].astype(np.float64)
    u_ar = Y_pred_ar[ci].transpose(1, 0, 2).reshape(T, 3*N_edge)
    U_pred = reconstruct_from_edge(u_ar)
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
        ax2.set_title("Predicted (AR-LSTM → POD)", fontsize=12)
        fig.suptitle(f"Case {case_id}  |  t = {float(time[frame]):.2f} s  "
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
    path = GIF_DIR / f"case_{case_id}_{label}_AR.gif"
    anim.save(path, writer=PillowWriter(fps=GIF_FPS))
    plt.close(fig)
    print(f"  saved: {path.name}")
    return str(path)

gif_paths = []
for rec, lab in picks:
    gif_paths.append(animate(rec["case_id"], lab))


# =====================================================
# SAVE SUMMARY
# =====================================================

summary = {
    "n_train": len(train_files), "n_val": len(val_files), "n_test": len(test_files),
    "lstm_edge_RMSE_mm": {
        "teacher_forced": {"full": tf_full*1000, "x": tf_x*1000,
                           "y": tf_y*1000, "z": tf_z*1000},
        "autoregressive": {"full": ar_full*1000, "x": ar_x*1000,
                           "y": ar_y*1000, "z": ar_z*1000},
    },
    "end_to_end_RMSE_mm": {
        "oracle_edges_to_POD":   mean_or * 1000,
        "TF_LSTM_edges_to_POD":  mean_tf * 1000,
        "AR_LSTM_edges_to_POD":  mean_ar * 1000,
    },
    "per_case": per_case,
    "gifs": gif_paths,
    "R": R,
}
with open(OUT_DIR / "table_lstm_results.json", "w") as fp:
    json.dump(summary, fp, indent=2)
print(f"\nSaved: {OUT_DIR/'table_lstm_results.json'}")
