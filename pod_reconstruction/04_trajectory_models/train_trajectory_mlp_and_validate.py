"""
train_trajectory_mlp_and_validate.py
------------------------------------
Trains a small MLP to predict the displacement of the ~72 trajectory mesh
nodes from (cone_L, cone_R, time), then plugs the trained model into the
gappy-POD reconstruction pipeline and reports end-to-end accuracy on
held-out cases.

Pipeline at inference:
    cone_L(t), cone_R(t), t      -->  MLP        -->  u_traj(t)   (predicted)
    cone_L(t), cone_R(t), ...    -->  LSTM (TBD) -->  u_edge(t)   (oracle for now)
    [u_edge(t); u_traj(t)]        -->  POD inverse -->  a(t)
    u_full(t) = mean + Phi a(t)
"""

import os
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# =====================================================
# CONFIG
# =====================================================

CASES_DIR = Path(os.environ.get("POD_DATA_DIR", "data/npz_cases_full"))
OUT_DIR   = Path("outputs") / "trajectory_mlp"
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

# Trajectory-node identification: K-NN to tool origin, activity threshold
TOOL_ORIGIN          = np.array([0.0, 0.0, 0.0])
K_NEAREST            = 10
ACTIVITY_THRESHOLD   = 50    # gives ~72 high-activity nodes along the crease

# POD
R_FOR_RECONSTRUCTION = 30
LAMBDA_RIDGE         = 1e-8

# MLP
HIDDEN     = 256
N_LAYERS   = 4
EPOCHS     = 1500
BATCH_SIZE = 256
LR         = 1e-3
WEIGHT_DECAY = 1e-6

# Split
TEST_FRACTION = 0.20
VAL_FRACTION  = 0.10        # of the training cases (used during MLP fitting)
RANDOM_SEED   = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"DEVICE = {DEVICE}")


# =====================================================
# LOAD & SPLIT CASES
# =====================================================

case_files = sorted(CASES_DIR.glob("case_*.npz"),
                    key=lambda p: int(p.stem.split("_")[1]))
case_ids   = [int(p.stem.split("_")[1]) for p in case_files]

rng = np.random.RandomState(RANDOM_SEED)
perm = rng.permutation(len(case_files))
n_test  = int(len(case_files) * TEST_FRACTION)
n_val_t = int((len(case_files) - n_test) * VAL_FRACTION)
test_idx  = sorted(perm[:n_test].tolist())
val_idx   = sorted(perm[n_test:n_test+n_val_t].tolist())
train_idx = sorted(perm[n_test+n_val_t:].tolist())

train_files = [case_files[i] for i in train_idx]
val_files   = [case_files[i] for i in val_idx]
test_files  = [case_files[i] for i in test_idx]
print(f"train={len(train_files)}  val={len(val_files)}  test={len(test_files)}")


# =====================================================
# IDENTIFY TRAJECTORY NODES (ACTIVITY ≥ 50)
# =====================================================

d0 = np.load(case_files[0])
N  = d0["X0"].shape[0]
T  = d0["time"].shape[0]
node_ids = d0["node_ids"]
node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
edge_id_set = set(int(x) for x in EDGE_NODE_IDS)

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
print(f"trajectory nodes (activity >= {ACTIVITY_THRESHOLD}): {len(traj_indices)}")

edge_indices = np.array([node_to_idx[i] for i in EDGE_NODE_IDS
                         if i in node_to_idx])


# =====================================================
# BUILD TRAJECTORY DATASET FOR THE MLP
# Inputs (per time-step):  cone_L (deg), cone_R (deg), t (s)
# Outputs (per time-step): u_traj  (n_traj * 3,)  displacement, meters
# =====================================================

def case_to_arrays(file):
    d = np.load(file)
    Tt = d["time"].shape[0]
    angles = d["angles"]                   # (T, 2) deg
    time   = d["time"][:, None]            # (T, 1)
    X_case = np.concatenate([angles, time], axis=1)            # (T, 3)
    Y_case = d["U"][:, traj_indices, :].reshape(Tt, -1)        # (T, 3*Ntraj)
    return X_case.astype(np.float32), Y_case.astype(np.float32)


def stack_cases(files):
    Xs, Ys = [], []
    for f in files:
        x, y = case_to_arrays(f)
        Xs.append(x); Ys.append(y)
    return np.concatenate(Xs, 0), np.concatenate(Ys, 0)


X_train, Y_train = stack_cases(train_files)
X_val,   Y_val   = stack_cases(val_files)
X_test,  Y_test  = stack_cases(test_files)
print(f"X_train {X_train.shape}, Y_train {Y_train.shape}")

# Per-feature standardization
x_mu  = X_train.mean(0); x_sd = X_train.std(0) + 1e-8
y_mu  = Y_train.mean(0); y_sd = Y_train.std(0) + 1e-8

def stdize(X, Y):
    return (X - x_mu) / x_sd, (Y - y_mu) / y_sd

def unstdize_y(Yn):
    return Yn * y_sd + y_mu

Xn_tr, Yn_tr = stdize(X_train, Y_train)
Xn_va, Yn_va = stdize(X_val,   Y_val)
Xn_te, Yn_te = stdize(X_test,  Y_test)


# =====================================================
# MLP
# =====================================================

class TrajMLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=256, n_layers=4):
        super().__init__()
        layers = [nn.Linear(n_in, hidden), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, n_out)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

n_in  = X_train.shape[1]
n_out = Y_train.shape[1]
model = TrajMLP(n_in, n_out, HIDDEN, N_LAYERS).to(DEVICE)
print(model)

opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.MSELoss()

Xn_tr_t = torch.tensor(Xn_tr, dtype=torch.float32, device=DEVICE)
Yn_tr_t = torch.tensor(Yn_tr, dtype=torch.float32, device=DEVICE)
Xn_va_t = torch.tensor(Xn_va, dtype=torch.float32, device=DEVICE)
Yn_va_t = torch.tensor(Yn_va, dtype=torch.float32, device=DEVICE)
Xn_te_t = torch.tensor(Xn_te, dtype=torch.float32, device=DEVICE)

best_val = float('inf')
best_state = None
history = []
n_train = Xn_tr_t.shape[0]

print("\nTraining ...")
for ep in range(EPOCHS):
    model.train()
    perm_b = torch.randperm(n_train, device=DEVICE)
    train_loss = 0.0
    for i in range(0, n_train, BATCH_SIZE):
        idx = perm_b[i:i+BATCH_SIZE]
        x = Xn_tr_t[idx]; y = Yn_tr_t[idx]
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        train_loss += loss.item() * x.shape[0]
    train_loss /= n_train
    sched.step()

    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(Xn_va_t), Yn_va_t).item()
    history.append((ep, train_loss, val_loss))
    if val_loss < best_val:
        best_val = val_loss
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if ep % 200 == 0 or ep == EPOCHS - 1:
        print(f"  epoch {ep:5d} | train MSE={train_loss:.4e} | val MSE={val_loss:.4e}")

print(f"\nbest val MSE = {best_val:.4e}")
model.load_state_dict(best_state)


# =====================================================
# EVAL: TRAJECTORY-ONLY (predicted vs true)
# =====================================================

model.eval()
with torch.no_grad():
    Yn_pred_test = model(Xn_te_t).cpu().numpy()
Y_pred_test = unstdize_y(Yn_pred_test)            # (S_test, 3*Ntraj)
Y_pred_test = Y_pred_test.reshape(-1, len(traj_indices), 3)
Y_true_test = Y_test.reshape(-1, len(traj_indices), 3)

rmse_tot = float(np.sqrt(np.mean((Y_true_test - Y_pred_test) ** 2)))
rmse_x   = float(np.sqrt(np.mean((Y_true_test[..., 0] - Y_pred_test[..., 0]) ** 2)))
rmse_y   = float(np.sqrt(np.mean((Y_true_test[..., 1] - Y_pred_test[..., 1]) ** 2)))
rmse_z   = float(np.sqrt(np.mean((Y_true_test[..., 2] - Y_pred_test[..., 2]) ** 2)))
peak_err = float(np.max(np.linalg.norm(Y_true_test - Y_pred_test, axis=2)))
print(f"\nTrajectory-only test errors (held-out cases):")
print(f"  RMSE total = {rmse_tot:.3e} m")
print(f"  RMSE x/y/z = {rmse_x:.3e} / {rmse_y:.3e} / {rmse_z:.3e}")
print(f"  peak per-node-per-step error = {peak_err:.3e} m")


# =====================================================
# BUILD POD BASIS FROM TRAIN CASES
# (TRAJ MLP and POD basis are both trained on train_files,
# so test cases are truly held out.)
# =====================================================

print("\nBuilding POD basis from train cases ...")
S = len(train_files) * T
X_snap = np.empty((3 * N, S), dtype=np.float64)
s = 0
for f in train_files:
    d = np.load(f)
    X_snap[:, s:s+T] = d["U"].reshape(T, 3*N).astype(np.float64).T
    s += T
mean_pod = X_snap.mean(axis=1)
Xc = X_snap - mean_pod[:, None]
K_mat = Xc.T @ Xc
ev, evec = np.linalg.eigh(K_mat)
ev = ev[::-1]; evec = evec[:, ::-1]
ev = np.clip(ev, 0.0, None)
sig = np.sqrt(ev)
tol = sig.max() * 1e-12
keep = sig > tol
Phi_full = (Xc @ evec[:, keep]) / sig[keep][None, :]
sig = sig[keep]
energy = np.cumsum(sig**2) / sig.sum()**2 if False else np.cumsum(sig**2) / np.sum(sig**2)
print(f"effective rank = {len(sig)}  |  energy at R={R_FOR_RECONSTRUCTION}: "
      f"{100*energy[R_FOR_RECONSTRUCTION-1]:.4f}%")

def dofs(ix): return np.concatenate([[3*i, 3*i+1, 3*i+2] for i in ix])
edge_dofs = dofs(edge_indices)
traj_dofs = dofs(traj_indices)
both_dofs = np.concatenate([edge_dofs, traj_dofs])

R = R_FOR_RECONSTRUCTION
Phi = Phi_full[:, :R].astype(np.float64)


# =====================================================
# END-TO-END POD RECONSTRUCTION ON TEST CASES
#   Three conditions:
#     (A) ORACLE-edges + ORACLE-trajectory       (best possible)
#     (B) ORACLE-edges + PREDICTED-trajectory    (this experiment)
#     (C) ORACLE-edges only                       (baseline)
# =====================================================

def reconstruct(u_sensor, sensor_dofs):
    """u_sensor (T, n_sens) → reconstructed full field (T, N, 3)."""
    Phi_s   = Phi[sensor_dofs, :]
    mean_s  = mean_pod[sensor_dofs]
    A       = Phi_s.T @ Phi_s + LAMBDA_RIDGE * np.eye(R)
    A_inv   = np.linalg.inv(A)
    B       = Phi_s.T
    Tt = u_sensor.shape[0]
    U_full = np.empty((Tt, N, 3), dtype=np.float64)
    for t in range(Tt):
        rhs = B @ (u_sensor[t] - mean_s)
        a = A_inv @ rhs
        U_full[t] = (mean_pod + Phi @ a).reshape(N, 3)
    return U_full

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


print("\n=== END-TO-END TEST: edges (oracle) + trajectory  ===")
results_A, results_B, results_C = [], [], []

# We need predictions per case. Re-batch test predictions by case.
ts_per_case = T
preds_by_case = Y_pred_test.reshape(len(test_files), T,
                                    len(traj_indices), 3)

for k, f in enumerate(test_files):
    d = np.load(f)
    U_true = d["U"].astype(np.float64)               # (T,N,3)
    case_id = int(d["case_id"])

    # Oracle full sensor vectors
    u_edge_or  = U_true.reshape(T, 3*N)[:, edge_dofs]
    u_traj_or  = U_true.reshape(T, 3*N)[:, traj_dofs]
    # Predicted trajectory sensor vectors
    u_traj_pr  = preds_by_case[k].reshape(T, -1)     # (T, 3*Ntraj)

    # (A) oracle edges + oracle trajectory
    sA = np.concatenate([u_edge_or, u_traj_or], axis=1)
    UA = reconstruct(sA, both_dofs)
    # (B) oracle edges + predicted trajectory
    sB = np.concatenate([u_edge_or, u_traj_pr], axis=1)
    UB = reconstruct(sB, both_dofs)
    # (C) oracle edges only
    UC = reconstruct(u_edge_or, edge_dofs)

    rA = rmse(U_true, UA); rA_z = rmse(U_true[...,2], UA[...,2])
    rB = rmse(U_true, UB); rB_z = rmse(U_true[...,2], UB[...,2])
    rC = rmse(U_true, UC); rC_z = rmse(U_true[...,2], UC[...,2])

    results_A.append((case_id, rA, rA_z))
    results_B.append((case_id, rB, rB_z))
    results_C.append((case_id, rC, rC_z))

def mean_rmse(lst, col):
    return float(np.mean([r[col] for r in lst]))

print(f"\n                            full RMSE     Z RMSE")
print(f"(A) oracle e + oracle t     {mean_rmse(results_A,1):.3e}    {mean_rmse(results_A,2):.3e}")
print(f"(B) oracle e + predicted t  {mean_rmse(results_B,1):.3e}    {mean_rmse(results_B,2):.3e}")
print(f"(C) oracle e (no traj)      {mean_rmse(results_C,1):.3e}    {mean_rmse(results_C,2):.3e}")


# =====================================================
# FIGURES
# =====================================================

# (1) training curve
hist = np.array(history)
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogy(hist[:, 0], hist[:, 1], label="train")
ax.semilogy(hist[:, 0], hist[:, 2], label="val")
ax.set_xlabel("epoch"); ax.set_ylabel("MSE (standardized)")
ax.set_title("Trajectory MLP training curve")
ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "training_curve.png", dpi=150)
plt.close(fig)

# (2) example case: predicted vs true trajectory in 3D + per-step
k_show = 0
case_id_show = int(np.load(test_files[k_show])["case_id"])

X0 = np.load(test_files[k_show])["X0"]
U_true_case = np.load(test_files[k_show])["U"]
traj_true = X0[traj_indices][None] + U_true_case[:, traj_indices, :]  # (T,Ntraj,3)
traj_pred = X0[traj_indices][None] + preds_by_case[k_show]            # (T,Ntraj,3)

fig = plt.figure(figsize=(13, 5))
ax = fig.add_subplot(121, projection="3d")
for t in [0, 5, 10, 15, T-1]:
    ax.plot(traj_true[t, :, 0], traj_true[t, :, 1], traj_true[t, :, 2],
            "-", c="black", alpha=0.5, lw=1, label="true" if t == 0 else None)
    ax.plot(traj_pred[t, :, 0], traj_pred[t, :, 1], traj_pred[t, :, 2],
            "o", c="tab:red", alpha=0.7, ms=3, label="predicted" if t == 0 else None)
ax.set_title(f"Trajectory: case {case_id_show}, several time steps")
ax.legend(); ax.view_init(20, 45)

ax2 = fig.add_subplot(122)
err_per_node = np.linalg.norm(traj_true - traj_pred, axis=2)  # (T,Ntraj)
im = ax2.imshow(err_per_node*1000, aspect="auto", cmap="magma",
                origin="lower")
ax2.set_xlabel("trajectory node index")
ax2.set_ylabel("time step")
ax2.set_title(f"per-node error (mm), case {case_id_show}")
fig.colorbar(im, ax=ax2, label="error (mm)")
fig.tight_layout()
fig.savefig(OUT_DIR / "trajectory_predictions.png", dpi=150)
plt.close(fig)

# (3) compare A/B/C as bar chart per test case
fig, ax = plt.subplots(figsize=(13, 4.5))
ids = [r[0] for r in results_A]
xs = np.arange(len(ids))
ax.bar(xs - 0.25, [r[1]*1000 for r in results_C], width=0.25,
       label="C: oracle edges only")
ax.bar(xs       , [r[1]*1000 for r in results_B], width=0.25,
       label="B: oracle edges + MLP trajectory")
ax.bar(xs + 0.25, [r[1]*1000 for r in results_A], width=0.25,
       label="A: oracle edges + oracle trajectory")
ax.set_xticks(xs); ax.set_xticklabels(ids, rotation=45, fontsize=8)
ax.set_xlabel("case ID")
ax.set_ylabel("full-field RMSE (mm)")
ax.set_title("End-to-end POD reconstruction RMSE per held-out test case")
ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "per_case_comparison.png", dpi=150)
plt.close(fig)

# Save
with open(OUT_DIR / "summary.json", "w") as fp:
    json.dump({
        "n_train": len(train_files), "n_val": len(val_files), "n_test": len(test_files),
        "n_traj_nodes": int(len(traj_indices)),
        "trajectory_only_rmse": rmse_tot,
        "trajectory_only_rmse_xyz": [rmse_x, rmse_y, rmse_z],
        "trajectory_only_peak": peak_err,
        "POD_R": R,
        "end_to_end": {
            "A_oracle_edges_oracle_traj_mean_RMSE":    mean_rmse(results_A, 1),
            "B_oracle_edges_predicted_traj_mean_RMSE": mean_rmse(results_B, 1),
            "C_oracle_edges_only_mean_RMSE":           mean_rmse(results_C, 1),
            "A_RMSE_Z": mean_rmse(results_A, 2),
            "B_RMSE_Z": mean_rmse(results_B, 2),
            "C_RMSE_Z": mean_rmse(results_C, 2),
        },
    }, fp, indent=2)
print(f"\nFigures and summary written to {OUT_DIR}")

# Save the trained model + scalers for later use
torch.save({
    "state_dict":   model.state_dict(),
    "x_mu":         x_mu, "x_sd": x_sd,
    "y_mu":         y_mu, "y_sd": y_sd,
    "traj_indices": traj_indices,
    "node_ids":     node_ids,
    "hidden":       HIDDEN,
    "n_layers":     N_LAYERS,
}, OUT_DIR / "trajectory_mlp.pt")
print(f"Model saved to {OUT_DIR/'trajectory_mlp.pt'}")
