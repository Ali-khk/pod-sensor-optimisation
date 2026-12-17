"""
trajectory_with_final_oracle.py
-------------------------------
Quick diagnostic: add the trajectory node's OWN FINAL position as an
oracle input feature, and see whether trajectory prediction error drops.

If error → near-zero, the bottleneck is information (drawn curve).
If error stays high, the bottleneck is model capacity.

Features (per trajectory node, per time step):
  x0_i, y0_i, z0_i             (initial position)
  ux_final_i, uy_final_i, uz_final_i  (final displacement - the ORACLE)
  theta_L(t), theta_R(t), t
  s(t), s(t) - x0_i

Target: u(t) for that trajectory node
"""

import os
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

# ----- config -----
CASES_DIR = Path(os.environ.get("POD_DATA_DIR", "data/npz_cases_full"))
TOOL_ORIGIN = np.array([0.0, 0.0, 0.0])
K_NEAREST = 10
ACTIVITY_THRESHOLD = 50
TEST_FRACTION = 0.20; VAL_FRACTION = 0.10; RANDOM_SEED = 42
EPOCHS = 80; BATCH = 8192; LR = 2e-3; HIDDEN = 128; LAYERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EDGE_NODE_IDS = [4211, 4323, 4328, 4332, 4337, 4342, 4347, 4352, 4357, 4362, 4367, 4372, 4377, 4382, 4387, 4213, 4212, 4396, 4401, 4406, 4411, 4416, 4421, 4426, 4431, 4436, 4441, 4446, 4451, 4456, 4461, 4214, 4314, 4309, 4305, 4300, 4295, 4290, 4285, 4280, 4275, 4270, 4265, 4260, 4255, 4250, 4245, 4240, 4235, 4230, 4225, 4220, 4469, 4474, 4479, 4484, 4489, 4494, 4499, 4504, 4509, 4514, 4519, 4524, 4529, 4534, 4539, 4541, 4546, 4551, 4556, 4561, 4566]

# ----- load -----
case_files = sorted(CASES_DIR.glob("case_*.npz"),
                    key=lambda p: int(p.stem.split("_")[1]))
rng = np.random.RandomState(RANDOM_SEED)
perm = rng.permutation(len(case_files))
n_test = int(len(case_files)*TEST_FRACTION)
n_val  = int((len(case_files)-n_test)*VAL_FRACTION)
test_files  = [case_files[i] for i in sorted(perm[:n_test].tolist())]
val_files   = [case_files[i] for i in sorted(perm[n_test:n_test+n_val].tolist())]
train_files = [case_files[i] for i in sorted(perm[n_test+n_val:].tolist())]

d0 = np.load(case_files[0])
N, T = d0["X0"].shape[0], d0["time"].shape[0]
node_ids = d0["node_ids"]
edge_id_set = set(EDGE_NODE_IDS)

traj_counts = np.zeros(N, dtype=int)
for f in case_files:
    d = np.load(f)
    for t in range(T):
        dxy = d["X0"][:, :2] + d["U"][t, :, :2]
        knn = np.argsort(np.linalg.norm(dxy - TOOL_ORIGIN[:2], axis=1))[:K_NEAREST]
        traj_counts[knn] += 1
traj_indices = np.where(traj_counts >= ACTIVITY_THRESHOLD)[0]
traj_indices = np.array([gi for gi in traj_indices if int(node_ids[gi]) not in edge_id_set])
N_traj = len(traj_indices)
X0 = d0["X0"]
traj_x0 = X0[traj_indices, 0].astype(np.float64)
print(f"trajectory nodes: {N_traj}")

# ----- calibrate k -----
per_arc, per_th = [], []
for f in case_files:
    d = np.load(f)
    pos = d["X0"][traj_indices] + d["U"][-1, traj_indices]
    order = np.argsort(traj_x0)
    seg = np.linalg.norm(np.diff(pos[order], axis=0), axis=1)
    per_arc.append(seg.sum()); per_th.append(abs(d["angles"][-1, 0]))
per_arc = np.array(per_arc); per_th = np.array(per_th)
K_CONST = float(np.sum(per_th*per_arc)/np.sum(per_arc**2))
print(f"k = {K_CONST:.1f} deg/m")

# ----- build dataset with FINAL POSITION ORACLE features -----
def build(files):
    Xs, Ys = [], []
    for f in files:
        d = np.load(f)
        angles = d["angles"]; time = d["time"]
        U = d["U"][:, traj_indices, :]                 # (T, Ntraj, 3)
        U_final = U[-1]                                # (Ntraj, 3)  ORACLE
        s_t = np.abs(angles[:, 0]) / K_CONST           # (T,)

        x0_b  = np.broadcast_to(traj_x0[None, :], (T, N_traj))                # (T, Ntraj)
        y0_b  = np.broadcast_to(X0[traj_indices, 1][None, :], (T, N_traj))
        z0_b  = np.broadcast_to(X0[traj_indices, 2][None, :], (T, N_traj))
        ufx_b = np.broadcast_to(U_final[:, 0][None, :], (T, N_traj))
        ufy_b = np.broadcast_to(U_final[:, 1][None, :], (T, N_traj))
        ufz_b = np.broadcast_to(U_final[:, 2][None, :], (T, N_traj))
        tL_b  = np.broadcast_to(angles[:, 0:1], (T, N_traj))
        tR_b  = np.broadcast_to(angles[:, 1:2], (T, N_traj))
        t_b   = np.broadcast_to(time[:, None], (T, N_traj))
        s_b   = np.broadcast_to(s_t[:, None], (T, N_traj))
        delta_b = s_b - x0_b
        feats = np.stack([x0_b, y0_b, z0_b, ufx_b, ufy_b, ufz_b,
                          tL_b, tR_b, t_b, s_b, delta_b], axis=-1)
        feats = feats.reshape(-1, 11)
        Xs.append(feats.astype(np.float32))
        Ys.append(U.reshape(-1, 3).astype(np.float32))
    return np.concatenate(Xs, 0), np.concatenate(Ys, 0)

print("Building datasets ...")
X_tr, Y_tr = build(train_files)
X_va, Y_va = build(val_files)
X_te, Y_te = build(test_files)
print(f"X_tr {X_tr.shape}")

x_mu = X_tr.mean(0); x_sd = X_tr.std(0) + 1e-8
y_mu = Y_tr.mean(0); y_sd = Y_tr.std(0) + 1e-8
def std(X, Y): return (X-x_mu)/x_sd, (Y-y_mu)/y_sd
def unstd_y(Y): return Y*y_sd + y_mu
Xn_tr, Yn_tr = std(X_tr, Y_tr); Xn_va, Yn_va = std(X_va, Y_va); Xn_te, _ = std(X_te, Y_te)

# ----- MLP -----
class MLP(nn.Module):
    def __init__(self, n_in, n_out, h=128, L=4):
        super().__init__()
        ls = [nn.Linear(n_in, h), nn.GELU()]
        for _ in range(L-1): ls += [nn.Linear(h, h), nn.GELU()]
        ls += [nn.Linear(h, n_out)]
        self.net = nn.Sequential(*ls)
    def forward(self, x): return self.net(x)

model = MLP(11, 3, HIDDEN, LAYERS).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.SmoothL1Loss()
Xt, Yt = torch.tensor(Xn_tr, device=DEVICE), torch.tensor(Yn_tr, device=DEVICE)
Xv, Yv = torch.tensor(Xn_va, device=DEVICE), torch.tensor(Yn_va, device=DEVICE)
Xe = torch.tensor(Xn_te, device=DEVICE)

best, best_state = 1e9, None
print(f"Training {EPOCHS} epochs ...")
for ep in range(EPOCHS):
    model.train()
    p = torch.randperm(Xt.shape[0], device=DEVICE)
    for i in range(0, Xt.shape[0], BATCH):
        idx = p[i:i+BATCH]
        opt.zero_grad()
        loss = loss_fn(model(Xt[idx]), Yt[idx])
        loss.backward(); opt.step()
    sched.step()
    model.eval()
    with torch.no_grad():
        vl = loss_fn(model(Xv), Yv).item()
    if vl < best: best = vl; best_state = {k: v.clone() for k,v in model.state_dict().items()}
    if ep % 20 == 0 or ep == EPOCHS-1:
        print(f"  ep {ep:3d}  val={vl:.4e}")
model.load_state_dict(best_state)

# ----- evaluate -----
model.eval()
with torch.no_grad():
    Y_pred = unstd_y(model(Xe).cpu().numpy())
Y_true = Y_te

rmse_full = float(np.sqrt(np.mean((Y_true-Y_pred)**2)))
rmse_x = float(np.sqrt(np.mean((Y_true[:,0]-Y_pred[:,0])**2)))
rmse_y = float(np.sqrt(np.mean((Y_true[:,1]-Y_pred[:,1])**2)))
rmse_z = float(np.sqrt(np.mean((Y_true[:,2]-Y_pred[:,2])**2)))
peak = float(np.max(np.linalg.norm(Y_true-Y_pred, axis=1)))

print("\n========== RESULT ==========")
print(f"Trajectory RMSE WITH final-position oracle:")
print(f"  full = {rmse_full*1000:.3f} mm   (previous without oracle: 4.30 mm)")
print(f"  x    = {rmse_x*1000:.3f} mm     (was 4.29 mm)")
print(f"  y    = {rmse_y*1000:.3f} mm     (was 6.02 mm)")
print(f"  z    = {rmse_z*1000:.3f} mm     (was 0.90 mm)")
print(f"  peak = {peak*1000:.3f} mm       (was 46.19 mm)")

# Verdict
if rmse_full < 1e-4:
    verdict = "DRAMATIC drop. Confirms info bottleneck — model can use the missing info."
elif rmse_full < 5e-4:
    verdict = "Significant drop. Info bottleneck is the dominant problem."
elif rmse_full < 1e-3:
    verdict = "Moderate drop. Info matters but model capacity also a factor."
else:
    verdict = "Small drop. Model capacity, not info, is the bottleneck."
print(f"\nverdict: {verdict}")

# Per-case breakdown for the 3 cases we made GIFs for
Y_pred_4d = Y_pred.reshape(len(test_files), T, N_traj, 3)
Y_true_4d = Y_true.reshape(len(test_files), T, N_traj, 3)
print("\nPer-case trajectory RMSE (the cases we animated earlier):")
for k, f in enumerate(test_files):
    cid = int(np.load(f)["case_id"])
    if cid in [145, 181, 128]:
        e = float(np.sqrt(np.mean((Y_pred_4d[k] - Y_true_4d[k])**2)))
        print(f"  case {cid}: {e*1000:.3f} mm")
