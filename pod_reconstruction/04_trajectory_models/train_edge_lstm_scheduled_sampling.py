"""
train_edge_lstm_scheduled_sampling.py
-------------------------------------
Scheduled sampling fix for the autoregressive drift problem.

During training, we replace the "teacher" prev-position with the LSTM's own
previous prediction with probability p(epoch), which ramps from 0 → ~0.7
across training. By the end of training, the model has practiced making
forward roll-outs and stays stable autoregressively.

We unroll training in time (one LSTM cell step at a time), feeding either
the true previous displacement or the model's own previous prediction.

Compared to the prior LSTM:
  - same architecture, same I/O
  - just changes how `prev` is computed at training time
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
OUT_DIR   = Path("outputs") / "lstm_sched_samp"
GIF_DIR   = OUT_DIR / "gifs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GIF_DIR.mkdir(parents=True, exist_ok=True)

EDGE_NODE_IDS = [
    4211, 4323, 4328, 4332, 4337, 4342, 4347, 4352, 4357, 4362, 4367,
    4372, 4377, 4382, 4387, 4213, 4212, 4396, 4401, 4406, 4411, 4416,
    4421, 4426, 4431, 4436, 4441, 4446, 4451, 4456, 4461, 4214, 4314,
    4309, 4305, 4300, 4295, 4290, 4285, 4280, 4275, 4270, 4265, 4260,
    4255, 4250, 4245, 4240, 4235, 4230, 4225, 4220, 4469, 4474, 4479,
    4484, 4489, 4494, 4499, 4504, 4509, 4514, 4519, 4524, 4529, 4534,
    4539, 4541, 4546, 4551, 4556, 4561, 4566,
]
TEST_FRACTION, VAL_FRACTION, RANDOM_SEED = 0.20, 0.10, 42

HIDDEN, N_LAYERS = 96, 2
EPOCHS = 80
BATCH_CASES = 16
LR, WD = 3e-3, 1e-6

# Scheduled sampling schedule:  p_use_pred(epoch) goes 0 → P_MAX linearly
P_MAX           = 0.7
P_WARMUP_FRAC   = 0.15      # first 15% of epochs: pure teacher forcing

R_HEADLINE = 15
LAMBDA_RIDGE = 1e-8
GIF_FPS = 5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"DEVICE = {DEVICE}")

# =====================================================
# LOAD + SPLIT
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
edge_indices = np.array([node_to_idx[i] for i in EDGE_NODE_IDS])
N_edge = len(edge_indices)
edge_X0 = d0["X0"][edge_indices].astype(np.float32)

def load_case(f):
    d = np.load(f)
    U_edge = d["U"][:, edge_indices, :].astype(np.float32)          # (T, N_edge, 3)
    U_edge = np.transpose(U_edge, (1, 0, 2))                         # (N_edge, T, 3)
    angles = d["angles"].astype(np.float32)                          # (T, 2)
    time   = d["time"].astype(np.float32)                            # (T,)
    return U_edge, angles, time

print("Loading cases ...")
U_train  = np.stack([load_case(f)[0] for f in train_files])          # (Nc, N_edge, T, 3)
A_train  = np.stack([load_case(f)[1] for f in train_files])          # (Nc, T, 2)
T_train  = np.stack([load_case(f)[2] for f in train_files])          # (Nc, T)
U_val    = np.stack([load_case(f)[0] for f in val_files])
A_val    = np.stack([load_case(f)[1] for f in val_files])
T_val    = np.stack([load_case(f)[2] for f in val_files])
U_test   = np.stack([load_case(f)[0] for f in test_files])
A_test   = np.stack([load_case(f)[1] for f in test_files])
T_test   = np.stack([load_case(f)[2] for f in test_files])
print(f"U_train: {U_train.shape}")

# Scalers - fit on teacher-forced features and targets from training
def build_feats_TF(U, A, t):
    """For each (case, edge, time): features (X0, prev_TRUE, t, theta_L, theta_R)."""
    Nc = U.shape[0]
    X0_b = np.broadcast_to(edge_X0[None, :, None, :], (Nc, N_edge, T, 3)).copy()
    prev = np.empty_like(X0_b)
    prev[:, :, 0, :] = X0_b[:, :, 0, :]                  # at t=0, prev = X0
    prev[:, :, 1:, :] = X0_b[:, :, 1:, :] + U[:, :, :-1, :]
    t_b  = np.broadcast_to(t[:, None, :, None], (Nc, N_edge, T, 1))
    A_b  = np.broadcast_to(A[:, None, :, :], (Nc, N_edge, T, 2))
    return np.concatenate([X0_b, prev, t_b, A_b], axis=-1).astype(np.float32)

X_tr = build_feats_TF(U_train, A_train, T_train)
Y_tr = U_train.astype(np.float32)
X_va = build_feats_TF(U_val,   A_val,   T_val)
Y_va = U_val.astype(np.float32)

x_mu = X_tr.reshape(-1, 9).mean(0).astype(np.float32)
x_sd = (X_tr.reshape(-1, 9).std(0) + 1e-8).astype(np.float32)
y_mu = Y_tr.reshape(-1, 3).mean(0).astype(np.float32)
y_sd = (Y_tr.reshape(-1, 3).std(0) + 1e-8).astype(np.float32)


# =====================================================
# MODEL
# =====================================================

class EdgeLSTMCell(nn.Module):
    """Multi-layer LSTM that we can unroll one step at a time, exposing hidden state."""
    def __init__(self, fin=9, hidden=96, n_layers=2, fout=3):
        super().__init__()
        self.lstm = nn.LSTM(fin, hidden, n_layers, batch_first=True)
        self.head = nn.Linear(hidden, fout)
    def step(self, x_t, h):
        # x_t: (B, 1, fin) -> (B, 1, fout), updated hidden
        out, h = self.lstm(x_t, h)
        return self.head(out), h

model = EdgeLSTMCell(9, HIDDEN, N_LAYERS, 3).to(DEVICE)
opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.SmoothL1Loss()
print(f"params: {sum(p.numel() for p in model.parameters()):,}")

# Convenience: pre-compute tensors that don't change per epoch
def tens(x): return torch.tensor(x, dtype=torch.float32, device=DEVICE)
x_mu_t = tens(x_mu); x_sd_t = tens(x_sd)
y_mu_t = tens(y_mu); y_sd_t = tens(y_sd)
edge_X0_t = tens(edge_X0)                                              # (N_edge, 3)

# Training tensors per case
U_train_t = tens(U_train)                                              # (Nc, N_edge, T, 3)
A_train_t = tens(A_train)                                              # (Nc, T, 2)
T_train_t = tens(T_train)                                              # (Nc, T)
U_val_t   = tens(U_val); A_val_t = tens(A_val); T_val_t = tens(T_val)


def unroll_with_ss(U, A, t, p_use_pred):
    """
    Unrolls one epoch (or one batch of cases) with scheduled sampling.
    U: (B, N_edge, T, 3) true displacements (for loss & for prev when teacher-forced)
    A: (B, T, 2), t: (B, T)
    p_use_pred: probability in [0,1] of replacing prev with model's own prediction

    Returns:
        loss (scalar)
        preds (B, N_edge, T, 3) in real units (denormalized)
    """
    B = U.shape[0]
    Btot = B * N_edge
    h = None
    preds = []                  # list of (B, N_edge, 3) per time step
    u_prev = torch.zeros((B, N_edge, 3), device=DEVICE)  # t=0 displacement = 0

    losses = []
    for t_step in range(T):
        # decide prev source per (case, edge)
        if t_step == 0:
            prev_disp = u_prev                                          # zeros at t=0
        else:
            if p_use_pred > 0.0:
                mask = (torch.rand(B, N_edge, 1, device=DEVICE) < p_use_pred).float()
            else:
                mask = torch.zeros(B, N_edge, 1, device=DEVICE)
            true_prev = U[:, :, t_step-1, :]
            prev_disp = mask * u_prev + (1.0 - mask) * true_prev

        prev_pos = edge_X0_t[None, :, :] + prev_disp                    # (B, N_edge, 3)
        X0_b     = edge_X0_t[None, :, :].expand(B, N_edge, 3)
        t_b      = t[:, t_step:t_step+1].unsqueeze(1).expand(B, N_edge, 1)
        A_b      = A[:, t_step:t_step+1, :].expand(B, N_edge, 2)
        feat     = torch.cat([X0_b, prev_pos, t_b, A_b], dim=-1)        # (B, N_edge, 9)
        feat_n   = (feat - x_mu_t) / x_sd_t
        x_in     = feat_n.reshape(Btot, 1, 9)
        y_n, h   = model.step(x_in, h)                                  # (Btot, 1, 3)
        y_pred   = (y_n.squeeze(1) * y_sd_t + y_mu_t).reshape(B, N_edge, 3)
        preds.append(y_pred)

        y_true = U[:, :, t_step, :]
        y_pred_n = y_n.reshape(B, N_edge, 3)
        y_true_n = (y_true - y_mu_t) / y_sd_t
        losses.append(loss_fn(y_pred_n, y_true_n))
        u_prev = y_pred.detach()      # use detached so AR-prev doesn't leak grads

    loss = torch.stack(losses).mean()
    preds = torch.stack(preds, dim=2)                                   # (B, N_edge, T, 3)
    return loss, preds


# =====================================================
# TRAINING LOOP WITH SCHEDULED SAMPLING
# =====================================================

n_cases = U_train_t.shape[0]
warm_e  = int(P_WARMUP_FRAC * EPOCHS)
history = []
best_val = float("inf"); best_state = None

print(f"\nTraining {EPOCHS} epochs (scheduled sampling) ...")
for ep in range(EPOCHS):
    # ramp p
    if ep < warm_e:
        p_use = 0.0
    else:
        p_use = P_MAX * (ep - warm_e) / max(1, EPOCHS - warm_e - 1)
        p_use = min(P_MAX, p_use)

    model.train()
    perm_b = torch.randperm(n_cases, device=DEVICE)
    tot = 0.0; nseen = 0
    for i in range(0, n_cases, BATCH_CASES):
        idx = perm_b[i:i+BATCH_CASES]
        Ub  = U_train_t[idx]; Ab = A_train_t[idx]; tb = T_train_t[idx]
        opt.zero_grad()
        loss, _ = unroll_with_ss(Ub, Ab, tb, p_use)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item() * idx.shape[0]; nseen += idx.shape[0]
    sched.step()
    tr_loss = tot / nseen

    # validation: fully AR (p_use=1) so we measure real deployable loss
    model.eval()
    with torch.no_grad():
        v_loss, _ = unroll_with_ss(U_val_t, A_val_t, T_val_t, p_use_pred=1.0)
    history.append((ep, tr_loss, float(v_loss.item()), p_use))
    if v_loss.item() < best_val:
        best_val = v_loss.item()
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if ep % 10 == 0 or ep == EPOCHS-1:
        print(f"  ep {ep:4d}  p={p_use:.2f}  train={tr_loss:.4e}  val(AR)={v_loss.item():.4e}")

model.load_state_dict(best_state)
print(f"best val (AR) = {best_val:.4e}")


# =====================================================
# EVALUATION on test set: TF + AR
# =====================================================

U_test_t = tens(U_test); A_test_t = tens(A_test); T_test_t = tens(T_test)
model.eval()
with torch.no_grad():
    _, Y_pred_tf_t = unroll_with_ss(U_test_t, A_test_t, T_test_t, p_use_pred=0.0)
    _, Y_pred_ar_t = unroll_with_ss(U_test_t, A_test_t, T_test_t, p_use_pred=1.0)
Y_pred_tf = Y_pred_tf_t.cpu().numpy()
Y_pred_ar = Y_pred_ar_t.cpu().numpy()
Y_te      = U_test

def rmse(a, b): return float(np.sqrt(np.mean((a-b)**2)))

tf_full = rmse(Y_te, Y_pred_tf)
ar_full = rmse(Y_te, Y_pred_ar)
print("\nLSTM edge-node RMSE (mm):")
print(f"  TF  full = {tf_full*1000:.3f}")
print(f"  AR  full = {ar_full*1000:.3f}")


# =====================================================
# POD + END-TO-END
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

def dofs(ix): return np.concatenate([[3*i, 3*i+1, 3*i+2] for i in ix])
edge_dofs = dofs(edge_indices)
Phi_s = Phi[edge_dofs, :]; mean_s = mean_pod[edge_dofs]
A_pod = Phi_s.T @ Phi_s + LAMBDA_RIDGE * np.eye(R)
A_inv = np.linalg.inv(A_pod)

def reconstruct(u_edge_T_3Ne):
    rhs = (u_edge_T_3Ne - mean_s) @ Phi_s
    a = rhs @ A_inv.T
    U = (a @ Phi.T) + mean_pod
    return U.reshape(T, N, 3)

per_case = []
for ci, f in enumerate(test_files):
    d = np.load(f)
    U_true = d["U"].astype(np.float64)
    u_or = U_true.reshape(T, 3*N)[:, edge_dofs]
    U_or = reconstruct(u_or)
    u_tf = Y_pred_tf[ci].transpose(1, 0, 2).reshape(T, 3*N_edge)
    U_tf = reconstruct(u_tf)
    u_ar = Y_pred_ar[ci].transpose(1, 0, 2).reshape(T, 3*N_edge)
    U_ar = reconstruct(u_ar)
    per_case.append({
        "case_id": int(d["case_id"]),
        "RMSE_oracle": rmse(U_true, U_or),
        "RMSE_TF":     rmse(U_true, U_tf),
        "RMSE_AR":     rmse(U_true, U_ar),
        "RMSE_z_AR":   rmse(U_true[..., 2], U_ar[..., 2]),
    })

m_or = float(np.mean([r["RMSE_oracle"] for r in per_case]))
m_tf = float(np.mean([r["RMSE_TF"]     for r in per_case]))
m_ar = float(np.mean([r["RMSE_AR"]     for r in per_case]))
print("\nEnd-to-end POD reconstruction (mean over 26 test cases, mm):")
print(f"  ORACLE  edges → POD : {m_or*1000:.3f}")
print(f"  TF-LSTM edges → POD : {m_tf*1000:.3f}")
print(f"  AR-LSTM edges → POD : {m_ar*1000:.3f}   ← DEPLOYABLE")


# =====================================================
# FIGURES
# =====================================================

hist = np.array(history)
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(hist[:, 0], hist[:, 1], label="train (mixed)")
ax.semilogy(hist[:, 0], hist[:, 2], label="val (full AR)")
ax2 = ax.twinx()
ax2.plot(hist[:, 0], hist[:, 3], "g--", alpha=0.6, label="p(use pred)")
ax2.set_ylabel("p(use prev prediction)", color="green")
ax2.set_ylim(0, 1)
ax.set_xlabel("epoch"); ax.set_ylabel("loss")
ax.set_title("LSTM training with scheduled sampling")
ax.grid(True, alpha=0.3); ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(OUT_DIR / "fig_training_curve.png", dpi=150)
plt.close(fig)

# bar chart per case
per_case_sorted = sorted(per_case, key=lambda r: r["RMSE_AR"])
ids = [r["case_id"] for r in per_case_sorted]
xs = np.arange(len(ids))
w = 0.27
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.bar(xs - w, [r["RMSE_oracle"]*1000 for r in per_case_sorted], width=w,
       label=f"oracle (mean {m_or*1000:.2f} mm)", color="tab:green")
ax.bar(xs,     [r["RMSE_TF"]*1000     for r in per_case_sorted], width=w,
       label=f"TF (mean {m_tf*1000:.2f} mm)", color="tab:blue")
ax.bar(xs + w, [r["RMSE_AR"]*1000     for r in per_case_sorted], width=w,
       label=f"AR (mean {m_ar*1000:.2f} mm)", color="tab:orange")
ax.set_xticks(xs); ax.set_xticklabels(ids, rotation=45, fontsize=8)
ax.set_xlabel("test case (sorted by AR RMSE)"); ax.set_ylabel("full-field RMSE (mm)")
ax.set_title(f"End-to-end POD reconstruction error  (R={R}, scheduled sampling)")
ax.grid(True, alpha=0.3, axis="y"); ax.legend()
fig.tight_layout(); fig.savefig(OUT_DIR / "fig_endtoend_compare.png", dpi=150)
plt.close(fig)

# Animations: best / median / worst AR
def animate(case_id, label):
    ci = [i for i, ff in enumerate(test_files)
          if int(np.load(ff)["case_id"]) == case_id][0]
    d = np.load(test_files[ci])
    U_true = d["U"].astype(np.float64)
    u_ar = Y_pred_ar[ci].transpose(1, 0, 2).reshape(T, 3*N_edge)
    U_pred = reconstruct(u_ar)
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
        ax2.set_title("Predicted (AR-LSTM + sched samp → POD)", fontsize=12)
        fig.suptitle(f"Case {case_id}  |  t = {float(time[frame]):.2f} s  "
                     f"|  {label}", fontsize=11, y=0.98)
        for ax in (ax1, ax2):
            ax.set_xlim(lims[0]); ax.set_ylim(lims[1]); ax.set_zlim(lims[2])
            ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
            try: ax.set_box_aspect((1,1,1))
            except Exception: pass
            ax.view_init(elev=22, azim=-60)
        return []
    anim = FuncAnimation(fig, upd, frames=T, interval=200, blit=False)
    path = GIF_DIR / f"case_{case_id}_{label}_AR_ss.gif"
    anim.save(path, writer=PillowWriter(fps=GIF_FPS))
    plt.close(fig)
    return str(path)

picks = [(per_case_sorted[0], "best"),
         (per_case_sorted[len(per_case_sorted)//2], "median"),
         (per_case_sorted[-1], "worst")]
gif_paths = [animate(rec["case_id"], lab) for rec, lab in picks]

# Save
summary = {
    "scheduled_sampling": {"p_max": P_MAX, "warmup_frac": P_WARMUP_FRAC,
                           "epochs": EPOCHS},
    "lstm_edge_RMSE_mm": {"TF": tf_full*1000, "AR": ar_full*1000},
    "endtoend_mean_RMSE_mm": {
        "oracle":  m_or * 1000,
        "TF_LSTM": m_tf * 1000,
        "AR_LSTM": m_ar * 1000,
    },
    "per_case": per_case,
    "gifs": gif_paths,
}
with open(OUT_DIR / "table_results.json", "w") as fp:
    json.dump(summary, fp, indent=2)

torch.save({
    "state_dict": model.state_dict(),
    "x_mu": x_mu, "x_sd": x_sd, "y_mu": y_mu, "y_sd": y_sd,
}, OUT_DIR / "edge_lstm_ss.pt")
print(f"\nSaved: {OUT_DIR}")
