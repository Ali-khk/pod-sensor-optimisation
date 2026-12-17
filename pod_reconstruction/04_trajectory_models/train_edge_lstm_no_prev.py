"""
train_edge_lstm_no_prev.py
--------------------------
LSTM without the 'prev_position' input. Features per (case, edge, time):
    [X0, Y0, Z0, t, theta_L, theta_R]                 # 6 features
Target:
    [u_x, u_y, u_z]
The LSTM's hidden state carries the time history; we never feed displacement
back as input. By construction, teacher-forced and autoregressive are the same.
This eliminates exposure bias.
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

# ----- config -----
CASES_DIR = Path(os.environ.get("POD_DATA_DIR", "data/npz_cases_full"))
OUT_DIR   = Path("outputs") / "lstm_no_prev"
GIF_DIR   = OUT_DIR / "gifs"
OUT_DIR.mkdir(parents=True, exist_ok=True); GIF_DIR.mkdir(parents=True, exist_ok=True)
EDGE_NODE_IDS = [4211, 4323, 4328, 4332, 4337, 4342, 4347, 4352, 4357, 4362, 4367, 4372, 4377, 4382, 4387, 4213, 4212, 4396, 4401, 4406, 4411, 4416, 4421, 4426, 4431, 4436, 4441, 4446, 4451, 4456, 4461, 4214, 4314, 4309, 4305, 4300, 4295, 4290, 4285, 4280, 4275, 4270, 4265, 4260, 4255, 4250, 4245, 4240, 4235, 4230, 4225, 4220, 4469, 4474, 4479, 4484, 4489, 4494, 4499, 4504, 4509, 4514, 4519, 4524, 4529, 4534, 4539, 4541, 4546, 4551, 4556, 4561, 4566]
TEST_FRACTION, VAL_FRACTION, SEED = 0.20, 0.10, 42
HIDDEN, N_LAYERS = 128, 2
EPOCHS, BATCH_CASES = 200, 32
LR, WD = 2e-3, 1e-6
R_HEADLINE, LAMBDA_RIDGE = 15, 1e-8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE", DEVICE)

# ----- load + split -----
case_files = sorted(CASES_DIR.glob("case_*.npz"),
                    key=lambda p: int(p.stem.split("_")[1]))
rng = np.random.RandomState(SEED)
perm = rng.permutation(len(case_files))
n_test = int(len(case_files) * TEST_FRACTION)
n_val  = int((len(case_files) - n_test) * VAL_FRACTION)
test_files  = [case_files[i] for i in sorted(perm[:n_test].tolist())]
val_files   = [case_files[i] for i in sorted(perm[n_test:n_test+n_val].tolist())]
train_files = [case_files[i] for i in sorted(perm[n_test+n_val:].tolist())]
print(f"train={len(train_files)} val={len(val_files)} test={len(test_files)}")

d0 = np.load(case_files[0])
N, T = d0["X0"].shape[0], d0["time"].shape[0]
node_ids = d0["node_ids"]; node_to_idx = {nid:i for i, nid in enumerate(node_ids)}
edge_indices = np.array([node_to_idx[i] for i in EDGE_NODE_IDS])
N_edge = len(edge_indices)
edge_X0 = d0["X0"][edge_indices].astype(np.float32)

def load_case(f):
    d = np.load(f)
    U = np.transpose(d["U"][:, edge_indices, :].astype(np.float32), (1,0,2))  # (Ne,T,3)
    return U, d["angles"].astype(np.float32), d["time"].astype(np.float32)

print("Loading ...")
U_tr = np.stack([load_case(f)[0] for f in train_files])  # (Nc, Ne, T, 3)
A_tr = np.stack([load_case(f)[1] for f in train_files])
t_tr = np.stack([load_case(f)[2] for f in train_files])
U_va = np.stack([load_case(f)[0] for f in val_files])
A_va = np.stack([load_case(f)[1] for f in val_files])
t_va = np.stack([load_case(f)[2] for f in val_files])
U_te = np.stack([load_case(f)[0] for f in test_files])
A_te = np.stack([load_case(f)[1] for f in test_files])
t_te = np.stack([load_case(f)[2] for f in test_files])

# Features (Nc, Ne, T, 6): X0, Y0, Z0, t, theta_L, theta_R
def feats(A, t):
    Nc = A.shape[0]
    X0b = np.broadcast_to(edge_X0[None, :, None, :], (Nc, N_edge, T, 3))
    tb  = np.broadcast_to(t[:, None, :, None], (Nc, N_edge, T, 1))
    Ab  = np.broadcast_to(A[:, None, :, :],   (Nc, N_edge, T, 2))
    return np.concatenate([X0b, tb, Ab], axis=-1).astype(np.float32)

X_tr = feats(A_tr, t_tr); Y_tr = U_tr
X_va = feats(A_va, t_va); Y_va = U_va
X_te = feats(A_te, t_te); Y_te = U_te
print("X_tr", X_tr.shape, "Y_tr", Y_tr.shape)

x_mu = X_tr.reshape(-1, 6).mean(0).astype(np.float32)
x_sd = (X_tr.reshape(-1, 6).std(0) + 1e-8).astype(np.float32)
y_mu = Y_tr.reshape(-1, 3).mean(0).astype(np.float32)
y_sd = (Y_tr.reshape(-1, 3).std(0) + 1e-8).astype(np.float32)
def stdx(X): return (X - x_mu) / x_sd
def stdy(Y): return (Y - y_mu) / y_sd
def invy(Yn): return Yn * y_sd + y_mu

# ----- model -----
class EdgeLSTM(nn.Module):
    def __init__(self, fin=6, hidden=128, L=2, fout=3):
        super().__init__()
        self.lstm = nn.LSTM(fin, hidden, L, batch_first=True)
        self.head = nn.Linear(hidden, fout)
    def forward(self, x): return self.head(self.lstm(x)[0])

model = EdgeLSTM(6, HIDDEN, N_LAYERS).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.SmoothL1Loss()
print("params:", sum(p.numel() for p in model.parameters()))

# To torch:  (Nc, Ne, T, F) -> (Nc*Ne, T, F)
def tens(x): return torch.tensor(x, dtype=torch.float32, device=DEVICE)
Xt = tens(stdx(X_tr).reshape(-1, T, 6))
Yt = tens(stdy(Y_tr).reshape(-1, T, 3))
Xv = tens(stdx(X_va).reshape(-1, T, 6))
Yv = tens(stdy(Y_va).reshape(-1, T, 3))
Xe = tens(stdx(X_te).reshape(-1, T, 6))

batch_seq = BATCH_CASES * N_edge
n_train = Xt.shape[0]
best_val = float("inf"); best_state = None
hist = []
print(f"Training {EPOCHS} epochs (no-prev model) ...")
for ep in range(EPOCHS):
    model.train()
    perm_b = torch.randperm(n_train, device=DEVICE)
    tot = 0.0; n_seen = 0
    for i in range(0, n_train, batch_seq):
        idx = perm_b[i:i+batch_seq]
        opt.zero_grad()
        loss = loss_fn(model(Xt[idx]), Yt[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item() * idx.shape[0]; n_seen += idx.shape[0]
    sched.step()
    model.eval()
    with torch.no_grad():
        vl = loss_fn(model(Xv), Yv).item()
    hist.append((ep, tot/n_seen, vl))
    if vl < best_val:
        best_val = vl
        best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
    if ep % 20 == 0 or ep == EPOCHS-1:
        print(f"  ep {ep:4d}  train={tot/n_seen:.4e}  val={vl:.4e}")
model.load_state_dict(best_state)
print(f"best val = {best_val:.4e}")

# ----- evaluate (TF == AR because no recurrence in input) -----
model.eval()
with torch.no_grad():
    Yn_pred = model(Xe).cpu().numpy()
Y_pred = invy(Yn_pred).reshape(len(test_files), N_edge, T, 3)
def rmse(a, b): return float(np.sqrt(np.mean((a-b)**2)))
edge_rmse = rmse(Y_te, Y_pred)
print(f"\nLSTM edge-node RMSE: {edge_rmse*1000:.3f} mm  "
      f"(same for TF & AR — no exposure bias by construction)")

# ----- POD + end-to-end -----
print("\nBuilding POD basis ...")
S = len(train_files) * T
Xsnap = np.empty((3*N, S), dtype=np.float64); s = 0
for f in train_files:
    d = np.load(f); Xsnap[:, s:s+T] = d["U"].reshape(T, 3*N).astype(np.float64).T; s += T
mean_pod = Xsnap.mean(axis=1); Xc = Xsnap - mean_pod[:, None]
K_mat = Xc.T @ Xc
ev, evec = np.linalg.eigh(K_mat); ev = ev[::-1]; evec = evec[:, ::-1]
ev = np.clip(ev, 0.0, None); sigma = np.sqrt(ev)
tol = sigma.max()*1e-12; keep = sigma > tol
Phi_full = (Xc @ evec[:, keep]) / sigma[keep][None, :]
R = R_HEADLINE
Phi = Phi_full[:, :R].astype(np.float64)

def dofs(ix): return np.concatenate([[3*i, 3*i+1, 3*i+2] for i in ix])
edge_dofs = dofs(edge_indices)
Phi_s = Phi[edge_dofs, :]; mean_s = mean_pod[edge_dofs]
A_pod = Phi_s.T @ Phi_s + LAMBDA_RIDGE * np.eye(R)
A_inv = np.linalg.inv(A_pod)
def recon(u_edge):
    rhs = (u_edge - mean_s) @ Phi_s
    a = rhs @ A_inv.T
    U = (a @ Phi.T) + mean_pod
    return U.reshape(T, N, 3)

per_case = []
for ci, f in enumerate(test_files):
    d = np.load(f); U_true = d["U"].astype(np.float64)
    u_or = U_true.reshape(T, 3*N)[:, edge_dofs]; U_or = recon(u_or)
    u_lstm = Y_pred[ci].transpose(1,0,2).reshape(T, 3*N_edge); U_lstm = recon(u_lstm)
    per_case.append({
        "case_id": int(d["case_id"]),
        "RMSE_oracle": rmse(U_true, U_or),
        "RMSE_LSTM":   rmse(U_true, U_lstm),
        "RMSE_z_LSTM": rmse(U_true[..., 2], U_lstm[..., 2]),
    })

m_or   = float(np.mean([r["RMSE_oracle"] for r in per_case]))
m_lstm = float(np.mean([r["RMSE_LSTM"]   for r in per_case]))
print("\nEnd-to-end POD reconstruction (mean over 26 test cases, mm):")
print(f"  ORACLE edges  → POD : {m_or*1000:.3f}")
print(f"  LSTM   edges  → POD : {m_lstm*1000:.3f}   ← DEPLOYABLE")

# ----- figures -----
hist = np.array(hist)
fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(hist[:, 0], hist[:, 1], label="train")
ax.semilogy(hist[:, 0], hist[:, 2], label="val")
ax.set_xlabel("epoch"); ax.set_ylabel("loss")
ax.set_title("Edge LSTM (no-prev): training curve"); ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(OUT_DIR / "fig_training_curve.png", dpi=150); plt.close(fig)

ps = sorted(per_case, key=lambda r: r["RMSE_LSTM"])
ids = [r["case_id"] for r in ps]; xs = np.arange(len(ids))
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.bar(xs - 0.2, [r["RMSE_oracle"]*1000 for r in ps], width=0.4,
       label=f"oracle (mean {m_or*1000:.2f} mm)", color="tab:green")
ax.bar(xs + 0.2, [r["RMSE_LSTM"]*1000   for r in ps], width=0.4,
       label=f"LSTM-no-prev (mean {m_lstm*1000:.2f} mm)", color="tab:orange")
ax.set_xticks(xs); ax.set_xticklabels(ids, rotation=45, fontsize=8)
ax.set_xlabel("test case ID (sorted)"); ax.set_ylabel("full-field RMSE (mm)")
ax.set_title(f"End-to-end POD reconstruction (no-prev LSTM, R={R})")
ax.grid(True, alpha=0.3, axis="y"); ax.legend()
fig.tight_layout(); fig.savefig(OUT_DIR / "fig_endtoend_compare.png", dpi=150); plt.close(fig)

# Animations
def animate(case_id, label):
    ci = [i for i, ff in enumerate(test_files)
          if int(np.load(ff)["case_id"]) == case_id][0]
    d = np.load(test_files[ci])
    U_true = d["U"].astype(np.float64)
    u_lstm = Y_pred[ci].transpose(1,0,2).reshape(T, 3*N_edge)
    U_pred = recon(u_lstm)
    X0c = d["X0"]; time = d["time"]
    all_true = np.stack([X0c + U_true[t] for t in range(T)], axis=0)
    all_pred = np.stack([X0c + U_pred[t] for t in range(T)], axis=0)
    mn = np.minimum(all_true.reshape(-1,3).min(0), all_pred.reshape(-1,3).min(0))
    mx = np.maximum(all_true.reshape(-1,3).max(0), all_pred.reshape(-1,3).max(0))
    ctr = (mn+mx)/2; half = (mx-mn).max()/2 * 1.05
    lims = np.stack([ctr-half, ctr+half], axis=1)
    fig = plt.figure(figsize=(13, 5.5))
    def upd(fr):
        fig.clf()
        a1 = fig.add_subplot(1,2,1, projection="3d"); a2 = fig.add_subplot(1,2,2, projection="3d")
        Pt = X0c + U_true[fr]; Pp = X0c + U_pred[fr]
        a1.scatter(Pt[:,0],Pt[:,1],Pt[:,2], s=1.5, c=Pt[:,2], cmap="viridis", vmin=lims[2,0], vmax=lims[2,1])
        a2.scatter(Pp[:,0],Pp[:,1],Pp[:,2], s=1.5, c=Pp[:,2], cmap="viridis", vmin=lims[2,0], vmax=lims[2,1])
        a1.set_title("Actual (True)"); a2.set_title("Predicted (LSTM → POD)")
        fig.suptitle(f"Case {case_id}  |  t = {float(time[fr]):.2f}s  | {label}", y=0.98)
        for a in (a1, a2):
            a.set_xlim(lims[0]); a.set_ylim(lims[1]); a.set_zlim(lims[2])
            try: a.set_box_aspect((1,1,1))
            except Exception: pass
            a.view_init(elev=22, azim=-60)
            a.set_xlabel("X"); a.set_ylabel("Y"); a.set_zlabel("Z")
        return []
    anim = FuncAnimation(fig, upd, frames=T, interval=200, blit=False)
    path = GIF_DIR / f"case_{case_id}_{label}_lstm.gif"
    anim.save(path, writer=PillowWriter(fps=5))
    plt.close(fig)
    return str(path)

picks = [(ps[0], "best"), (ps[len(ps)//2], "median"), (ps[-1], "worst")]
gifs = [animate(rec["case_id"], lab) for rec, lab in picks]

summary = {
    "lstm_edge_RMSE_mm": edge_rmse*1000,
    "endtoend_mm": {"oracle": m_or*1000, "LSTM": m_lstm*1000},
    "per_case": per_case, "gifs": gifs,
}
with open(OUT_DIR / "table.json", "w") as fp:
    json.dump(summary, fp, indent=2)
torch.save({"state_dict": model.state_dict(),
            "x_mu": x_mu, "x_sd": x_sd, "y_mu": y_mu, "y_sd": y_sd},
           OUT_DIR / "edge_lstm_noprev.pt")
print(f"Saved: {OUT_DIR}")
