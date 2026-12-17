"""
trajectory_model_comparison.py
------------------------------
Controlled comparison: MLP / LSTM / 1D-CNN on the trajectory prediction task.

Same train/val/test split, same inputs, same targets. Each architecture is
trained with multiple random seeds so we can decompose error into:

    bias^2   = E_x[ (mean_seed(f(x)) - y)^2 ]
    variance = E_x[ Var_seed(f(x)) ]
    irreducible (residual after bias^2 + variance)

Inputs (per trajectory node, per time step):
    x0_i, theta_L(t), theta_R(t), t, s(t)=|theta_L|/k, delta=s-x0_i
Target:
    u_x, u_y, u_z

Three architectures (matched in parameter count budget where possible):
  - MLP    : feed-forward 5×128
  - LSTM   : two-layer LSTM hidden=128 over time
  - 1D-CNN : 4-block conv1d (k=3) hidden=128 over time

Reports per-architecture: test RMSE, bias^2, variance, end-to-end POD RMSE.
Produces fig_comparison.png (bias-variance scatter and ranking).
"""

from pathlib import Path
import json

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
OUT_DIR   = Path("outputs") / "model_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EDGE_NODE_IDS = [
    4211, 4323, 4328, 4332, 4337, 4342, 4347, 4352, 4357, 4362, 4367,
    4372, 4377, 4382, 4387, 4213, 4212, 4396, 4401, 4406, 4411, 4416,
    4421, 4426, 4431, 4436, 4441, 4446, 4451, 4456, 4461, 4214, 4314,
    4309, 4305, 4300, 4295, 4290, 4285, 4280, 4275, 4270, 4265, 4260,
    4255, 4250, 4245, 4240, 4235, 4230, 4225, 4220, 4469, 4474, 4479,
    4484, 4489, 4494, 4499, 4504, 4509, 4514, 4519, 4524, 4529, 4534,
    4539, 4541, 4546, 4551, 4556, 4561, 4566,
]
TOOL_ORIGIN = np.array([0.0, 0.0, 0.0])
K_NEAREST = 10
ACTIVITY_THRESHOLD = 50

TEST_FRACTION = 0.20
VAL_FRACTION  = 0.10
RANDOM_SEED   = 42

# Per-architecture training budget (CPU-friendly)
EPOCHS = 25
BATCH  = 8192
LR     = 2e-3
WD     = 1e-6

# How many seeds per architecture (for bias-variance decomposition)
N_SEEDS = 2

# POD
R_HEADLINE   = 30          # use larger basis so trajectory has something to lock onto
LAMBDA_RIDGE = 1e-8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"DEVICE = {DEVICE}")


# =====================================================
# LOAD + SPLIT + TRAJECTORY NODES (same as before)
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
edge_id_set = set(EDGE_NODE_IDS)
edge_indices = np.array([node_to_idx[i] for i in EDGE_NODE_IDS])

# Identify trajectory nodes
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
N_traj = len(traj_indices)
print(f"trajectory nodes: {N_traj}")

X0 = d0["X0"]
traj_x0 = X0[traj_indices, 0].astype(np.float64)

# Calibrate k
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


# =====================================================
# BUILD DATA
# Per-node per-step features (for MLP)
# Per-node sequence features (for LSTM / CNN)
# =====================================================

# Per-step feature shape: (Nc, N_traj, T, 6)
def build_features(files):
    Xs, Ys = [], []
    for f in files:
        d = np.load(f)
        angles = d["angles"]; time = d["time"]
        U = d["U"][:, traj_indices, :]              # (T, Nt, 3)
        s_t = np.abs(angles[:, 0]) / K_CONST        # (T,)

        x0_b = np.broadcast_to(traj_x0[None, :], (T, N_traj))
        tL_b = np.broadcast_to(angles[:, 0:1], (T, N_traj))
        tR_b = np.broadcast_to(angles[:, 1:2], (T, N_traj))
        t_b  = np.broadcast_to(time[:, None], (T, N_traj))
        s_b  = np.broadcast_to(s_t[:, None], (T, N_traj))
        delta_b = s_b - x0_b
        feats = np.stack([x0_b, tL_b, tR_b, t_b, s_b, delta_b], axis=-1)
        # feats: (T, N_traj, 6); reorder to (N_traj, T, 6)
        feats = np.transpose(feats, (1, 0, 2)).astype(np.float32)
        U = np.transpose(U, (1, 0, 2)).astype(np.float32)   # (N_traj, T, 3)
        Xs.append(feats); Ys.append(U)
    X = np.stack(Xs, axis=0)        # (Nc, N_traj, T, 6)
    Y = np.stack(Ys, axis=0)        # (Nc, N_traj, T, 3)
    return X, Y

print("Building data ...")
X_tr, Y_tr = build_features(train_files)
X_va, Y_va = build_features(val_files)
X_te, Y_te = build_features(test_files)
print(f"X_tr {X_tr.shape}  Y_tr {Y_tr.shape}")

# Standardize using train
x_mu = X_tr.reshape(-1, 6).mean(0).astype(np.float32)
x_sd = (X_tr.reshape(-1, 6).std(0) + 1e-8).astype(np.float32)
y_mu = Y_tr.reshape(-1, 3).mean(0).astype(np.float32)
y_sd = (Y_tr.reshape(-1, 3).std(0) + 1e-8).astype(np.float32)
def stdx(X): return (X - x_mu) / x_sd
def stdy(Y): return (Y - y_mu) / y_sd
def invy(Yn): return Yn * y_sd + y_mu


# =====================================================
# ARCHITECTURES
# =====================================================

class MLP(nn.Module):
    """Per-step independent prediction. Sees only one timestep at a time."""
    def __init__(self, fin=6, fout=3, hidden=128, layers=5):
        super().__init__()
        L = [nn.Linear(fin, hidden), nn.GELU()]
        for _ in range(layers - 1):
            L += [nn.Linear(hidden, hidden), nn.GELU()]
        L += [nn.Linear(hidden, fout)]
        self.net = nn.Sequential(*L)
    def forward(self, x):     # x: (..., 6) any leading dims
        return self.net(x)

class LSTM_Model(nn.Module):
    """Two-layer LSTM over time, applied to each trajectory node sequence."""
    def __init__(self, fin=6, fout=3, hidden=128, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(fin, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, fout)
    def forward(self, x):     # x: (B, T, 6) → (B, T, 3)
        out, _ = self.lstm(x)
        return self.head(out)

class CNN1D_Model(nn.Module):
    """1D-CNN over time. Kernel = 3, dilation grows."""
    def __init__(self, fin=6, fout=3, hidden=128, n_blocks=4):
        super().__init__()
        blocks = []
        c_in = fin
        for i in range(n_blocks):
            d = 1 if i == 0 else 2 ** (i - 1)        # 1,1,2,4
            pad = d                                   # 'same' for kernel=3, dilation=d
            blocks += [nn.Conv1d(c_in, hidden, kernel_size=3, padding=pad,
                                 dilation=d),
                       nn.GELU()]
            c_in = hidden
        self.net = nn.Sequential(*blocks)
        self.head = nn.Conv1d(hidden, fout, kernel_size=1)
    def forward(self, x):     # x: (B, T, 6) → (B, T, 3)
        x = x.transpose(1, 2)                        # (B, 6, T)
        out = self.net(x)
        out = self.head(out)                          # (B, 3, T)
        return out.transpose(1, 2)                    # (B, T, 3)

ARCHITECTURES = {
    "MLP":    MLP,
    "LSTM":   LSTM_Model,
    "1D-CNN": CNN1D_Model,
}
import os
ARCH_FILTER = os.environ.get("ARCH_FILTER", "").strip()
if ARCH_FILTER:
    keep = set(ARCH_FILTER.split(","))
    ARCHITECTURES = {k: v for k, v in ARCHITECTURES.items() if k in keep}
    print(f"ARCH_FILTER={ARCH_FILTER}: will train only {list(ARCHITECTURES.keys())}")

SKIP_FINAL = os.environ.get("SKIP_FINAL", "0") == "1"

# Quick sanity: parameter counts
for name, C in ARCHITECTURES.items():
    m = C(); print(f"{name}: {sum(p.numel() for p in m.parameters()):,} params")


# =====================================================
# TRAIN ONE MODEL (one architecture, one seed)
# =====================================================

def to_torch_seq(X, Y):
    """Reshape (Nc, N_traj, T, F) → (Nc*N_traj, T, F) torch tensors."""
    return (torch.tensor(stdx(X).reshape(-1, T, 6), dtype=torch.float32),
            torch.tensor(stdy(Y).reshape(-1, T, 3), dtype=torch.float32))

Xt_seq, Yt_seq = to_torch_seq(X_tr, Y_tr); Xt_seq = Xt_seq.to(DEVICE); Yt_seq = Yt_seq.to(DEVICE)
Xv_seq, Yv_seq = to_torch_seq(X_va, Y_va); Xv_seq = Xv_seq.to(DEVICE); Yv_seq = Yv_seq.to(DEVICE)
Xe_seq, _      = to_torch_seq(X_te, Y_te); Xe_seq = Xe_seq.to(DEVICE)

loss_fn = nn.SmoothL1Loss()

def train_one(name, seed):
    """Returns (Y_pred_test (Nc, N_traj, T, 3), val_loss, n_params, history)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = ARCHITECTURES[name]().to(DEVICE)
    n_p = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    n = Xt_seq.shape[0]
    history = []
    best_val = float("inf"); best_state = None
    for ep in range(EPOCHS):
        model.train()
        perm_b = torch.randperm(n, device=DEVICE)
        for i in range(0, n, BATCH):
            idx = perm_b[i:i+BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xt_seq[idx]), Yt_seq[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xv_seq), Yv_seq).item()
        history.append((ep, vl))
        if vl < best_val:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        Y_n = model(Xe_seq).cpu().numpy()
    Y_pred = invy(Y_n).reshape(len(test_files), N_traj, T, 3)
    return Y_pred, best_val, n_p, history


# =====================================================
# RUN MULTI-SEED FOR EACH ARCHITECTURE
# =====================================================

print(f"\nTraining {len(ARCHITECTURES)} architectures × {N_SEEDS} seeds = "
      f"{len(ARCHITECTURES)*N_SEEDS} runs ...")

arch_results = {}
seeds = list(range(N_SEEDS))
import time as _time
for name in ARCHITECTURES:
    # Check for cached predictions
    cache_path = OUT_DIR / f"preds_{name.replace('/', '_')}.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"\n--- {name} (loaded from cache) ---")
        arch_results[name] = {
            "preds":      d["preds"],
            "val_losses": d["val_losses"].tolist(),
            "n_params":   int(d["n_params"]),
            "histories":  [],
        }
        for i, vl in enumerate(arch_results[name]["val_losses"]):
            rs = float(np.sqrt(((d["preds"][i] - Y_te)**2).mean()))*1000
            print(f"  seed={i}  val={vl:.4e}  test RMSE={rs:.3f} mm  (cached)")
        continue

    preds_per_seed = []
    val_losses = []
    n_p = None
    histories = []
    print(f"\n--- {name} ---")
    for s in seeds:
        t0 = _time.time()
        Yp, vl, n_p, hist = train_one(name, s)
        dt = _time.time() - t0
        preds_per_seed.append(Yp)
        val_losses.append(vl)
        histories.append(hist)
        rmse_seed = float(np.sqrt(np.mean((Y_te - Yp)**2)))
        print(f"  seed={s}  val={vl:.4e}  test RMSE={rmse_seed*1000:.3f} mm  "
              f"({dt:.0f}s)")

    arch_results[name] = {
        "preds":      np.stack(preds_per_seed, axis=0),
        "val_losses": val_losses,
        "n_params":   n_p,
        "histories":  histories,
    }
    # Persist
    np.savez_compressed(cache_path,
                        preds=arch_results[name]["preds"],
                        val_losses=np.asarray(val_losses),
                        n_params=n_p)
    print(f"  cached: {cache_path}")


if SKIP_FINAL:
    print("\nSKIP_FINAL=1: stopping after training, skipping final analysis.")
    raise SystemExit(0)

# =====================================================
# BIAS-VARIANCE DECOMPOSITION
# =====================================================

print("\n=== Bias-variance decomposition ===")
decomp = {}
for name, R in arch_results.items():
    P = R["preds"]                                # (S, Nc, N_traj, T, 3)
    mean_pred = P.mean(axis=0)                    # average across seeds: (Nc, N_traj, T, 3)
    var_pred  = P.var(axis=0)                     # disagreement across seeds
    bias2_per_sample = (mean_pred - Y_te) ** 2
    bias2  = float(bias2_per_sample.mean())
    var    = float(var_pred.mean())
    mse_per_seed = ((P - Y_te[None]) ** 2).mean(axis=(1, 2, 3, 4))   # per seed
    mse_total    = float(np.mean(mse_per_seed))
    rmse_total   = float(np.sqrt(mse_total))
    bias_rmse    = float(np.sqrt(bias2))
    var_rmse     = float(np.sqrt(var))
    decomp[name] = {
        "n_params":   R["n_params"],
        "MSE":        mse_total,
        "bias2":      bias2,
        "variance":   var,
        "rmse_mm":    rmse_total * 1000,
        "bias_mm":    bias_rmse * 1000,
        "var_mm":     var_rmse * 1000,
        "seed_rmses_mm": [float(np.sqrt(m))*1000 for m in mse_per_seed],
    }
    print(f"{name:8s}  params={R['n_params']:>7,}  "
          f"RMSE = {rmse_total*1000:6.3f} mm   "
          f"bias = {bias_rmse*1000:6.3f}   "
          f"variance(std) = {var_rmse*1000:6.3f}")

# Sanity: bias^2 + var should ≈ MSE (≤ MSE because there's also irreducible noise / cross-terms)
for name, dec in decomp.items():
    explained = dec["bias2"] + dec["variance"]
    ratio = explained / dec["MSE"]
    print(f"  {name}: bias²+var = {explained:.4e}, MSE = {dec['MSE']:.4e}, "
          f"ratio = {ratio:.2f}")


# =====================================================
# END-TO-END POD RECONSTRUCTION (per architecture, mean across seeds)
# =====================================================

print("\nBuilding POD basis ...")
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
R = R_HEADLINE
Phi = Phi_full[:, :R].astype(np.float64)

def dofs(ix): return np.concatenate([[3*i, 3*i+1, 3*i+2] for i in ix])
edge_dofs = dofs(edge_indices)
traj_dofs = dofs(traj_indices)
both_dofs = np.concatenate([edge_dofs, traj_dofs])
Phi_s = Phi[both_dofs, :]
mean_s = mean_pod[both_dofs]
A_pod = Phi_s.T @ Phi_s + LAMBDA_RIDGE * np.eye(R)
A_inv = np.linalg.inv(A_pod)

# Edges-only baseline
Phi_se = Phi[edge_dofs, :]; mean_se = mean_pod[edge_dofs]
A_e   = Phi_se.T @ Phi_se + LAMBDA_RIDGE * np.eye(R)
A_inv_e = np.linalg.inv(A_e)

def recon_edges(U_true):
    u_e = U_true.reshape(T, -1)[:, edge_dofs]
    rhs = (u_e - mean_se) @ Phi_se
    a = rhs @ A_inv_e.T
    U = (a @ Phi.T) + mean_pod
    return U.reshape(T, N, 3)

def recon_both(U_true, u_traj_pred_seq):
    u_e = U_true.reshape(T, -1)[:, edge_dofs]
    u_t = u_traj_pred_seq.transpose(1, 0, 2).reshape(T, 3*N_traj)
    u_s = np.concatenate([u_e, u_t], axis=1)
    rhs = (u_s - mean_s) @ Phi_s
    a = rhs @ A_inv.T
    U = (a @ Phi.T) + mean_pod
    return U.reshape(T, N, 3)

def rmse(a, b): return float(np.sqrt(np.mean((a-b)**2)))

# Edges-only baseline
edges_only_rmses = []
for f in test_files:
    d = np.load(f); U_true = d["U"].astype(np.float64)
    U_rec = recon_edges(U_true)
    edges_only_rmses.append(rmse(U_true, U_rec))
edges_only_mean = float(np.mean(edges_only_rmses))

# Per architecture (mean-of-seeds prediction for stability)
endtoend = {"EDGES-ONLY": {"RMSE_mm": edges_only_mean * 1000}}
for name, R_ in arch_results.items():
    mean_pred = R_["preds"].mean(axis=0)   # (Nc, N_traj, T, 3)
    e2e_rmses = []
    for ci, f in enumerate(test_files):
        d = np.load(f); U_true = d["U"].astype(np.float64)
        U_rec = recon_both(U_true, mean_pred[ci])
        e2e_rmses.append(rmse(U_true, U_rec))
    endtoend[name] = {"RMSE_mm": float(np.mean(e2e_rmses)) * 1000}
print("\nEnd-to-end POD reconstruction (mean over 26 test cases, mm):")
for name, v in endtoend.items():
    print(f"  {name:12s}: {v['RMSE_mm']:.3f}")


# =====================================================
# RANKING TABLE + BIAS-VARIANCE FIGURE
# =====================================================

# Build a tidy ranking
ranking = []
for name in ARCHITECTURES:
    d = decomp[name]
    ranking.append({
        "architecture":      name,
        "params":            d["n_params"],
        "test_rmse_mm":      d["rmse_mm"],
        "bias_rmse_mm":      d["bias_mm"],
        "variance_rmse_mm":  d["var_mm"],
        "endtoend_rmse_mm":  endtoend[name]["RMSE_mm"],
    })
ranking.append({
    "architecture": "EDGES-ONLY",
    "params": 0,
    "test_rmse_mm": None,
    "bias_rmse_mm": None,
    "variance_rmse_mm": None,
    "endtoend_rmse_mm": endtoend["EDGES-ONLY"]["RMSE_mm"],
})

ranking_sorted = sorted([r for r in ranking if r["test_rmse_mm"] is not None],
                        key=lambda r: r["endtoend_rmse_mm"])
print("\n=== RANKING (sorted by end-to-end RMSE; lower is better) ===")
print(f"{'arch':10s} {'params':>10s} {'test':>10s} {'bias':>10s} "
      f"{'var':>10s} {'e2e':>10s}")
for r in ranking_sorted:
    print(f"{r['architecture']:10s} {r['params']:>10,} "
          f"{r['test_rmse_mm']:>10.3f} {r['bias_rmse_mm']:>10.3f} "
          f"{r['variance_rmse_mm']:>10.3f} {r['endtoend_rmse_mm']:>10.3f}")
print(f"{'EDGES-ONLY':10s} {'-':>10s} {'-':>10s} {'-':>10s} {'-':>10s} "
      f"{endtoend['EDGES-ONLY']['RMSE_mm']:>10.3f}  (baseline, no trajectory)")


# Figure: bias vs variance scatter + ranking bars
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# (a) Bias vs variance scatter (each architecture is one point)
ax = axes[0]
colors = {"MLP": "tab:blue", "LSTM": "tab:orange", "1D-CNN": "tab:green"}
for name in ARCHITECTURES:
    d = decomp[name]
    ax.scatter(d["bias_mm"], d["var_mm"], s=200, color=colors[name],
               label=f"{name}  ({d['n_params']:,} params)", edgecolors="k", zorder=3)
    ax.annotate(name, (d["bias_mm"], d["var_mm"]),
                xytext=(8, 8), textcoords="offset points", fontsize=11)
# Iso-error lines (constant total RMSE = sqrt(bias^2 + var^2))
B_max = max(decomp[n]["bias_mm"] for n in ARCHITECTURES) * 1.2
V_max = max(decomp[n]["var_mm"]  for n in ARCHITECTURES) * 1.3
b = np.linspace(0, B_max, 100)
for total in [2, 3, 4, 5, 6, 8]:
    v_iso = np.sqrt(np.maximum(total**2 - b**2, 0))
    ax.plot(b, v_iso, color="gray", alpha=0.25, linewidth=1)
    # label at the iso end
    if total**2 <= V_max**2:
        ax.text(0, total, f"RMSE = {total} mm", color="gray", fontsize=8,
                alpha=0.7, verticalalignment="bottom")
ax.set_xlabel("bias  (RMSE of mean prediction, mm)")
ax.set_ylabel("variance  (std of predictions across seeds, mm)")
ax.set_xlim(0, B_max)
ax.set_ylim(0, V_max)
ax.grid(True, alpha=0.3)
ax.set_title("(a) Bias-variance decomposition (averaged across test set)")
ax.legend(fontsize=9, loc="upper right")

# (b) End-to-end ranking bar chart
ax = axes[1]
labels = [r["architecture"] for r in ranking_sorted] + ["EDGES-ONLY\n(no trajectory)"]
vals   = [r["endtoend_rmse_mm"] for r in ranking_sorted] + [endtoend["EDGES-ONLY"]["RMSE_mm"]]
bar_colors = [colors[r["architecture"]] for r in ranking_sorted] + ["tab:red"]
xs = np.arange(len(labels))
bars = ax.bar(xs, vals, color=bar_colors, edgecolor="k")
for b_, v in zip(bars, vals):
    ax.text(b_.get_x()+b_.get_width()/2, v + 0.5, f"{v:.2f}",
            ha="center", fontsize=10)
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("End-to-end POD reconstruction RMSE (mm)")
ax.set_title("(b) End-to-end ranking: edges + trajectory(model) → POD")
ax.grid(True, alpha=0.3, axis="y")
ax.axhline(endtoend["EDGES-ONLY"]["RMSE_mm"], color="tab:red", ls="--",
           lw=1.5, alpha=0.7)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved: {OUT_DIR/'fig_comparison.png'}")

# Save summary
with open(OUT_DIR / "comparison_summary.json", "w") as fp:
    json.dump({
        "n_seeds":           N_SEEDS,
        "epochs":            EPOCHS,
        "decomposition":     decomp,
        "endtoend":          endtoend,
        "ranking":           ranking,
    }, fp, indent=2)
print(f"Saved: {OUT_DIR/'comparison_summary.json'}")
