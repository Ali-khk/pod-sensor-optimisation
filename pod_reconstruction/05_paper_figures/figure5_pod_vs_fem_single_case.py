"""Figure 5: FE vs POD reconstruction from edge nodes at t = 1.05 / 2.10 / 3.00 s (single case, Z component)

Extracted unchanged from notebook cells [97] of
the original Jupyter notebook used for the paper
(paths inside point to the author's machines and must be edited)."""

# ======================================================================
# notebook cell 97
# ======================================================================
import os
import numpy as np
import pandas as pd
from pathlib import Path

from ansys.dpf import core as dpf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import imageio.v2 as imageio
from sklearn.metrics import r2_score


# ========================= CONFIG =========================

D3_PATH = os.environ.get("POD_D3PLOT", "data/d3plot_cases/6/d3plot")

# sheet node range (only these belong to the sheet)
SHEET_ID_MIN = 4211
SHEET_ID_MAX = 12160

# marker nodes on cones (for info, not strictly needed for POD)
LEFT_NODE_ID  = 543
RIGHT_NODE_ID = 132

# your sampled edge node IDs (cleaned)
EDGE_NODE_IDS = [
    4211,
    4323, 4328, 4332, 4337, 4342, 4347, 4352, 4357, 4362, 4367, 4372,
    4377, 4382, 4387,
    4213, 4212,
    4396, 4401, 4406, 4411, 4416, 4421, 4426, 4431, 4436, 4441, 4446,
    4451, 4456, 4461,
    4214, 4314, 4309, 4305, 4300, 4295, 4290, 4285, 4280, 4275, 4270,
    4265, 4260, 4255, 4250, 4245, 4240, 4235, 4230, 4225, 4220, 4214,
    4469, 4474, 4479, 4484, 4489, 4494, 4499, 4504, 4509, 4514, 4519,
    4524, 4529, 4534, 4539, 4541, 4546, 4551, 4556, 4561, 4566
]

TOOL_ORIGIN = np.array([0.0, 0.0, 0.0])

# POD settings
K_MODES = 15   # number of retained POD modes (tune if needed)

# output folders
BASE_OUT   = Path("outputs") / "pod_vs_fem_from_dpf"
FRAMES_DIR = BASE_OUT / "frames_pod_vs_fem"
BASE_OUT.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH   = BASE_OUT / "pod_vs_fem_metrics.csv"
GIF_PATH   = BASE_OUT / "POD_vs_FEM_from_sensors.gif"


# ========================= HELPERS =========================

def angle_about_y(point, origin):
    """Angle around Y (for info)."""
    p = np.asarray(point) - np.asarray(origin)
    x, _, z = p
    return float(np.degrees(np.arctan2(z, x)))


def nrmse(y_true, y_pred, eps=1e-12):
    rmse_val = np.sqrt(np.mean((y_true - y_pred) ** 2))
    denom = np.max(y_true) - np.min(y_true)
    if denom < eps:
        return np.nan
    return rmse_val / denom


def set_equal_3d_axes(ax, x, y, z):
    """Equal scaling on x, y, z for realistic shape."""
    x = np.asarray(x); y = np.asarray(y); z = np.asarray(z)
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    zmin, zmax = float(z.min()), float(z.max())
    x_range = xmax - xmin
    y_range = ymax - ymin
    z_range = zmax - zmin
    max_range = max(x_range, y_range, z_range)
    x_mid = 0.5 * (xmax + xmin)
    y_mid = 0.5 * (ymax + ymin)
    z_mid = 0.5 * (zmax + zmin)
    half = 0.5 * max_range
    ax.set_xlim(x_mid - half, x_mid + half)
    ax.set_ylim(y_mid - half, y_mid + half)
    ax.set_zlim(z_mid - half, z_mid + half)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


# ========================= LOAD MODEL =========================

print("[INFO] Loading d3plot into DPF...")
model = dpf.Model(D3_PATH)

mesh = model.metadata.meshed_region
time_freq = model.metadata.time_freq_support
times = np.array(time_freq.time_frequencies.data, dtype=float)
n_steps = len(times)
print(f"[INFO] Number of timesteps in d3plot: {n_steps}")

coords0_field = mesh.nodes.coordinates_field
coords0 = coords0_field.data.reshape((-1, 3))
node_ids = np.array(mesh.nodes.scoping.ids, dtype=int)
n_nodes = len(node_ids)
print(f"[INFO] Number of nodes in mesh: {n_nodes}")

id_to_index = {nid: i for i, nid in enumerate(node_ids)}

# sanity: marker nodes
if LEFT_NODE_ID not in id_to_index:
    raise RuntimeError(f"LEFT_NODE_ID {LEFT_NODE_ID} not found in mesh.")
if RIGHT_NODE_ID not in id_to_index:
    raise RuntimeError(f"RIGHT_NODE_ID {RIGHT_NODE_ID} not found in mesh.")

idx_left_marker = id_to_index[LEFT_NODE_ID]
idx_right_marker = id_to_index[RIGHT_NODE_ID]
print(f"[INFO] Left marker idx={idx_left_marker}, Right marker idx={idx_right_marker}")

# restrict to sheet nodes
sheet_mask = (node_ids >= SHEET_ID_MIN) & (node_ids <= SHEET_ID_MAX)
sheet_ids = node_ids[sheet_mask]
sheet_coords0 = coords0[sheet_mask]
N_sheet = sheet_coords0.shape[0]
print(f"[INFO] Sheet node ID range: {SHEET_ID_MIN}–{SHEET_ID_MAX}")
print(f"[INFO] Number of sheet nodes: {N_sheet}")

sheet_id_to_idx = {nid: i for i, nid in enumerate(sheet_ids)}

# map your edge node IDs -> sheet indices
edge_sheet_indices = []
missing_edges = []
for nid in EDGE_NODE_IDS:
    if nid in sheet_id_to_idx:
        edge_sheet_indices.append(sheet_id_to_idx[nid])
    else:
        missing_edges.append(nid)
edge_sheet_indices = np.array(edge_sheet_indices, dtype=int)
print(f"[INFO] Edge nodes provided: {len(EDGE_NODE_IDS)}")
print(f"[INFO] Edge nodes on sheet: {len(edge_sheet_indices)}")
if missing_edges:
    print("[WARN] Edge IDs not found on sheet (first few):", missing_edges[:10])


# ========================= DISPLACEMENTS & SNAPSHOTS =========================

print("[INFO] Evaluating nodal displacement for all time steps...")
disp_res = model.results.displacement.on_all_time_freqs()
disp_fc = disp_res.eval()

if len(disp_fc) != n_steps:
    print(f"[WARN] disp_fc has {len(disp_fc)} fields, times has {n_steps}")

# snapshot matrix: Z for sheet nodes, shape (N_sheet, n_steps)
Z_snap_list = []
sheet_coords_time = []  # store sheet coordinates at each time for plotting
contact_idx_per_step = []
traj_x, traj_y = [], []

step_records = []

for it, field in enumerate(disp_fc):
    t = times[it]

    disp = field.data.reshape((-1, 3))
    if disp.shape[0] != n_nodes:
        raise RuntimeError(
            f"[ERROR] step {it}: displacement has {disp.shape[0]} nodes but mesh has {n_nodes}"
        )

    coords_t = coords0 + disp
    sheet_coords_t = coords_t[sheet_mask]
    sheet_coords_time.append(sheet_coords_t)

    Z_t = sheet_coords_t[:, 2]   # Z component
    Z_snap_list.append(Z_t)

    # contact node on sheet (closest XY to origin)
    xy_sheet = sheet_coords_t[:, :2] - TOOL_ORIGIN[:2]
    dists = np.linalg.norm(xy_sheet, axis=1)
    idx_contact_sheet = int(np.argmin(dists))
    contact_idx_per_step.append(idx_contact_sheet)

    contact_id = int(sheet_ids[idx_contact_sheet])
    contact_pos = sheet_coords_t[idx_contact_sheet]

    # record
    step_records.append({
        "Time": t,
        "Contact_node_ID": contact_id,
        "Contact_X": float(contact_pos[0]),
        "Contact_Y": float(contact_pos[1]),
        "Contact_Z": float(contact_pos[2]),
        "dist_contact_XY": float(dists[idx_contact_sheet]),
    })

    traj_x.append(contact_pos[0])
    traj_y.append(contact_pos[1])

    if it % max(1, n_steps // 10) == 0:
        print(f"[STEP {it+1}/{n_steps}] t={t:.5f} s | contact node={contact_id}, "
              f"pos=({contact_pos[0]:+.3e}, {contact_pos[1]:+.3e}, {contact_pos[2]:+.3e})")

Z_snap = np.column_stack(Z_snap_list)  # (N_sheet, n_steps)
print(f"[INFO] Snapshot matrix shape (sheet): {Z_snap.shape}")


# ========================= POD (on Z only) =========================

print("[INFO] Computing POD on sheet Z field...")
Z_mean = Z_snap.mean(axis=1, keepdims=True)  # (N_sheet, 1)
Z_tilde = Z_snap - Z_mean

U, S, Vt = np.linalg.svd(Z_tilde, full_matrices=False)
max_modes = U.shape[1]
K_eff = min(K_MODES, max_modes)
Phi = U[:, :K_eff]   # (N_sheet, K_eff)
print(f"[INFO] Max possible modes: {max_modes}, using K={K_eff}")


# ========================= GAPPY POD RECONSTRUCTION =========================

print("[INFO] Reconstructing each timestep using only edges + contact node...")

Z_recon_all = np.zeros_like(Z_snap)
metrics_rows = []

for it in range(n_steps):
    Z_true = Z_snap[:, it]
    sheet_coords_t = sheet_coords_time[it]
    t = times[it]

    # sensors = edge nodes + contact node at this time
    idx_contact = contact_idx_per_step[it]
    sensor_indices = np.unique(np.concatenate([edge_sheet_indices, [idx_contact]]))

    Z_obs = Z_true[sensor_indices]
    Z_mean_s = Z_mean[sensor_indices, 0]
    Phi_s = Phi[sensor_indices, :]   # (n_sensors, K_eff)

    # gappy POD: least squares for coefficients a*
    rhs = Z_obs - Z_mean_s
    a_hat, *_ = np.linalg.lstsq(Phi_s, rhs, rcond=None)
    Z_recon = Z_mean[:, 0] + Phi @ a_hat

    Z_recon_all[:, it] = Z_recon

    # metrics for this time
    rmse_t = float(np.sqrt(np.mean((Z_recon - Z_true) ** 2)))
    nrmse_t = float(nrmse(Z_true, Z_recon))
    r2_t = float(r2_score(Z_true, Z_recon))

    metrics_rows.append({
        "Time": float(t),
        "RMSE_Z": rmse_t,
        "NRMSE_Z": nrmse_t,
        "R2_Z": r2_t,
        "n_sensors": int(len(sensor_indices))
    })

    if it % max(1, n_steps // 10) == 0:
        print(f"[TIME {t:.3f}] RMSE={rmse_t:.3e}, NRMSE={nrmse_t:.4f}, R^2={r2_t:.4f}, "
              f"N_sensors={len(sensor_indices)}")

# global metrics over all steps and nodes
Z_true_flat = Z_snap.ravel()
Z_recon_flat = Z_recon_all.ravel()

rmse_global = float(np.sqrt(np.mean((Z_recon_flat - Z_true_flat) ** 2)))
nrmse_global = float(nrmse(Z_true_flat, Z_recon_flat))
r2_global = float(r2_score(Z_true_flat, Z_recon_flat))

print("\n[GLOBAL METRICS] (edges + contact → gappy POD)")
print(f"   RMSE_Z  = {rmse_global:.3e} m")
print(f"   NRMSE_Z = {nrmse_global:.4f}")
print(f"   R^2_Z   = {r2_global:.4f}")

metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv(CSV_PATH, index=False)
print(f"[INFO] Saved per-time metrics to: {CSV_PATH}")


# ========================= ANIMATION: FEM vs POD =========================

print("[INFO] Creating 3D FEM vs POD frames...")

frames = []

# for consistent 3D limits across time
all_x = np.concatenate([c[:, 0] for c in sheet_coords_time])
all_y = np.concatenate([c[:, 1] for c in sheet_coords_time])
all_z = np.concatenate([Z_snap.ravel(), Z_recon_all.ravel()])

for it in range(n_steps):
    t = times[it]
    coords_t = sheet_coords_time[it]
    X_t = coords_t[:, 0]
    Y_t = coords_t[:, 1]
    Z_true = Z_snap[:, it]
    Z_pred = Z_recon_all[:, it]

    idx_contact = contact_idx_per_step[it]
    sensor_indices = np.unique(np.concatenate([edge_sheet_indices, [idx_contact]]))

    # --- figure ---
    fig = plt.figure(figsize=(12, 5))

    # --- FEM (left) ---
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    sc1 = ax1.scatter(X_t, Y_t, Z_true, c=Z_true, s=4, cmap="viridis")
    ax1.set_title(f"FEM (full sheet)\nt = {t:.3f} s")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    cb1 = fig.colorbar(sc1, ax=ax1, shrink=0.6, pad=0.1)
    cb1.set_label("Z_true (m)")

    # overlay sensors on FEM: edges + contact
    ax1.scatter(
        X_t[edge_sheet_indices],
        Y_t[edge_sheet_indices],
        Z_true[edge_sheet_indices],
        s=15, c="black", marker=".", label="Edges (sensors)"
    )
    ax1.scatter(
        X_t[idx_contact], Y_t[idx_contact], Z_true[idx_contact],
        s=60, facecolors="none", edgecolors="red", linewidths=2,
        label="Contact node"
    )
    ax1.legend(loc="upper left", fontsize=8)

    # --- POD recon (right) ---
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    sc2 = ax2.scatter(X_t, Y_t, Z_pred, c=Z_pred, s=4, cmap="viridis")
    rmse_t = metrics_rows[it]["RMSE_Z"]
    nrmse_t = metrics_rows[it]["NRMSE_Z"]
    r2_t = metrics_rows[it]["R2_Z"]
    ax2.set_title(
        f"POD from edges + contact\n"
        f"t = {t:.3f} s, RMSE={rmse_t:.2e}, NRMSE={nrmse_t:.4f}, R²={r2_t:.4f}"
    )
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Z (m)")
    cb2 = fig.colorbar(sc2, ax=ax2, shrink=0.6, pad=0.1)
    cb2.set_label("Z_POD (m)")

    # equal axes across both plots
    set_equal_3d_axes(ax1, all_x, all_y, all_z)
    set_equal_3d_axes(ax2, all_x, all_y, all_z)

    plt.tight_layout()
    frame_path = FRAMES_DIR / f"frame_{it:03d}_t{t:.3f}.png"
    plt.savefig(frame_path, dpi=170)
    plt.close(fig)

    frames.append(imageio.imread(frame_path))
    print(f"[FRAME] Saved {frame_path}")

# build GIF
if frames:
    imageio.mimsave(GIF_PATH, frames, duration=0.3)
    print("[INFO] GIF saved to:", GIF_PATH)
else:
    print("[WARN] No frames generated; GIF not created.")

print("\n[DONE] POD vs FEM comparison finished.")
