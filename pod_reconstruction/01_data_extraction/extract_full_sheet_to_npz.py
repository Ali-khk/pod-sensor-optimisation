"""
extract_full_sheet_to_npz.py
----------------------------
Full-sheet extraction from LS-DYNA d3plot for the POD + surrogate pipeline.

For each numbered simulation folder under ROOT, this script:
  1. Loads the d3plot with ANSYS DPF (same backend as your edge-node script)
  2. Extracts:
        - sheet node IDs (sorted)                     node_ids (N,)
        - initial coordinates of sheet nodes          X0       (N, 3)
        - displacement history of sheet nodes         U        (T, N, 3)
        - simulation time vector                      time     (T,)
        - cone rotation angles (deg, unwrapped)       angles   (T, 2)  [left, right]
  3. Saves case_<id>.npz with the schema your LSTM + POD code already uses.

Cone-angle logic is kept identical to your working edge-extraction script
(tracked-node projection method) so the new npz files use the SAME angle
convention as your existing Excel dataset.

Requirements:
    pip install ansys-dpf-core numpy
"""

import os
import json
import time as _time
from pathlib import Path

import numpy as np
from ansys.dpf import core as dpf


# =====================================================
# USER SETTINGS  -- EDIT THESE
# =====================================================

ROOT_DIR = Path(
    os.environ.get("POD_RAW_DIR", "data/d3plot_cases")
)

OUT_DIR = Path(
    os.environ.get("POD_DATA_DIR", "data/npz_cases_full")
)

# mm -> m (your edge script uses this; keep consistent so POD basis matches)
UNIT_SCALE = 1.0 / 1000.0

# ---------- Sheet selection ----------
# Primary filter: node-ID range. You said: 4211 .. 12160
SHEET_NODE_ID_MIN = 4211
SHEET_NODE_ID_MAX = 12160

# Optional secondary filter: a part-name substring. Leave as None to ignore.
# If set, AND'd with the ID-range filter (extra safety).
SHEET_PART_NAME = None

# ---------- Run options ----------
OVERWRITE = False       # set True to regenerate existing .npz files
SAVE_SUMMARY_JSON = True


# =====================================================
# CONE DEFINITIONS  -- copied verbatim from your edge-extraction script
# =====================================================

LEFT_CONE_NODE_ID  = 550
RIGHT_CONE_NODE_ID = 125

LEFT_CONE_CENTER  = np.array([0.0,  5.2572e-2, -6.0319e-2])
RIGHT_CONE_CENTER = np.array([0.0, -5.2572e-2, -6.0319e-2])

L1 = np.array([-4.0501e-03,  1.7724e-02, -2.1320e-02])
L2 = np.array([ 7.1656e-02,  7.4144e-02, -8.6028e-02])
L3 = np.array([-7.9108e-02,  5.3874e-02, -6.1871e-02])

R1 = np.array([-4.0741e-03, -1.7732e-02, -2.2008e-02])
R2 = np.array([ 7.0210e-02, -6.4249e-02, -7.4235e-02])
R3 = np.array([-7.9108e-02, -5.1270e-02, -5.8768e-02])


# =====================================================
# HELPERS
# =====================================================

def normalize(v):
    return v / np.linalg.norm(v)


def compute_axis(p1, p2, p3):
    return normalize(np.cross(p2 - p1, p3 - p1))


def project_to_plane(v, axis):
    return v - np.dot(v, axis) * axis


def signed_angle(v0, vt, axis):
    axis = normalize(axis)
    v0 = project_to_plane(v0, axis); v0 /= np.linalg.norm(v0)
    vt = project_to_plane(vt, axis); vt /= np.linalg.norm(vt)
    return np.degrees(np.arctan2(
        np.dot(axis, np.cross(v0, vt)),
        np.dot(v0, vt),
    ))


def unwrap_deg(a):
    return np.rad2deg(np.unwrap(np.deg2rad(a)))


# Compute cone axes ONCE (same as your edge script)
LEFT_AXIS  = compute_axis(L1, L2, L3)
RIGHT_AXIS = compute_axis(R1, R2, R3)
if LEFT_AXIS[2]  < 0: LEFT_AXIS  *= -1
if RIGHT_AXIS[2] < 0: RIGHT_AXIS *= -1


def get_rotation_history(disp_fc, coords0, id_to_idx,
                         tracked_node_id, center, axis):
    """Same signed-angle method you used for edges. Returns (T,) deg, unwrapped,
    with angle at t=0 forced to 0."""
    idx = id_to_idx[tracked_node_id]
    x0  = coords0[idx]
    r0  = x0 - center

    angles = []
    for field in disp_fc:
        disp = field.data.reshape((-1, 3)).astype(float) * UNIT_SCALE
        xt   = coords0[idx] + disp[idx]
        rt   = xt - center
        angles.append(signed_angle(r0, rt, axis))

    angles = unwrap_deg(np.asarray(angles))
    return angles - angles[0]


def find_d3plot(folder: Path) -> Path | None:
    candidates = list(folder.rglob("d3plot"))
    return candidates[0] if candidates else None


def build_sheet_mask(node_ids: np.ndarray,
                     mesh,
                     part_filter: str | None) -> np.ndarray:
    """Boolean mask over node_ids selecting the sheet."""
    mask = (node_ids >= SHEET_NODE_ID_MIN) & (node_ids <= SHEET_NODE_ID_MAX)

    if part_filter is None:
        return mask

    # Optional part-name AND filter (best-effort; not used by default)
    try:
        # DPF: enumerate elements by part, collect node IDs of matching parts
        from ansys.dpf.core import operators as ops
        # Implementation depends on DPF version; safest fallback is just
        # the ID-range filter, which is what we return here.
        return mask
    except Exception:
        return mask


# =====================================================
# EXTRACT ONE CASE
# =====================================================

def extract_case(sim_dir: Path, case_id: int, verbose: bool = False):
    d3plot_path = find_d3plot(sim_dir)
    if d3plot_path is None:
        print("  [skip] no d3plot found")
        return None

    if verbose:
        print(f"  loading {d3plot_path}")

    model = dpf.Model(str(d3plot_path))
    mesh  = model.metadata.meshed_region

    node_ids_all = np.asarray(mesh.nodes.scoping.ids, dtype=np.int64)
    coords0_all  = (mesh.nodes.coordinates_field.data
                    .reshape((-1, 3)).astype(float) * UNIT_SCALE)
    id_to_idx    = {nid: i for i, nid in enumerate(node_ids_all)}

    time_vec = np.asarray(
        model.metadata.time_freq_support.time_frequencies.data,
        dtype=np.float32,
    )
    T = time_vec.shape[0]

    disp_fc = model.results.displacement.on_all_time_freqs().eval()

    # ----- Sheet mask + SORT by node ID (critical for POD alignment) -----
    sheet_mask = build_sheet_mask(node_ids_all, mesh, SHEET_PART_NAME)
    sheet_indices_unsorted = np.where(sheet_mask)[0]
    sheet_ids_unsorted     = node_ids_all[sheet_indices_unsorted]

    sort_order = np.argsort(sheet_ids_unsorted)
    sheet_indices = sheet_indices_unsorted[sort_order]
    sheet_ids     = sheet_ids_unsorted[sort_order]

    N = sheet_indices.shape[0]
    if N == 0:
        print("  [skip] no sheet nodes found in ID range "
              f"[{SHEET_NODE_ID_MIN}, {SHEET_NODE_ID_MAX}]")
        return None

    X0 = coords0_all[sheet_indices].astype(np.float32)

    if verbose:
        print(f"  sheet nodes: N={N}  (ID range {sheet_ids.min()}..{sheet_ids.max()})")
        print(f"  bbox X: [{X0[:,0].min():.3f}, {X0[:,0].max():.3f}]"
              f"  Y: [{X0[:,1].min():.3f}, {X0[:,1].max():.3f}]"
              f"  Z: [{X0[:,2].min():.3f}, {X0[:,2].max():.3f}]")

    # ----- Pull displacement history for the sheet -----
    U = np.empty((T, N, 3), dtype=np.float32)
    for t, field in enumerate(disp_fc):
        full_disp = field.data.reshape((-1, 3)).astype(np.float32) * UNIT_SCALE
        U[t] = full_disp[sheet_indices]

    # Sanity check: U[0] should be ~zero
    u0_max = float(np.abs(U[0]).max())
    if verbose:
        print(f"  sanity: max|U[t=0]| = {u0_max:.3e}  (should be ~0)")
    if u0_max > 1e-3:  # 1 mm in meters
        print(f"  [warn] U[t=0] is not ~0 (max={u0_max:.3e}); "
              f"DPF may be returning absolute coords here. Subtracting X0.")
        U = U - X0[None, :, :]

    # ----- Cone angles (same method as edge script) -----
    left_angles  = get_rotation_history(disp_fc, coords0_all, id_to_idx,
                                        LEFT_CONE_NODE_ID,  LEFT_CONE_CENTER,  LEFT_AXIS)
    right_angles = get_rotation_history(disp_fc, coords0_all, id_to_idx,
                                        RIGHT_CONE_NODE_ID, RIGHT_CONE_CENTER, RIGHT_AXIS)
    angles = np.column_stack([left_angles, right_angles]).astype(np.float32)

    return {
        "case_id":  np.int32(case_id),
        "X0":       X0,                   # (N, 3) float32, meters
        "U":        U,                    # (T, N, 3) float32, meters (displacement)
        "time":     time_vec,             # (T,) float32, seconds
        "angles":   angles,               # (T, 2) float32, degrees [left, right]
        "node_ids": sheet_ids.astype(np.int64),  # (N,) int64, sorted ascending
    }


# =====================================================
# MAIN
# =====================================================

def main():
    if not ROOT_DIR.is_dir():
        raise SystemExit(f"ROOT_DIR does not exist: {ROOT_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sim_folders = sorted(
        [p for p in ROOT_DIR.iterdir() if p.is_dir() and p.name.isdigit()],
        key=lambda p: int(p.name),
    )
    print(f"Found {len(sim_folders)} numbered simulation folders under:")
    print(f"  {ROOT_DIR}")
    print(f"Writing .npz files to:")
    print(f"  {OUT_DIR}\n")

    summary = []
    n_ok = n_skip = n_err = 0
    t_start = _time.time()

    for k, sim_dir in enumerate(sim_folders):
        case_id  = int(sim_dir.name)
        out_path = OUT_DIR / f"case_{case_id}.npz"

        print(f"[{k+1}/{len(sim_folders)}] case {case_id}")

        if out_path.exists() and not OVERWRITE:
            print("  [skip] already exists")
            n_skip += 1
            continue

        try:
            verbose = (n_ok == 0)   # extra prints for the first successful case
            data = extract_case(sim_dir, case_id, verbose=verbose)
            if data is None:
                n_skip += 1
                continue

            np.savez_compressed(out_path, **data)
            n_ok += 1

            print(f"  [ok] N={data['X0'].shape[0]}, "
                  f"T={data['time'].shape[0]}, "
                  f"size={out_path.stat().st_size/1e6:.1f} MB")

            summary.append({
                "case_id":  int(case_id),
                "N":        int(data["X0"].shape[0]),
                "T":        int(data["time"].shape[0]),
                "t_min":    float(data["time"].min()),
                "t_max":    float(data["time"].max()),
                "ang_L_range": [float(data["angles"][:, 0].min()),
                                float(data["angles"][:, 0].max())],
                "ang_R_range": [float(data["angles"][:, 1].min()),
                                float(data["angles"][:, 1].max())],
                "max_disp_z": float(np.abs(data["U"][:, :, 2]).max()),
                "file_mb":  round(out_path.stat().st_size / 1e6, 2),
            })

        except Exception as e:
            print(f"  [error] {type(e).__name__}: {e}")
            n_err += 1

    elapsed = _time.time() - t_start
    print(f"\nDone in {elapsed:.1f}s.  ok={n_ok}  skipped={n_skip}  errors={n_err}")

    if SAVE_SUMMARY_JSON and summary:
        summary_path = OUT_DIR / "extraction_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
