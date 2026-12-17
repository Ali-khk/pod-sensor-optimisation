"""
extract_d3plot_to_npz.py
------------------------
Batch extraction of LS-DYNA d3plot results into .npz files for the
surrogate-modelling pipeline (LSTM/CNN + POD reconstruction).

For each numbered simulation folder under ROOT, this script:
  1. Loads the d3plot
  2. Extracts:
        - initial node coordinates  X0      (N, 3)
        - displacement history      U       (T, N, 3)
        - time vector               time    (T,)
        - cone rotation angles      angles  (T, 2)  -- left, right
        - sheet node IDs            node_ids (N,)
  3. Saves case_<folder_id>.npz with the schema your existing pipeline expects.

Requirements:
    pip install lasso-python numpy
"""

import os
import glob
import numpy as np

try:
    from lasso.dyna import D3plot, ArrayType
except ImportError:
    raise SystemExit(
        "lasso-python is required. Install with:\n"
        "    pip install lasso-python"
    )

# ============================================================
# CONFIGURATION  -- EDIT THESE
# ============================================================

# Root folder containing the numbered simulation subfolders (22, 23, 28, ...).
# Folder with one numbered sub-folder (d3plot files) per simulation case
# Set this to the actual absolute path.
ROOT = os.environ.get("POD_RAW_DIR", "data/d3plot_cases")

# Where to write the extracted .npz files.
OUT_DIR = os.environ.get("POD_DATA_DIR", "data/npz_cases_new")

# ---------- Sheet identification ----------
# Method A (default): by node-ID range. Your EDGE_NODE_IDS run 4211..4566, so
# the sheet's node IDs all sit in a narrow band. This is the simplest filter.
SHEET_NODE_ID_MIN = 4200
SHEET_NODE_ID_MAX = 4600

# Method B (optional): by *PART title in the keyword deck. Set SHEET_PART_NAME to
# a substring of the sheet part's title (e.g. "blank" or "sheet"). Set to None
# to fall back to the node-ID range above.
SHEET_PART_NAME = None

# ---------- Cone-angle extraction ----------
# Choose ONE of:
#   "rigid_body" : read from rigid-body rotation matrices stored in d3plot
#   "load_curve" : read from a CSV file in each simulation folder
#   "placeholder": write zeros (use to smoke-test the rest of the pipeline)
ANGLES_SOURCE = "rigid_body"

# For ANGLES_SOURCE = "rigid_body":
# part-title substrings to identify the left and right cones
CONE_PART_TITLES = {
    "left":  "cone_left",   # <-- edit to match your *PART titles
    "right": "cone_right",
}
# axis the cones rotate about (0=x, 1=y, 2=z)
CONE_ROTATION_AXIS = 2

# For ANGLES_SOURCE = "load_curve":
# filename to look for inside each simulation folder
# CSV expected as columns: time, angle_left, angle_right
LOAD_CURVE_FILENAME = "angles.csv"

# ---------- Run options ----------
OVERWRITE = False    # if True, regenerate npz files that already exist
VERBOSE_FIRST = True # print extra diagnostics for the first processed case

# ============================================================
# HELPERS
# ============================================================

def find_d3plot(folder: str) -> str | None:
    """Locate the master d3plot file in a folder."""
    primary = os.path.join(folder, "d3plot")
    if os.path.isfile(primary):
        return primary
    matches = sorted(glob.glob(os.path.join(folder, "d3plot*")))
    # exclude obvious non-master files like d3plot.xxx (states), keep the base
    matches = [m for m in matches if os.path.basename(m) == "d3plot"] or matches
    return matches[0] if matches else None


def get_sheet_mask(d3: D3plot, node_ids: np.ndarray) -> np.ndarray:
    """Boolean mask over node_ids selecting the sheet's nodes."""
    if SHEET_PART_NAME is not None:
        try:
            part_titles = d3.arrays[ArrayType.part_titles]
        except KeyError:
            print("    [warn] part_titles not in d3plot; falling back to ID range")
            return (node_ids >= SHEET_NODE_ID_MIN) & (node_ids <= SHEET_NODE_ID_MAX)

        matching = [i for i, t in enumerate(part_titles)
                    if SHEET_PART_NAME.lower() in str(t).lower()]
        if not matching:
            print(f"    [warn] no part matching '{SHEET_PART_NAME}'; falling back to ID range")
            return (node_ids >= SHEET_NODE_ID_MIN) & (node_ids <= SHEET_NODE_ID_MAX)

        shell_nodes = d3.arrays[ArrayType.element_shell_node_indexes]  # (E,4) -> node INDICES
        shell_parts = d3.arrays[ArrayType.element_shell_part_indexes]  # (E,)
        wanted_e    = np.isin(shell_parts, matching)
        wanted_idx  = np.unique(shell_nodes[wanted_e].ravel())
        mask = np.zeros_like(node_ids, dtype=bool)
        mask[wanted_idx] = True
        return mask

    return (node_ids >= SHEET_NODE_ID_MIN) & (node_ids <= SHEET_NODE_ID_MAX)


def angles_from_rigid_body(d3: D3plot, T: int, verbose: bool = False) -> np.ndarray:
    """Extract (T,2) left/right cone rotation about CONE_ROTATION_AXIS from
    the rigid-body rotation matrices stored in d3plot."""
    try:
        R_all       = d3.arrays[ArrayType.rigid_body_rotation_matrix]  # (T, n_rb, 3, 3)
        part_titles = d3.arrays[ArrayType.part_titles]
    except KeyError as e:
        print(f"    [warn] rigid-body data missing in d3plot ({e}); angles=0")
        return np.zeros((T, 2), dtype=np.float32)

    if verbose:
        print("    available part titles:")
        for i, t in enumerate(part_titles):
            print(f"      [{i}] {t}")

    side_idx = {}
    for side, substr in CONE_PART_TITLES.items():
        matches = [i for i, t in enumerate(part_titles)
                   if substr.lower() in str(t).lower()]
        side_idx[side] = matches[0] if matches else None
        if matches and verbose:
            print(f"    {side} cone -> part index {matches[0]} ('{part_titles[matches[0]]}')")
        elif not matches:
            print(f"    [warn] no part title matches '{substr}' for {side} cone")

    out = np.zeros((T, 2), dtype=np.float32)
    for col, side in enumerate(["left", "right"]):
        i = side_idx[side]
        if i is None:
            continue
        R = R_all[:, i, :, :]                   # (T,3,3)
        if CONE_ROTATION_AXIS == 2:             # rotation about z
            out[:, col] = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        elif CONE_ROTATION_AXIS == 1:           # rotation about y
            out[:, col] = np.arctan2(R[:, 0, 2], R[:, 2, 2])
        else:                                    # rotation about x
            out[:, col] = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    return out


def angles_from_csv(folder: str, T: int, time: np.ndarray) -> np.ndarray:
    path = os.path.join(folder, LOAD_CURVE_FILENAME)
    if not os.path.isfile(path):
        print(f"    [warn] no angle CSV at {path}; angles=0")
        return np.zeros((T, 2), dtype=np.float32)

    arr = np.loadtxt(path, delimiter=",")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[1] < 3:
        print(f"    [warn] {path} has <3 columns; expected time,left,right")
        return np.zeros((T, 2), dtype=np.float32)

    t_csv, l_csv, r_csv = arr[:, 0], arr[:, 1], arr[:, 2]
    # interpolate onto the d3plot time grid
    l = np.interp(time, t_csv, l_csv)
    r = np.interp(time, t_csv, r_csv)
    return np.column_stack([l, r]).astype(np.float32)


def extract_case(folder: str, case_id: int, verbose: bool = False) -> dict | None:
    d3plot_path = find_d3plot(folder)
    if d3plot_path is None:
        print("  [skip] no d3plot found")
        return None

    d3 = D3plot(d3plot_path)

    time     = np.asarray(d3.arrays[ArrayType.global_timesteps],   dtype=np.float32)
    node_ids = np.asarray(d3.arrays[ArrayType.node_ids],           dtype=np.int64)
    coords0  = np.asarray(d3.arrays[ArrayType.node_coordinates],   dtype=np.float32)
    disp_all = np.asarray(d3.arrays[ArrayType.node_displacement],  dtype=np.float32)
    T = time.shape[0]

    # Sanity: lasso returns displacement (not absolute coords). Verify.
    if verbose:
        u0_max = float(np.abs(disp_all[0]).max())
        print(f"    sanity: max|U[t=0]| = {u0_max:.3e}  (should be ~0 for displacement)")
        if u0_max > 1.0:
            print("    [warn] looks like absolute coordinates, not displacement.")
            print("           consider:   disp_all = disp_all - coords0[None,:,:]")

    mask     = get_sheet_mask(d3, node_ids)
    X0       = coords0[mask]
    U        = disp_all[:, mask, :]
    sheet_id = node_ids[mask]

    if verbose:
        print(f"    sheet nodes kept: {mask.sum()} / {len(node_ids)}")
        print(f"    X0 bbox: x [{X0[:,0].min():.2f}, {X0[:,0].max():.2f}]"
              f"  y [{X0[:,1].min():.2f}, {X0[:,1].max():.2f}]"
              f"  z [{X0[:,2].min():.2f}, {X0[:,2].max():.2f}]")

    if ANGLES_SOURCE == "rigid_body":
        angles = angles_from_rigid_body(d3, T, verbose=verbose)
    elif ANGLES_SOURCE == "load_curve":
        angles = angles_from_csv(folder, T, time)
    elif ANGLES_SOURCE == "placeholder":
        angles = np.zeros((T, 2), dtype=np.float32)
    else:
        raise ValueError(f"unknown ANGLES_SOURCE={ANGLES_SOURCE}")

    return {
        "case_id":  np.int32(case_id),
        "X0":       X0.astype(np.float32),
        "U":        U.astype(np.float32),
        "time":     time.astype(np.float32),
        "angles":   angles.astype(np.float32),
        "node_ids": sheet_id.astype(np.int64),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.isdir(ROOT):
        raise SystemExit(f"ROOT does not exist: {ROOT}")

    folders = sorted(
        [os.path.join(ROOT, d) for d in os.listdir(ROOT)
         if os.path.isdir(os.path.join(ROOT, d)) and d.isdigit()],
        key=lambda p: int(os.path.basename(p)),
    )
    print(f"Found {len(folders)} numbered simulation folders under:\n  {ROOT}")
    print(f"Writing .npz files to:\n  {OUT_DIR}\n")

    n_ok = n_skip = n_err = 0
    for k, folder in enumerate(folders):
        case_id  = int(os.path.basename(folder))
        out_path = os.path.join(OUT_DIR, f"case_{case_id}.npz")

        print(f"[{k+1}/{len(folders)}] case {case_id}  ({folder})")
        if os.path.exists(out_path) and not OVERWRITE:
            print(f"  [skip] already exists")
            n_skip += 1
            continue

        try:
            data = extract_case(folder, case_id,
                                verbose=(VERBOSE_FIRST and n_ok == 0))
            if data is None:
                n_skip += 1
                continue
            np.savez_compressed(out_path, **data)
            print(f"  [ok] N={data['X0'].shape[0]} nodes, "
                  f"T={data['time'].shape[0]} steps -> {out_path}")
            n_ok += 1
        except Exception as e:
            print(f"  [error] {type(e).__name__}: {e}")
            n_err += 1

    print(f"\nDone. ok={n_ok}, skipped={n_skip}, errors={n_err}")


if __name__ == "__main__":
    main()
