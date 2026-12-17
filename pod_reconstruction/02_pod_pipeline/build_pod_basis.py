"""
build_pod_basis.py
------------------
Build a POD (Proper Orthogonal Decomposition) basis from the full-sheet
displacement snapshots produced by extract_full_sheet_to_npz.py.

Output:  pod_r<R>.npz  with arrays:
    Phi      : (3N, R)  POD modes, columns orthonormal
    mean     : (3N,)    snapshot mean (subtracted before SVD)
    sigma    : (K,)     all singular values (for diagnostics)
    energy   : (K,)     cumulative energy fraction
    node_id  : (N,)     node IDs (sorted, same as in case .npz files)
    R        : ()       chosen truncation rank
    info     : dict    {n_cases, n_steps, n_nodes, snapshots_used, ...}

Also writes:
    pod_diagnostics.png : singular-value decay + cumulative energy

Notes:
- Snapshots are flattened displacement vectors of length 3N (x,y,z interleaved
  per node) — this matches how your existing pipeline indexes edge_dofs as
  [3*i, 3*i+1, 3*i+2].
- The basis includes ALL cases and ALL time steps by default. You can hold out
  a TEST split if you want a fully independent generalization test downstream;
  for now we use everything so the basis is as expressive as possible.
"""

import os
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# CONFIG
# =====================================================

CASES_DIR = Path(
    os.environ.get("POD_DATA_DIR", "data/npz_cases_full")
)

OUT_DIR = CASES_DIR / "pod_model"

# Truncation strategy:
#   - if R is an int, keep that many modes
#   - if R is a float in (0,1), keep enough modes to capture that fraction of energy
R = 0.999    # 99.9% energy by default; will print actual chosen rank
R_HARD_CAP = 200  # safety cap

# Optionally exclude some cases from the basis (e.g. reserve as test cases).
# Use this once you have a train/test split. Empty list = use everything.
EXCLUDE_CASE_IDS: list[int] = []


# =====================================================
# LOAD ALL SNAPSHOTS
# =====================================================

def load_all_snapshots(cases_dir: Path,
                       exclude_ids: list[int]):
    case_files = sorted(cases_dir.glob("case_*.npz"),
                        key=lambda p: int(p.stem.split("_")[1]))

    excluded = set(exclude_ids)
    case_files = [p for p in case_files
                  if int(p.stem.split("_")[1]) not in excluded]

    print(f"Loading {len(case_files)} cases from {cases_dir} ...")

    # Validate consistency from first file
    d0 = np.load(case_files[0])
    N = d0["X0"].shape[0]
    T = d0["time"].shape[0]
    ref_ids = d0["node_ids"]
    print(f"  N={N} nodes, T={T} timesteps per case")

    # Allocate snapshot matrix:  X has shape (3N, S) where S = total snapshots
    S = len(case_files) * T
    X = np.empty((3 * N, S), dtype=np.float64)  # float64 for stable SVD

    s = 0
    for k, f in enumerate(case_files):
        d = np.load(f)
        if d["X0"].shape[0] != N or d["time"].shape[0] != T:
            raise RuntimeError(f"{f.name} has inconsistent shape "
                               f"(N={d['X0'].shape[0]}, T={d['time'].shape[0]})")
        if not np.array_equal(d["node_ids"], ref_ids):
            raise RuntimeError(f"{f.name} has different node_ids ordering "
                               f"than {case_files[0].name}. Re-extract.")

        # Flatten (T, N, 3) -> (T, 3N) -> transpose to (3N, T)
        U_flat = d["U"].reshape(T, 3 * N).astype(np.float64)
        X[:, s:s + T] = U_flat.T
        s += T

        if (k + 1) % 20 == 0:
            print(f"  loaded {k+1}/{len(case_files)}")

    print(f"  snapshot matrix X: shape={X.shape}, dtype={X.dtype}, "
          f"size={X.nbytes/1e9:.2f} GB")

    return X, ref_ids, len(case_files), T


# =====================================================
# COMPUTE POD
# =====================================================

def compute_pod(X: np.ndarray):
    """Return Phi (3N,K), sigma (K,), mean (3N,), energy fractions (K,)."""
    print("\nComputing snapshot mean ...")
    mean = X.mean(axis=1)                          # (3N,)
    Xc = X - mean[:, None]

    # Use the snapshot method when S << 3N (typical here):
    #   3N ~ 24000, S ~ 130*21 = 2730 -> snapshot method wins by ~10x
    n_dofs, S = Xc.shape
    use_snapshot = S < n_dofs
    print(f"snapshot matrix: {n_dofs} x {S}, "
          f"using {'snapshot' if use_snapshot else 'direct'} SVD")

    if use_snapshot:
        # K = Xc^T Xc / (S-1)  is S x S; eigen-decompose, then reconstruct Phi
        print("computing K = Xc^T Xc ...")
        K = Xc.T @ Xc                              # (S, S)
        print("eigendecomposing K ...")
        eigvals, eigvecs = np.linalg.eigh(K)       # ascending
        # reverse to descending
        eigvals = eigvals[::-1]
        eigvecs = eigvecs[:, ::-1]
        # clip tiny negatives from numerical noise
        eigvals = np.clip(eigvals, 0.0, None)
        sigma = np.sqrt(eigvals)                   # (S,)

        # Phi_i = Xc @ v_i / sigma_i  for sigma_i > tol
        tol = sigma.max() * 1e-12
        keep = sigma > tol
        print(f"effective rank (sigma > {tol:.2e}): {keep.sum()}")

        Phi = (Xc @ eigvecs[:, keep]) / sigma[keep][None, :]
        sigma = sigma[keep]
    else:
        print("running full SVD ...")
        U_, sigma, _ = np.linalg.svd(Xc, full_matrices=False)
        Phi = U_

    # Energy fractions (singular values are sqrt of eigenvalues of covariance;
    # energy ~ sigma^2)
    e = sigma ** 2
    energy = np.cumsum(e) / e.sum()

    return Phi, sigma, mean, energy


def pick_rank(sigma: np.ndarray, energy: np.ndarray, R, hard_cap: int):
    if isinstance(R, float) and 0.0 < R < 1.0:
        r = int(np.searchsorted(energy, R) + 1)
    elif isinstance(R, int):
        r = R
    else:
        raise ValueError(f"R must be int or float in (0,1), got {R}")
    r = min(r, len(sigma), hard_cap)
    return r


# =====================================================
# MAIN
# =====================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X, node_ids, n_cases, T = load_all_snapshots(CASES_DIR, EXCLUDE_CASE_IDS)
    N = X.shape[0] // 3

    Phi_full, sigma, mean, energy = compute_pod(X)

    r = pick_rank(sigma, energy, R, R_HARD_CAP)
    print(f"\nChosen rank R = {r}")
    print(f"  energy captured: {energy[r-1]*100:.4f}%")
    if r < len(sigma):
        print(f"  next mode would add: {(energy[r]-energy[r-1])*100:.4f}%")

    Phi = Phi_full[:, :r].astype(np.float32)
    mean_f32 = mean.astype(np.float32)

    out_path = OUT_DIR / f"pod_r{r}.npz"
    np.savez_compressed(
        out_path,
        Phi=Phi,
        mean=mean_f32,
        sigma=sigma.astype(np.float32),
        energy=energy.astype(np.float32),
        node_id=node_ids,             # same key as your existing pipeline expects
        R=np.int32(r),
    )
    print(f"\nSaved POD basis to {out_path}")
    print(f"  Phi shape  : {Phi.shape}")
    print(f"  mean shape : {mean_f32.shape}")
    print(f"  file size  : {out_path.stat().st_size/1e6:.2f} MB")

    # ---- Diagnostics figure ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].semilogy(np.arange(1, len(sigma)+1), sigma, ".-")
    axes[0].axvline(r, color="r", ls="--", label=f"R={r}")
    axes[0].set_xlabel("mode index")
    axes[0].set_ylabel("singular value (log)")
    axes[0].set_title("singular value decay")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(np.arange(1, len(energy)+1), 100*energy, ".-")
    axes[1].axvline(r, color="r", ls="--",
                    label=f"R={r} ({100*energy[r-1]:.3f}%)")
    axes[1].set_xlabel("mode index")
    axes[1].set_ylabel("cumulative energy (%)")
    axes[1].set_title("captured energy")
    axes[1].set_ylim(min(95, 100*energy[0]*0.95), 100.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig_path = OUT_DIR / "pod_diagnostics.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"  diagnostics figure: {fig_path}")

    # ---- Summary JSON ----
    info = {
        "n_cases_used": n_cases,
        "n_steps_per_case": T,
        "n_nodes": N,
        "n_dofs": 3 * N,
        "snapshots_used": int(X.shape[1]),
        "excluded_cases": EXCLUDE_CASE_IDS,
        "R_strategy": R if isinstance(R, int) else f"{R*100:.2f}% energy",
        "R_chosen": int(r),
        "energy_at_R": float(energy[r-1]),
        "first_5_sigma": [float(s) for s in sigma[:5]],
    }
    with open(OUT_DIR / "pod_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"  info: {OUT_DIR/'pod_info.json'}")


if __name__ == "__main__":
    main()
