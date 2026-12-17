"""
common.py - shared data loading, POD and gappy-POD helpers for the SPS sensor-optimisation study.

Conventions (same as Paper III):
  * 130 FE cases, 7950 sheet nodes, 21 time steps, displacements in metres.
  * Split with seed 42: 26 TEST cases (never used for any choice), 104 DESIGN cases.
  * The 104 design cases are used (a) to build the final POD basis and (b) in 5-fold
    cross-validation for the sensor-selection objective.
  * A sensor = one node measuring (ux, uy, uz).
  * Gappy POD: a = (Ps^T Ps + lam I)^-1 Ps^T (u_s - mean_s), lam = 1e-8.
"""
import os
from pathlib import Path
import numpy as np

CASES_DIR = Path(os.environ.get("POD_DATA_DIR", "data/npz_cases_full"))
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SEED = 42
LAM = 1e-8
N_FOLDS = 5

EDGE_NODE_IDS = [
    4211, 4323, 4328, 4332, 4337, 4342, 4347, 4352, 4357, 4362, 4367, 4372, 4377, 4382, 4387, 4213, 4212,
    4396, 4401, 4406, 4411, 4416, 4421, 4426, 4431, 4436, 4441, 4446, 4451, 4456, 4461,
    4214, 4314, 4309, 4305, 4300, 4295, 4290, 4285, 4280, 4275, 4270, 4265, 4260, 4255, 4250, 4245, 4240,
    4235, 4230, 4225, 4220, 4469, 4474, 4479, 4484, 4489, 4494, 4499, 4504, 4509, 4514, 4519,
    4524, 4529, 4534, 4539, 4541, 4546, 4551, 4556, 4561, 4566,
]

FILES = sorted(CASES_DIR.glob("case_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
CASE_IDS = [int(p.stem.split("_")[1]) for p in FILES]
_perm = np.random.RandomState(SEED).permutation(len(FILES))
_n_test = int(0.2 * len(FILES))
TEST = sorted(_perm[:_n_test].tolist())
DESIGN = sorted(_perm[_n_test:].tolist())

_d0 = np.load(FILES[0])
X0 = _d0["X0"].astype(np.float64)
NODE_IDS = _d0["node_ids"]
TIME = _d0["time"].astype(np.float64)
N, T = X0.shape[0], TIME.shape[0]
NIDX = {int(n): i for i, n in enumerate(NODE_IDS)}
EDGE73 = np.array([NIDX[n] for n in EDGE_NODE_IDS])

_xi = (X0[:, 0] - X0[:, 0].min()) / np.ptp(X0[:, 0])
_eta = (X0[:, 1] - X0[:, 1].min()) / np.ptp(X0[:, 1])
BOUNDARY = np.where((_xi < 1e-6) | (_xi > 1 - 1e-6) | (_eta < 1e-6) | (_eta > 1 - 1e-6))[0]

_cache = {}


def load_U(i):
    """(T, N, 3) displacement of case index i (float64, metres)."""
    if i not in _cache:
        _cache[i] = np.load(FILES[i])["U"].astype(np.float64)
    return _cache[i]


def load_angles(i):
    return np.load(FILES[i])["angles"].astype(np.float64)


def snapshots(idx):
    """(3N, len(idx)*T) snapshot matrix, columns ordered case by case."""
    return np.concatenate([load_U(i).reshape(T, 3 * N) for i in idx]).T


def pod_basis(idx, r):
    S = snapshots(idx)
    mean = S.mean(1)
    Sc = S - mean[:, None]
    w, V = np.linalg.eigh(Sc.T @ Sc)
    w, V = w[::-1], V[:, ::-1]
    energy = np.cumsum(np.clip(w, 0, None)) / np.clip(w, 0, None).sum()
    phi = (Sc @ V[:, :r]) / np.sqrt(w[:r])[None, :]
    return mean, phi, w, energy


def trajectory_nodes(k_nearest=10):
    """Paper III fold-path nodes: union over all cases/time steps of the K nearest nodes
    (deformed xy) to the tool origin, minus the edge nodes."""
    counts = np.zeros(N, int)
    for i in range(len(FILES)):
        U = load_U(i)
        for t in range(T):
            d = np.linalg.norm(X0[:, :2] + U[t, :, :2], axis=1)
            counts[np.argsort(d)[:k_nearest]] += 1
    tr = np.where(counts > 0)[0]
    return np.array([i for i in tr if i not in set(EDGE73.tolist())])


def reconstruct(phi, mean, sel, Us):
    """Gappy POD. sel: node indices; Us: (len(sel)*3, S) sensor displacements -> full field (3N, S)."""
    sel = np.asarray(sel)
    r = phi.shape[1]
    P = phi.reshape(N, 3, r)[sel].reshape(-1, r)
    ms = mean.reshape(N, 3)[sel].reshape(-1)
    a = np.linalg.solve(P.T @ P + LAM * np.eye(r), P.T @ (Us - ms[:, None]))
    return mean[:, None] + phi @ a


def cond(phi, sel):
    r = phi.shape[1]
    return float(np.linalg.cond(phi.reshape(N, 3, r)[np.asarray(sel)].reshape(-1, r)))


def sensor_values(Ufull, sel):
    """Ufull (3N, S) -> (3k, S) at nodes sel."""
    return Ufull.reshape(N, 3, -1)[np.asarray(sel)].reshape(len(sel) * 3, -1)


def rmse_mm(err):
    """per-component RMSE over everything, in mm (the metric of Paper III)."""
    return 1e3 * float(np.sqrt(np.mean(err ** 2)))
