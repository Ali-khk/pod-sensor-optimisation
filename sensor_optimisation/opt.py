"""
opt.py - objective function and the three sensor-selection optimisers.

Design problem (for a fixed number of POD modes R):
    design variable  S  subset of candidate nodes C (whole sheet or edges only), |S| = k
    objective        J(S) = 5-fold cross-validated full-field RMSE of gappy-POD reconstruction
                     on the 104 design cases (test cases never used)
    optional robust  J_sigma(S) = sqrt( J(S)^2 + sigma^2 * tr((Ps^T Ps)^-1) / (3N) )   (noise of std sigma
                     on every sensor reading, expected extra error of the least-squares estimate)

Optimisers:
    qdeim(...)   column-pivoted QR of Phi^T (model based, no data, deterministic)
    greedy(...)  forward selection, adds the node that most reduces J
    ga(...)      genetic algorithm on fixed-cardinality integer chromosomes
"""
import time
import numpy as np
from scipy.linalg import qr
from scipy.spatial import cKDTree
from common import *

CACHE = RES / "cache"
CACHE.mkdir(exist_ok=True)


def folds():
    rng = np.random.RandomState(SEED + 7)
    d = np.array(DESIGN)[rng.permutation(len(DESIGN))]
    return [sorted(d[f::N_FOLDS].tolist()) for f in range(N_FOLDS)]


def build_cache(R):
    """per fold: PN (N,3,R) basis, Y (N,3,S) centred validation data, Astar (R,S), resid (float)."""
    fn = CACHE / f"folds_R{R}.npz"
    if fn.exists():
        return
    out = {}
    for f, val in enumerate(folds()):
        tr = sorted(set(DESIGN) - set(val))
        mean, phi, _, _ = pod_basis(tr, R)
        Y = snapshots(val) - mean[:, None]
        A = phi.T @ Y
        resid = float(np.sum(Y ** 2) - np.sum(A ** 2))
        out[f"PN{f}"] = phi.reshape(N, 3, R).astype(np.float64)
        out[f"Y{f}"] = Y.reshape(N, 3, -1)
        out[f"A{f}"] = A
        out[f"res{f}"] = resid
    np.savez(fn, **out)


class Objective:
    def __init__(self, R, sigma=0.0):
        build_cache(R)
        z = np.load(CACHE / f"folds_R{R}.npz")
        self.R, self.sigma = R, sigma
        self.PN = [z[f"PN{f}"] for f in range(N_FOLDS)]
        self.Y = [z[f"Y{f}"] for f in range(N_FOLDS)]
        self.A = [z[f"A{f}"] for f in range(N_FOLDS)]
        self.res = [float(z[f"res{f}"]) for f in range(N_FOLDS)]
        self.ntot = [3 * N * y.shape[2] for y in self.Y]
        self.neval = 0

    def __call__(self, sel):
        """CV RMSE in mm (with the optional noise term)."""
        self.neval += 1
        sel = np.asarray(sel)
        R = self.R
        mse = []
        for PN, Y, A, res, nt in zip(self.PN, self.Y, self.A, self.res, self.ntot):
            P = PN[sel].reshape(-1, R)
            M = P.T @ P + LAM * np.eye(R)
            a = np.linalg.solve(M, P.T @ Y[sel].reshape(len(sel) * 3, -1))
            m = (np.sum((a - A) ** 2) + res) / nt
            if self.sigma > 0:
                Mi = np.linalg.inv(M)
                m += self.sigma ** 2 * np.trace(Mi @ (P.T @ P) @ Mi) / (3 * N)
            mse.append(m)
        return 1e3 * float(np.sqrt(np.mean(mse)))


# ------------------------------------------------------------------ QDEIM
def qdeim(phi, kmax, pool=None):
    pool = np.arange(N) if pool is None else np.asarray(pool)
    r = phi.shape[1]
    rows = phi.reshape(N, 3, r)[pool].reshape(-1, r)
    _, _, piv = qr(rows.T, pivoting=True, mode="economic")
    sel = []
    for dof in piv:
        n = int(pool[dof // 3])
        if n not in sel:
            sel.append(n)
        if len(sel) == kmax:
            break
    if len(sel) < kmax:            # QR gives at most 3*|pool| >= r pivots; fill by greedy on det
        rest = [i for i in pool if i not in sel]
        while len(sel) < kmax:
            best = max(rest, key=lambda c: np.linalg.slogdet(
                (lambda P: P.T @ P + LAM * np.eye(r))(phi.reshape(N, 3, r)[sel + [c]].reshape(-1, r)))[1])
            sel.append(int(best)); rest.remove(best)
    return sel


# ------------------------------------------------------------------ greedy
def greedy(obj, kmax, pool=None, chunk=1000):
    """Forward selection on the CV objective (vectorised over candidates)."""
    pool = np.arange(N) if pool is None else np.asarray(pool)
    R = obj.R
    sel, hist = [], []
    As = [LAM * np.eye(R) for _ in range(N_FOLDS)]
    Bs = [np.zeros((R, y.shape[2])) for y in obj.Y]
    for k in range(kmax):
        cand = np.setdiff1d(pool, sel)
        tot = np.zeros(len(cand))
        for f in range(N_FOLDS):
            PN, Y, A = obj.PN[f], obj.Y[f], obj.A[f]
            for c0 in range(0, len(cand), chunk):
                c = cand[c0:c0 + chunk]
                Pc = PN[c]
                Ac = As[f][None] + np.einsum("cdr,cds->crs", Pc, Pc) + 1e-12 * np.eye(R)[None]
                Bc = Bs[f][None] + np.einsum("cdr,cds->crs", Pc, Y[c])
                ac = np.linalg.solve(Ac, Bc)
                e = (np.sum((ac - A[None]) ** 2, axis=(1, 2)) + obj.res[f]) / obj.ntot[f]
                if obj.sigma > 0:
                    Mi = np.linalg.inv(Ac)
                    e += obj.sigma ** 2 * np.einsum("crs,cst,ctr->c", Mi, Ac - LAM * np.eye(R)[None], Mi) / (3 * N)
                tot[c0:c0 + len(c)] += e / N_FOLDS
        j = int(np.argmin(tot))
        best = int(cand[j])
        sel.append(best)
        hist.append(1e3 * float(np.sqrt(tot[j])))
        for f in range(N_FOLDS):
            P = obj.PN[f][best]
            As[f] += P.T @ P
            Bs[f] += P.T @ obj.Y[f][best]
    return sel, hist


# ------------------------------------------------------------------ genetic algorithm
_tree = cKDTree(X0[:, :2])
_, NEIGH = _tree.query(X0[:, :2], k=9)           # 8 nearest mesh neighbours (+ self)


def ga(obj, k, pool=None, pop=100, gens=300, pc=0.9, tour=3, elite=2, patience=80, seed=0, init=None):
    """Fixed-cardinality GA. Chromosome = k distinct node indices from pool.
    Crossover: uniform set crossover (child drawn from the union of the parents).
    Mutation: each gene with prob 1/k is replaced by a mesh neighbour (local, 70 %)
              or a random pool node (global, 30 %). Duplicates are repaired.
    Selection: tournament; elitism keeps the best individuals."""
    rng = np.random.RandomState(seed)
    pool = np.arange(N) if pool is None else np.asarray(pool)
    inpool = np.zeros(N, bool); inpool[pool] = True
    t0 = time.time()

    def repair(ch):
        ch = list(dict.fromkeys(int(x) for x in ch if inpool[x]))
        while len(ch) < k:
            c = int(rng.choice(pool))
            if c not in ch:
                ch.append(c)
        return np.array(ch[:k])

    P = [repair(rng.choice(pool, k, replace=False)) for _ in range(pop)]
    if init is not None:
        P[0] = repair(init)
    F = np.array([obj(ch) for ch in P])
    best_hist, stall, best = [], 0, F.min()
    for g in range(gens):
        order = np.argsort(F)
        newP = [P[i].copy() for i in order[:elite]]
        while len(newP) < pop:
            a = min(rng.choice(pop, tour, replace=False), key=lambda i: F[i])
            b = min(rng.choice(pop, tour, replace=False), key=lambda i: F[i])
            if rng.rand() < pc:
                u = np.union1d(P[a], P[b])
                common = np.intersect1d(P[a], P[b])
                other = np.setdiff1d(u, common)
                child = np.concatenate([common, rng.choice(other, k - len(common), replace=False)]) \
                    if k > len(common) else common[:k]
            else:
                child = P[a].copy()
            for j in range(k):
                if rng.rand() < 1.0 / k:
                    if rng.rand() < 0.7:
                        child[j] = NEIGH[child[j], rng.randint(1, 9)]
                    else:
                        child[j] = rng.choice(pool)
            newP.append(repair(child))
        P = newP
        F = np.array([F[order[i]] if i < elite else obj(P[i]) for i in range(pop)])
        best_hist.append(float(F.min()))
        if F.min() < best - 1e-6:
            best, stall = F.min(), 0
        else:
            stall += 1
            if stall >= patience:
                break
    i = int(np.argmin(F))
    return {"sel": [int(x) for x in P[i]], "J": float(F[i]), "hist": best_hist,
            "gens": g + 1, "neval": obj.neval, "time_s": time.time() - t0}
