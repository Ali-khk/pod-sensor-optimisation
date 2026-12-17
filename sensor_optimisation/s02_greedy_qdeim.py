"""Greedy (CV objective) and QDEIM sensor sets for R in RS, whole sheet and edges only."""
import json, time, numpy as np
from opt import *

RS = [10, 15, 20, 30]
KMAX = 50
out = {}
for R in RS:
    obj = Objective(R)
    mean, phi, _, _ = pod_basis(DESIGN, R)
    t0 = time.time(); q = qdeim(phi, KMAX); tq = time.time() - t0
    t0 = time.time(); qe = qdeim(phi, KMAX, BOUNDARY); tqe = time.time() - t0
    t0 = time.time(); g, gh = greedy(obj, KMAX); tg = time.time() - t0
    t0 = time.time(); ge, geh = greedy(obj, KMAX, BOUNDARY); tge = time.time() - t0
    out[R] = {"qdeim_sheet": q, "qdeim_edges": qe, "greedy_sheet": g, "greedy_edges": ge,
              "greedy_sheet_cv": gh, "greedy_edges_cv": geh,
              "time_s": {"qdeim_sheet": tq, "qdeim_edges": tqe, "greedy_sheet": tg, "greedy_edges": tge}}
    print(f"R={R}: greedy sheet {tg:.0f}s edges {tge:.0f}s, cv@12 {gh[11]:.3f}/{geh[11]:.3f}", flush=True)
    json.dump(out, open(RES / "greedy_qdeim_sets.json", "w"), indent=1)
