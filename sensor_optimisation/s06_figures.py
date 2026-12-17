"""Paper figures (300 dpi PNG) from results/*.csv|json."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
C = {"qdeim": "#1b6ca8", "greedy": "#e07b39", "ga": "#2a9d55", "ga_edges": "#8a5fbf", "random": "#9a9a9a",
     "ga_robust": "#c0392b"}
ev = pd.read_csv(RES / "eval_sets.csv")
e2e = pd.read_csv(RES / "end_to_end.csv")
ga = json.load(open(RES / "ga_runs.json"))
sets = json.load(open(RES / "sets_final.json"))
b177 = ev[(ev.method == "manual") & (ev.k == 177) & (ev.R == 15)].iloc[0]
b73 = ev[(ev.method == "manual") & (ev.k == 73) & (ev.R == 15)].iloc[0]


def sel(method, pool, R=15):
    return ev[(ev.method == method) & (ev.pool == pool) & (ev.R == R)].sort_values("k")


# ---------------- Fig 2: accuracy and conditioning vs k at R=15
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for (m, p, lab, col, ls) in [("qdeim", "sheet", "QDEIM (sheet)", C["qdeim"], "-"),
                             ("greedy", "sheet", "Greedy (sheet)", C["greedy"], "-"),
                             ("ga", "sheet", "GA (sheet)", C["ga"], "-"),
                             ("qdeim", "edges", "QDEIM (edges)", C["qdeim"], "--"),
                             ("greedy", "edges", "Greedy (edges)", C["greedy"], "--"),
                             ("ga", "edges", "GA (edges)", C["ga"], "--"),
                             ("random", "sheet", "Random (median of 20)", C["random"], ":")]:
    d = sel(m, p)
    ax[0].plot(d.k, d.test_rmse_mm, ls, marker="o", ms=3, color=col, label=lab, lw=1.2)
    if m != "random":
        ax[1].plot(d.k, d["cond"], ls, marker="o", ms=3, color=col, lw=1.2)
for b, mk, lab in [(b177, "*", "Manual 177 (edges + fold path)"), (b73, "s", "Manual 73 (edges)")]:
    ax[0].plot(b.k, b.test_rmse_mm, mk, color="k", ms=8 if mk == "*" else 5, label=lab)
    ax[1].plot(b.k, b["cond"], mk, color="k", ms=8 if mk == "*" else 5)
ax[0].axhline(b177.test_rmse_mm, color="k", lw=0.6, ls=":")
ax[0].axhline(b177.floor_mm, color="0.4", lw=0.6, ls="-.")
ax[0].text(120, b177.floor_mm * 0.93, "projection limit, R = 15", fontsize=7, color="0.3", va="top")
for a in ax:
    a.set_xscale("log"); a.set_xlabel("number of sensor nodes $k$")
    a.set_xticks([6, 10, 20, 40, 73, 177]); a.set_xticklabels(["6", "10", "20", "40", "73", "177"])
ax[0].set_yscale("log"); ax[0].set_ylabel("test RMSE (mm)"); ax[0].set_ylim(0.15, 3)
ax[1].set_yscale("log"); ax[1].set_ylabel(r"condition number $\kappa(\Phi_s)$")
ax[0].set_title("(a) reconstruction error, R = 15"); ax[1].set_title("(b) numerical stability, R = 15")
h, l = ax[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.2, 1, 1))
fig.legend(h, l, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.savefig(FIG / "fig2_rmse_cond_vs_k.png"); plt.close(fig)

# ---------------- Fig 3: joint k-R design space (GA, sheet) + Pareto front
fig, ax = plt.subplots(figsize=(3.6, 2.8))
allpts = []
for R, col in zip([10, 15, 20, 30], ["#9ecae1", "#4292c6", "#08519c", "#08306b"]):
    d = sel("ga", "sheet", R)
    ax.plot(d.k, d.test_rmse_mm, "o-", ms=3, color=col, lw=1.1, label=f"GA, R = {R}")
    allpts += list(zip(d.k, d.test_rmse_mm, [R] * len(d)))
pts = sorted(allpts)
front, bestv = [], np.inf
for k, v, R in pts:
    if v < bestv - 1e-9:
        front.append((k, v, R)); bestv = v
ax.plot([p[0] for p in front], [p[1] for p in front], "-", color="#2a9d55", lw=2.5, alpha=0.35, label="Pareto front")
ax.plot(b177.k, b177.test_rmse_mm, "k*", ms=8, label="Manual 177, R = 15")
ax.axhline(b177.test_rmse_mm, color="k", lw=0.6, ls=":")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of sensor nodes $k$"); ax.set_ylabel("test RMSE (mm)")
ax.set_xticks([6, 10, 20, 40, 177]); ax.set_xticklabels(["6", "10", "20", "40", "177"])
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "fig3_pareto_k_R.png"); plt.close(fig)
json.dump(front, open(RES / "pareto_front.json", "w"))

# ---------------- Fig 4: sensor locations
def nodes(m, p, R, k):
    return next(np.array(s["nodes"]) for s in sets if s["method"] == m and s["pool"] == p and s["R"] == R and s["k"] == k)


lay = [("(a) Manual, 177 nodes", nodes("manual", "edges+fold", 15, 177)),
       ("(b) GA sheet, 10 nodes, R = 15", nodes("ga", "sheet", 15, 10)),
       ("(c) GA edges, 12 nodes, R = 15", nodes("ga", "edges", 15, 12)),
       ("(d) GA sheet, 20 nodes, R = 20", nodes("ga", "sheet", 20, 20))]
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.3))
for a, (t, s) in zip(ax.flat, lay):
    a.add_patch(plt.Rectangle((1e3 * X0[:, 0].min(), 1e3 * X0[:, 1].min()), 1e3 * np.ptp(X0[:, 0]), 1e3 * np.ptp(X0[:, 1]),
                              fc="#eeeeee", ec="0.4", lw=0.6))
    a.axhline(0, color="0.6", lw=0.5, ls="--")
    a.scatter(1e3 * X0[s, 0], 1e3 * X0[s, 1], s=18 if len(s) < 50 else 6, c="#c0392b", edgecolors="k", lw=0.3, zorder=3)
    a.set_title(t); a.set_aspect("equal"); a.set_xlabel("x (mm)", fontsize=7); a.set_ylabel("y (mm)", fontsize=7)
    a.set_xlim(-20, 430); a.set_ylim(-165, 165); a.tick_params(labelsize=6)
fig.tight_layout(h_pad=1.2)
fig.savefig(FIG / "fig4_sensor_locations.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 5: end-to-end
order = [("manual_177", "Manual 177", 15), ("manual_73", "Manual 73", 15), ("ga_sheet_R15_k10", "GA 10", 15),
         ("ga_sheet_R15_k12", "GA 12", 15), ("ga_edges_R15_k12", "GA edges 12", 15),
         ("ga_sheet_R15_k20", "GA 20", 15), ("ga_robust_sheet_R15_k20", "GA-robust 20", 15),
         ("ga_sheet_R20_k20", "GA 20 (R=20)", 20), ("ga_sheet_R30_k40", "GA 40 (R=30)", 30)]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
ys = np.arange(len(order))[::-1]
vals_o, vals_e = [], []
for nm, lab, R in order:
    r = e2e[(e2e.set == nm) & (e2e.R == R)].iloc[0]
    vals_o.append(r.oracle_mm); vals_e.append(r.end_to_end_mm)
cols = ["0.3" if o[0].startswith("manual") else "#2a9d55" for o in order]
ax[0].barh(ys, vals_o, color=cols); ax[1].barh(ys, vals_e, color=cols)
for a, v, f in [(ax[0], vals_o, "{:.3f}"), (ax[1], vals_e, "{:.1f}")]:
    for y, x in zip(ys, v):
        a.text(x, y, " " + f.format(x), va="center", fontsize=6.5)
ax[0].set_yticks(ys); ax[0].set_yticklabels([o[1] for o in order], fontsize=7)
ax[0].set_xlabel("RMSE (mm)"); ax[1].set_xlabel("RMSE (mm)")
ax[0].set_title("(a) FE values at the sensors"); ax[1].set_title("(b) end-to-end: RF-predicted sensor values")
ax[0].set_xlim(0, 0.36); ax[1].set_xlim(0, 13.5)
fig.tight_layout(); fig.savefig(FIG / "fig5_end_to_end.png"); plt.close(fig)

# ---------------- Fig 6: noise amplification (R mismatch) + GA convergence
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for nm, lab, col in [("ga_sheet_R15_k10", "GA 10", "#2a9d55"), ("ga_sheet_R15_k20", "GA 20", "#08519c"),
                     ("ga_robust_sheet_R15_k40", "GA-robust 40", "#c0392b"), ("manual_177", "Manual 177", "k")]:
    d = e2e[e2e.set == nm].sort_values("R")
    ax[0].plot(d.R, d.end_to_end_mm, "o-", ms=3, color=col, label=lab)
ax[0].set_xlabel("POD modes used in reconstruction, R"); ax[0].set_ylabel("end-to-end RMSE (mm)")
ax[0].set_yscale("log"); ax[0].legend(frameon=False); ax[0].set_title("(a) prediction-error amplification")
for k, col in [(10, "#9ecae1"), (12, "#4292c6"), (20, "#08519c")]:
    for r in ga:
        if r["R"] == 15 and r["pool"] == "sheet" and r["sigma"] == 0 and r["k"] == k:
            ax[1].plot(np.arange(1, len(r["hist"]) + 1), r["hist"], color=col, lw=0.9,
                       label=f"k = {k}" if r["seed"] == 0 else None)
ax[1].axhline(float(ev[(ev.method == "manual") & (ev.k == 177) & (ev.R == 15)].cv_rmse_mm.iloc[0]), color="k", lw=0.6, ls=":")
ax[1].set_xlabel("generation"); ax[1].set_ylabel("CV RMSE (mm)"); ax[1].set_ylim(0.18, 0.5)
ax[1].legend(frameon=False); ax[1].set_title("(b) GA convergence, R = 15, 3 seeds")
fig.tight_layout(); fig.savefig(FIG / "fig6_amplification_convergence.png"); plt.close(fig)
print("figures saved")
