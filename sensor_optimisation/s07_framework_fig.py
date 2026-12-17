"""Fig 1: optimisation framework schematic."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import FIG
plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(figsize=(7.2, 2.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")


def box(x, y, w, h, t, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="0.3", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.4)


def arr(x0, y0, x1, y1, t=""):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="0.25", lw=0.9))
    if t:
        ax.text((x0 + x1) / 2 + 4, (y0 + y1) / 2 + 2, t, ha="left", fontsize=6.5, color="0.25")

ax.text(1, 38, "Offline: sensor design", fontsize=8.5, weight="bold")
box(1, 25, 17, 10, "130 FE simulations\n7,950 nodes, 21 steps\n(104 design / 26 test)", "#eef3f8")
L = "\n".join
box(23, 25, 17, 10, L([r"POD basis $\Phi_R$", "(per CV fold and", "final, R = 10-30)"]), "#eef3f8")
box(45, 25, 25, 10, L(["Sensor optimisation", r"min $J_{CV}(S)$,  |S| = k,  S $\subset$ C", "QDEIM | greedy | GA"]), "#e6f4ea")
box(75, 25, 23, 10, L(["Pareto front (k, R, RMSE)", r"min k  s.t.  RMSE $\leq$ RMSE$_{ref}$", "+ conditioning check"]), "#e6f4ea")
arr(18.5, 30, 22.5, 30); arr(40.5, 30, 44.5, 30); arr(70.5, 30, 74.5, 30)
ax.text(1, 18, "Online: full-field prediction", fontsize=8.5, weight="bold")
box(1, 3, 17, 10, L(["Forming inputs", r"cone angles $\theta_L, \theta_R$", "and rates, time"]), "#fdf1e6")
box(23, 3, 17, 10, "Random Forest\npredicts $u$ at the\nk optimised nodes", "#fdf1e6")
box(45, 3, 25, 10, L(["Gappy POD", r"$\hat a=(\Phi_s^T\Phi_s+\lambda I)^{-1}\Phi_s^T(u_s-\bar u_s)$"]), "#fdf1e6")
box(75, 3, 23, 10, L(["Full field", r"$\hat u=\bar u+\Phi_R\hat a$", "(7,950 nodes)"]), "#fdf1e6")
arr(18.5, 8, 22.5, 8); arr(40.5, 8, 44.5, 8); arr(70.5, 8, 74.5, 8)
arr(86, 24.4, 57, 13.6, "selected nodes S*, R*")
fig.savefig(FIG / "fig1_framework.png", dpi=300, bbox_inches="tight")
