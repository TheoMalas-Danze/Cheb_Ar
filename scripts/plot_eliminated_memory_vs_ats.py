"""Plot results/eliminated_memory_vs_ats.pkl: eliminated memory-only Lindbladian vs full Floquet ATS.

Usage: python scripts/plot_eliminated_memory_vs_ats.py [--Da [--Db]]
No flag: results/eliminated_memory_vs_ats.png. --Da: results/eliminated_memory_vs_ats_Da.png, ratio of the run without
D_a dotted. --Da --Db: results/eliminated_memory_vs_ats_Da_Db.png, ratio of the D_a-only run dotted.
"""

import pathlib
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
SURFACE, INK, MUTED, GRID_C = "#fcfcfb", "#1f2328", "#6b7280", "#e5e7eb"
BLUES = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, lw=0.5, color=GRID_C)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def main():
    import sys

    da = "--Da" in sys.argv
    db = da and "--Db" in sys.argv
    tag = ("_Da" if da else "") + ("_Db" if db else "")
    ref_tag = "_Da" if db else ""
    with open(REPO / "results" / f"eliminated_memory_vs_ats{tag}.pkl", "rb") as f:
        D = pickle.load(f)
    D0 = None
    if da:
        with open(REPO / "results" / f"eliminated_memory_vs_ats{ref_tag}.pkl", "rb") as f:
            D0 = pickle.load(f)
    eps = sorted({k[1] for k in D})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 6.4), facecolor=SURFACE, constrained_layout=True)
    for e, col in zip(eps, BLUES):
        ks = sorted(k for k in D if k[1] == e)
        x = np.array([k[0] for k in ks])
        ats = np.array([D[k]["ats"]["rate"] for k in ks])
        el = np.array([D[k]["SFS"] for k in ks])
        g = D[ks[0]]["params"]["g"] / (2 * np.pi) * 1e3
        ax.plot(x, ats, "-o", color=col, lw=2, ms=4)
        ax.plot(x, el, "--s", color=col, lw=1.6, ms=4, mfc=SURFACE)
        ax2.plot(x, el / ats, "-o", color=col, lw=2, ms=4, label=f"{g:.1f} MHz ($\\epsilon_p$ {e:g})")
        if D0 is not None:
            k0 = [k for k in ks if k in D0]
            ax2.plot([k[0] for k in k0], [D0[k]["SFS"] / D0[k]["ats"]["rate"] for k in k0], ":", color=col, lw=1.3)
    ax.set_yscale("log")
    ax.set_xlabel(r"cat size $|\alpha|^2$", color=INK)
    ax.set_ylabel("bit-flip rate (1/ns)", color=INK)
    ax.set_title("Full Floquet ATS (solid) vs eliminated memory-only Lindbladian (dashed)"
                 + (r" with $D_a\,a^\dagger a$" if da else "") + (r" $+\,D_b\,b^\dagger b$" if db else ""), loc="left", color=INK,
                 fontsize=11)
    ax.legend(handles=[Line2D([], [], color=MUTED, marker="o", label="full ATS"),
                       Line2D([], [], color=MUTED, ls="--", marker="s", mfc=SURFACE, label="eliminated (N = 80)" + (r" + $D_a$" if da else "") + (r" + $D_b$" if db else ""))],
              frameon=False, loc="lower left")
    style(ax)
    ax2.set_yscale("log")
    ax2.axhline(1, color=MUTED, lw=1, ls="--")
    ax2.set_xlabel(r"cat size $|\alpha|^2$", color=INK)
    ax2.set_ylabel(r"$\Gamma_{\rm elim} / \Gamma_{\rm ATS}$", color=INK)
    ax2.set_title(r"Ratio, by $g/2\pi$ ($\kappa_b/g = 8.39$, $\kappa_1 = 0.005\,\kappa_2$)", loc="left", color=INK,
                  fontsize=11)
    if da:
        ax2.plot([], [], ":", color=MUTED, label="$D_a$ only" if db else "without $D_a$")
    ax2.legend(frameon=False, fontsize=9, title=r"$g/2\pi$")
    style(ax2)
    out = REPO / "results" / f"eliminated_memory_vs_ats{tag}.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
