"""Stepping-stone test of the upturn in the eliminated memory model (+ D_a): Gamma vs P_sat * Gamma_sat.

For each eps_p row and alpha_sq:
  - Gamma: bit-flip rate (slowest eigenvalue of the parity-odd block, SFS ordering, N = 80);
  - regime from the classical fixed points: "cat" (no satellite), "both" (cat + satellite + the saddle between them),
    "sat" (the cat has merged with the saddle, only the satellite is left);
  - P_sat: steady-state population above the cat-satellite saddle, P(n > n_saddle) (Fock cut, "both" only);
  - Gamma_sat: the satellite's own flip rate = Gamma in the "sat" regime, fitted log-linearly over the first three
    "sat" points and extrapolated back into the "both" window. Prediction: Gamma_pred = P_sat * Gamma_sat.

Usage: python scripts/eliminated_memory_stepping_stone.py run    (writes results/eliminated_memory_stepping_stone.pkl)
       python scripts/eliminated_memory_stepping_stone.py plot   (writes results/eliminated_memory_stepping_stone.png)
"""

import pathlib
import pickle
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eliminated_memory_rates as m  # noqa: E402
import eliminated_memory_upturn as u  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "eliminated_memory_stepping_stone"
N = 80
GRID = {
    0.7: np.r_[np.arange(7.0, 8.4, 0.25), np.arange(8.45, 10.31, 0.1), np.arange(10.5, 12.01, 0.25)],
    0.9: np.r_[np.arange(5.0, 6.6, 0.25), np.arange(6.62, 6.97, 0.03), np.arange(7.0, 8.01, 0.2)],
}


def steady_state(H, jumps):
    """rho_ss from the parity-even block: L x = 0 with one row replaced by the trace condition."""
    Le, blocks, off = u.parity_liouvillian(H, jumps, odd=False)
    tr = np.zeros(Le.shape[0], complex)
    for i, (r, c) in enumerate(blocks):
        tr[off[i]:off[i + 1]] = (r[:, None] == c[None, :]).ravel()
    A = Le.copy()
    A[0] = tr
    rhs = np.zeros(Le.shape[0], complex)
    rhs[0] = 1
    rho = u.unvec(sla.solve(A, rhs), blocks, off, H.shape[0])
    return (rho + rho.conj().T) / 2


def point(alpha_sq, eps):
    p = m.params(alpha_sq, eps, D_a_on=True)
    fps, _ = u.fixed_points(p, rmax=10.0)
    stab = sorted((f for f in fps if f["kind"] == "stable"), key=lambda f: f["n"])
    sad = [f for f in fps if f["kind"] == "saddle"]  # the origin is not in fps: these are cat-satellite saddles
    regime = "both" if len(stab) >= 2 and sad else "single"  # cat or satellite: decided in run() by position
    H, L, a = m.eliminated_ops(p, N)
    jumps = [L, np.sqrt(p["kappa_1"]) * a]
    rate = -m.slowest(m.odd_liouvillian(H, jumps))[0].real
    pn = np.real(np.diag(steady_state(H, jumps)))
    n_sad = sad[0]["n"] if sad else np.nan
    p_sat = pn[int(np.ceil(n_sad)):].sum() if sad else np.nan
    return dict(alpha_sq=alpha_sq, eps=eps, rate=rate, regime=regime, n_stable=[f["n"] for f in stab],
                slow=[-max(f["ev"].real) for f in stab], n_saddle=n_sad, p_sat=p_sat, pn=pn,
                nbar=float(np.dot(np.arange(N), pn)))


def run():
    res = {}
    for eps, grid in GRID.items():
        rows = []
        for A in grid:
            r = point(round(float(A), 3), eps)
            if r["regime"] == "single":
                r["regime"] = "sat" if any(x["regime"] == "both" for x in rows) else "cat"
            rows.append(r)
            print(f"eps {eps} a2 {r['alpha_sq']:5.2f} {r['regime']:4s} rate {r['rate']:.3e}  n_stable "
                  f"{[round(x, 1) for x in r['n_stable']]}  n_saddle {r['n_saddle']:.1f}  P_sat {r['p_sat']:.3e}  "
                  f"<n> {r['nbar']:.2f}", flush=True)
        res[eps] = rows
        with open(OUT.with_suffix(".pkl"), "wb") as f:
            pickle.dump(res, f)


def gamma_sat_fit(rows):
    s = [r for r in rows if r["regime"] == "sat"][:3]
    x, y = np.array([r["alpha_sq"] for r in s]), np.log([r["rate"] for r in s])
    return np.polyfit(x, y, 1)


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURFACE, INK, MUTED, GRID_C = "#fcfcfb", "#1f2328", "#6b7280", "#e5e7eb"
    BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
    SHADE = {"cat": None, "both": "#f3efe4", "sat": "#e9eef5"}
    with open(OUT.with_suffix(".pkl"), "rb") as f:
        res = pickle.load(f)
    fig, axes = plt.subplots(3, len(res), figsize=(13, 10), facecolor=SURFACE, constrained_layout=True,
                             gridspec_kw=dict(height_ratios=[2.2, 1, 1]), sharex="col")
    for j, (eps, rows) in enumerate(sorted(res.items())):
        ax, axp, axr = axes[0, j], axes[1, j], axes[2, j]
        x = np.array([r["alpha_sq"] for r in rows])
        rate = np.array([r["rate"] for r in rows])
        reg = np.array([r["regime"] for r in rows])
        psat = np.array([r["p_sat"] for r in rows])
        coef = gamma_sat_fit(rows)
        gsat = np.exp(np.polyval(coef, x))
        both = reg == "both"
        pred = np.where(both, psat * gsat, np.nan)
        for a_ in (ax, axp, axr):
            for k, col in SHADE.items():
                if col and (reg == k).any():
                    a_.axvspan(x[reg == k].min() - 0.015, x[reg == k].max() + 0.015, color=col, lw=0, zorder=0)
        ax.plot(x, rate, "-o", color=BLUE, lw=2, ms=4.5, label=r"computed $\Gamma$ (Liouvillian)", zorder=3)
        ax.plot(x[both], pred[both], "--s", color=ORANGE, lw=2, ms=6, mfc=SURFACE, mew=1.6,
                label=r"$P_{\rm sat}\,\Gamma_{\rm sat}$", zorder=4)
        xs = x[x >= x[both].min() - 0.05] if both.any() else x
        ax.plot(xs, np.exp(np.polyval(coef, xs)), ":", color=AQUA, lw=2,
                label=r"$\Gamma_{\rm sat}$: fit of the first 3 satellite-only points", zorder=2)
        axp.plot(x[both], psat[both], "-^", color=MUTED, lw=1.6, ms=5)
        axp.set_yscale("log")
        axp.set_ylabel(r"$P_{\rm sat} = P(n > n_{\rm saddle})$", color=INK)
        ax.set_yscale("log")
        ax.set_ylabel("bit-flip rate (1/ns)", color=INK)
        p0 = m.params(rows[0]["alpha_sq"], eps)
        ax.set_title(rf"$\epsilon_p$ = {eps:g} ($g/2\pi$ = {p0['g'] / (2 * np.pi) * 1e3:.1f} MHz), eliminated model + $D_a$",
                     loc="left", color=INK, fontsize=11)
        ylo, yhi = ax.get_ylim()
        for k, lab in (("cat", "cat only"), ("both", "cat + satellite"), ("sat", "satellite only")):
            if (reg == k).any():
                ax.text(x[reg == k].mean(), yhi / 1.6, lab, ha="center", va="top", color=MUTED, fontsize=9)
        axr.plot(x[both], rate[both] / pred[both], "-o", color=ORANGE, lw=2, ms=5)
        axr.axhline(1, color=MUTED, lw=1, ls="--")
        axr.set_yscale("log")
        axr.set_ylim(0.1, 10)
        axr.set_ylabel(r"$\Gamma \,/\, (P_{\rm sat}\Gamma_{\rm sat})$", color=INK)
        axr.set_xlabel(r"cat size $|\alpha|^2$", color=INK)
        for a_ in (ax, axp, axr):
            a_.set_facecolor(SURFACE)
            a_.grid(True, lw=0.5, color=GRID_C)
            a_.set_axisbelow(True)
            for side in ("top", "right"):
                a_.spines[side].set_visible(False)
            a_.tick_params(colors=MUTED, labelcolor=INK)
        if j == 0:
            ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(OUT.with_suffix(".png"), dpi=150, facecolor=SURFACE)
    print(f"wrote {OUT.with_suffix('.png')}")


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1]]()
