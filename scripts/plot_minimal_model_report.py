"""Figures of reports/minimal_model_bit_flip.md (written to reports/minimal_model_bit_flip/).

Minimal model = toy variant "det+Ha" of eliminated_memory_toy.py (detuned two-photon jump + memory Kerr + kappa_1).
Inputs: results/eliminated_memory_toy.pkl, results/eliminated_memory_toy_geometry.pkl,
        results/eliminated_memory_toy_noise.pkl, results/eliminated_memory_vs_ats_Da.pkl (+ the ATS sweep pickles).
Computes (and caches) the minimal-model rate on the ATS grid: results/eliminated_memory_toy_ats_grid.pkl.

Usage: python scripts/plot_minimal_model_report.py [portraits] [scales] [ratelaw] [quantum] [compare]   (default: all)
"""

import pathlib
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eliminated_memory_rates as m  # noqa: E402
import eliminated_memory_toy as t  # noqa: E402
import eliminated_memory_toy_basins as tb  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
FIG = REPO / "reports" / "minimal_model_bit_flip"
RES = REPO / "results"
SURFACE, INK, MUTED, GRID_C = "#fcfcfb", "#1f2328", "#6b7280", "#e5e7eb"
VCOL = {"plain": "#6b7280", "det": "#008300", "Ha": "#2a78d6", "det+Ha": "#eb6834", "full": "#1f2328"}
VLAB = {"plain": "plain two-photon cat", "det": "detuned jump only", "Ha": "Kerr only",
        "det+Ha": "minimal: detuned jump + Kerr", "full": "eliminated model + $D_a$"}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, lw=0.5, color=GRID_C)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def load(name):
    with open(RES / name, "rb") as f:
        return pickle.load(f)


def nstar(eps):
    p = t.toy_params(5.0, eps, t.VARIANTS["det+Ha"])
    return p["kappa_b"] / (2 * p["a_coef"])


# --- 0. mechanism cartoon (real separatrices and cat covariances, minimal model) -----------------------------------------
def cartoon(eps=0.9, alphas=(4.0, 5.5, 8.0)):
    from matplotlib.patches import Ellipse, FancyArrowPatch

    Q = load("eliminated_memory_toy_noise.pkl")
    fig, axes = plt.subplots(1, len(alphas), figsize=(5.2 * len(alphas), 5.4), facecolor=SURFACE,
                             constrained_layout=True)
    stage = ("small cat: $d$ grows with the cat,\nso does the protection",
             "optimum: $d$ is largest",
             "large cat: the spiral arm closes in,\nthe cat is wider: protection lost")
    for ax, A, st in zip(axes, alphas, stage):
        r = Q[("det+Ha", eps, A)]
        p = t.toy_params(A, eps, t.VARIANTS["det+Ha"])
        z, w = r["z"], r["w"]
        lim = 4.3
        for b in tb.separatrix(p, 2 * lim):
            ax.plot(b.real, b.imag, "-", color="#eb6834", lw=2.5)
        for sg, col in ((1, "#2a78d6"), (-1, "#b91c1c")):
            C = r["cov"]
            ev, V = np.linalg.eigh(C)
            ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
            for k, alpha_ in ((3.0, 0.12), (2.0, 0.22), (1.0, 0.45)):  # 1, 2, 3 sigma
                ax.add_patch(Ellipse((sg * z.real, sg * z.imag), 2 * k * np.sqrt(ev[1]), 2 * k * np.sqrt(ev[0]),
                                     angle=ang, color=col, alpha=alpha_, lw=0))
            ax.plot(sg * z.real, sg * z.imag, "o", color=col, ms=5)
        ax.annotate("", xy=(w.real, w.imag), xytext=(z.real, z.imag),
                    arrowprops=dict(arrowstyle="<->", color="#7c3aed", lw=2.2))
        # sense of rotation of the flow, read off the drift just outside the + cat (counter-clockwise if > 0)
        sense = np.sign((np.conj(z) * tb.drift_vec(p, np.array([1.35 * z]))[0]).imag)
        th0 = np.angle(z)
        th = th0 + sense * np.linspace(-0.6, 0.6, 30)
        arc = 1.35 * abs(z) * np.exp(1j * th)
        ax.plot(arc.real[:-1], arc.imag[:-1], color=MUTED, lw=1.6)
        ax.add_patch(FancyArrowPatch((arc.real[-3], arc.imag[-3]), (arc.real[-1], arc.imag[-1]), arrowstyle="-|>",
                                     mutation_scale=14, color=MUTED, lw=1.6))
        ax.plot(0, 0, "x", color="k", ms=8, mew=2)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID_C)
        ax.set_facecolor(SURFACE)
        ax.set_title(f"$|\\alpha|^2$ = {A:g}: $d$ = {r['d']:.2f}, $\\sigma_u^2$ = {r['var_u']:.3f}, "
                     f"$\\Gamma$ = {r['rate']:.1e} /ns\n{st}", loc="left", color=INK, fontsize=11)
    fig.suptitle(f"Minimal model, $\\epsilon_p$ = {eps:g}: cat states (1, 2, 3 $\\sigma$ ellipses of $\\rho_\\pm$), "
                 "separatrix (orange), distance $d$ (purple), sense of rotation of the flow (grey)",
                 color=INK, x=0.01, ha="left", fontsize=11)
    fig.savefig(FIG / "mechanism_cartoon.png", dpi=130, facecolor=SURFACE)
    print("wrote mechanism_cartoon.png")


# --- 1. phase portraits -------------------------------------------------------------------------------------------------
def portraits(eps=0.9, alphas=(4.0, 9.0)):
    res = load("eliminated_memory_toy.pkl")
    names = ["plain", "det", "Ha", "det+Ha"]
    fig, axes = plt.subplots(len(alphas), len(names), figsize=(3.9 * len(names), 4.1 * len(alphas)),
                             facecolor=SURFACE, constrained_layout=True)
    for i, A in enumerate(alphas):
        for j, nm in enumerate(names):
            ax = axes[i, j]
            p = t.toy_params(A, eps, t.VARIANTS[nm])
            q = res[(nm, eps, A)]
            z = tb.cat_of(q["fixed_points"])["z"]
            s = abs(z)
            lim = 1.9
            xs = np.linspace(-lim, lim, 121)
            X, Y = np.meshgrid(xs, xs)
            F = tb.drift_vec(p, s * (X + 1j * Y))
            sp = np.abs(F)
            ax.streamplot(X, Y, F.real, F.imag, color=np.log10(sp + 1e-6), cmap="Greys", density=1.1, linewidth=0.7,
                          arrowsize=0.8)
            sep = tb.separatrix(p, 2.0 * lim * s)
            for b in sep:
                ax.plot(b.real / s, b.imag / s, "--", color=VCOL["det+Ha"] if nm == "det+Ha" else "#b45309", lw=2)
            pts = np.concatenate(sep)
            w = pts[np.argmin(np.abs(pts - z))]
            ax.plot([z.real / s, w.real / s], [z.imag / s, w.imag / s], "-", color="#7c3aed", lw=2.2)
            for sg in (1, -1):
                ax.plot(sg * z.real / s, sg * z.imag / s, "o", color="k", mfc="w", ms=8, mew=1.5, zorder=5)
            ax.plot(0, 0, "x", color="k", ms=7, mew=1.5)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_title(f"{VLAB[nm]}\n$|\\alpha|^2$ = {A:g}:  $\\Gamma$ = {q['rate']:.1e} /ns,  $d/|\\alpha_c|$ = {abs(w - z) / s:.2f}",
                         fontsize=10, color=INK, loc="left")
            if i == len(alphas) - 1:
                ax.set_xlabel(r"Re $\alpha$ / $|\alpha_{\rm cat}|$", color=INK)
            if j == 0:
                ax.set_ylabel(r"Im $\alpha$ / $|\alpha_{\rm cat}|$", color=INK)
            style(ax)
            ax.grid(False)
    fig.suptitle(f"Mean-field flow at $\\epsilon_p$ = {eps:g} (axes in units of the cat amplitude). Dashed: separatrix "
                 "between the two cat basins. Purple: shortest distance $d$ from the cat to it.", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.savefig(FIG / "phase_portraits.png", dpi=130, facecolor=SURFACE)
    print("wrote phase_portraits.png")


# --- 2. scales ------------------------------------------------------------------------------------------------------------
def valid(res_toy, k):
    """Origin is the only saddle (past this the separatrix tracer starts from the wrong point)."""
    return not any(f["kind"] == "saddle" for f in res_toy[k]["fixed_points"])


def scales(eps=0.9):
    G = load("eliminated_memory_toy_geometry.pkl")
    R = load("eliminated_memory_toy.pkl")
    p0 = t.toy_params(5.0, eps, ())
    k2, ns = p0["kappa_2"], nstar(eps)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor=SURFACE, constrained_layout=True)
    for nm in ("plain", "det", "Ha", "det+Ha"):
        ks = [k for k in sorted(G) if k[0] == nm and k[1] == eps and valid(R, k)]
        n = np.array([abs(G[k]["z"]) ** 2 for k in ks])
        ev = np.array([G[k]["ev"][np.argmax(G[k]["ev"].real)] for k in ks])
        dz = np.array([G[k]["d"] / abs(G[k]["z"]) for k in ks])
        kw = dict(color=VCOL[nm], lw=2, marker="o", ms=3.5, label=VLAB[nm])
        axes[0].plot(n, -ev.real, **kw)
        axes[1].plot(n, np.abs(ev.imag), **kw)
        axes[2].plot(n, dz, **kw)
    nn = np.linspace(0, 12, 200)
    axes[0].plot(nn, 2 * k2 * nn, ":", color=MUTED, lw=1.5, label=r"$2\kappa_2 n$")
    axes[0].plot(nn, 2 * k2 * nn / (1 + (nn / ns) ** 2), "--", color=MUTED, lw=1.5,
                 label=r"$2\kappa_2 n / (1 + (n/n^*)^2)$")
    K = p0["chi"] * m.PHI_A**4
    axes[1].plot(nn, 4 * K * nn, ":", color=MUTED, lw=1.5, label=r"$4Kn$")
    axes[0].set_ylabel(r"confinement: $-$Re $\lambda$ at the cat (1/ns)", color=INK)
    axes[1].set_ylabel(r"rotation: $|$Im $\lambda|$ at the cat (1/ns)", color=INK)
    axes[2].set_ylabel(r"$d\,/\,|\alpha_{\rm cat}|$ (distance to separatrix)", color=INK)
    for ax, ttl in zip(axes, ("(a) restoring rate", "(b) rotation of the flow", "(c) how far the separatrix is")):
        ax.set_xlabel(r"cat photon number $n = |\alpha_{\rm cat}|^2$", color=INK)
        ax.set_title(ttl, loc="left", color=INK)
        style(ax)
    axes[0].set_ylim(0, 6)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.suptitle(f"Linearised flow at the cat, $\\epsilon_p$ = {eps:g} ($\\kappa_2$ = {k2:.3f} /ns, $n^*$ = "
                 f"$\\kappa_b/2a$ = {ns:.1f}, $K$ = {K:.4f} /ns)", color=INK, x=0.01, ha="left")
    fig.savefig(FIG / "scales.png", dpi=130, facecolor=SURFACE)
    print("wrote scales.png")


# --- 3. rate law ------------------------------------------------------------------------------------------------------------
def ratelaw():
    Q = load("eliminated_memory_toy_noise.pkl")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), facecolor=SURFACE, constrained_layout=True)
    marks = {0.7: "s", 0.9: "o", 1.1: "^"}
    for k in sorted(Q):
        nm, e, A = k
        r = Q[k]
        # rho_+ ill-defined when the bit flip is not slow compared with the rest of the spectrum
        if not r["origin_saddle"] or r["min_eig_rho"] < -1e-2 or abs(r["mean_a"] - r["z"]) > 0.2:
            continue
        p = r["p"]
        K = p["chi"] * m.PHI_A**4
        n = abs(r["z"]) ** 2
        k2eff = p["kappa_2"] / (1 + (p["a_coef"] * n / (p["kappa_b"] / 2)) ** 2)
        noise = (K**2 + p["kappa_1"] ** 2) / k2eff if nm != "plain" else p["kappa_1"] ** 2 / p["kappa_2"]
        kw = dict(color=VCOL[nm], marker=marks.get(e, "o"), ms=5, ls="none", mfc="none" if nm == "Ha" else VCOL[nm])
        axes[0].plot(r["d"] ** 2, r["rate"], **kw)
        axes[1].plot(n, r["var_u"], **kw)
        axes[2].plot(n, r["rate"] / noise * np.exp(r["d"] ** 2 / (2 * r["var_u"])), **kw)
    axes[0].set_xlabel(r"$d^2$ (distance cat $\to$ separatrix, squared)", color=INK)
    axes[0].set_ylabel(r"$\Gamma$ (1/ns)", color=INK)
    axes[0].set_yscale("log")
    axes[1].axhline(0.25, color=MUTED, ls=":", lw=1.5)
    axes[1].text(10.4, 0.2505, "coherent state: 1/4", color=MUTED, fontsize=9, va="bottom", ha="right")
    axes[1].set_xlabel(r"cat photon number $n$", color=INK)
    axes[1].set_ylabel(r"$\sigma_u^2$: variance of the cat state towards the separatrix", color=INK)
    axes[2].set_yscale("log")
    axes[2].set_xlabel(r"cat photon number $n$", color=INK)
    axes[2].set_ylabel(r"$C = \Gamma \,/\, [(V^2/\kappa_{2,\rm eff})\, e^{-d^2/2\sigma_u^2}]$", color=INK)
    for ax, ttl in zip(axes, ("(a) rate vs distance", "(b) width of the cat", "(c) what the Gaussian-tail law misses")):
        ax.set_title(ttl, loc="left", color=INK)
        style(ax)
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=VCOL[nm], marker="o", ls="none", label=VLAB[nm], mfc="none" if nm == "Ha" else VCOL[nm])
         for nm in ("plain", "Ha", "det+Ha")]
    h += [Line2D([], [], color=MUTED, marker=mk, ls="none", label=f"$\\epsilon_p$ = {e:g}") for e, mk in marks.items()]
    axes[0].legend(handles=h, frameon=False, fontsize=8.5)
    fig.savefig(FIG / "rate_law.png", dpi=130, facecolor=SURFACE)
    print("wrote rate_law.png")


# --- 4. quantum check -------------------------------------------------------------------------------------------------------
def quantum(eps=0.9, alphas=(5.0, 9.0), N=80):
    import eliminated_memory_stepping_stone as ss
    import eliminated_memory_upturn as u

    fig, axes = plt.subplots(2, len(alphas), figsize=(4.8 * len(alphas), 9), facecolor=SURFACE, constrained_layout=True)
    for j, A in enumerate(alphas):
        p = t.toy_params(A, eps, t.VARIANTS["det+Ha"])
        H, L, a = t.toy_ops(p, N)
        jumps = [L, np.sqrt(p["kappa_1"]) * a]
        Lo, bo, oo = u.parity_liouvillian(H, jumps, odd=True)
        lam, V, W = u.slow_modes(Lo, k=2, want_vectors=True)
        Lop = u.unvec(W[:, 0], bo, oo, N).conj().T
        Lop = Lop + Lop.conj().T
        rho = ss.steady_state(H, jumps)
        z = tb.cat_of(t.fixed_points(p))["z"]
        lim = 2.0 * abs(z) + 1
        xs = np.linspace(-lim, lim, 161)
        QL = u.husimi(Lop, xs, xs).real
        QL /= u.husimi(Lop, np.array([z.real]), np.array([z.imag]))[0, 0].real
        Qs = u.husimi(rho, xs, xs).real / np.pi
        sep = tb.separatrix(p, 1.6 * lim)
        for row, (Qm, kw, ttl) in enumerate([
                (QL, dict(cmap="RdBu_r", vmin=-1.1, vmax=1.1), "committor (left bit-flip mode)"),
                (np.log10(np.clip(Qs, 1e-12, None)), dict(cmap="magma", vmin=-10, vmax=np.log10(Qs.max())),
                 r"steady state, $\log_{10} Q$")]):
            ax = axes[row, j]
            im = ax.pcolormesh(xs, xs, Qm, shading="auto", **kw)
            for b in sep:
                ax.plot(b.real, b.imag, "--", color="w" if row else "k", lw=1.4)
            for sg in (1, -1):
                ax.plot(sg * z.real, sg * z.imag, "o", color="k", mfc="w", ms=7)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_title(f"$|\\alpha|^2$ = {A:g} ($\\Gamma$ = {-lam[0].real:.1e} /ns): {ttl}", fontsize=10, loc="left",
                         color=INK)
            fig.colorbar(im, ax=ax, shrink=0.8)
            ax.tick_params(colors=MUTED, labelcolor=INK)
    fig.suptitle(f"Minimal model, $\\epsilon_p$ = {eps:g}, quantum (N = {N}). Dashed: classical separatrix.",
                 color=INK, x=0.01, ha="left")
    fig.savefig(FIG / "quantum_check.png", dpi=130, facecolor=SURFACE)
    print("wrote quantum_check.png")


# --- 5. minimal vs full ------------------------------------------------------------------------------------------------------
def minimal_on_ats_grid(variant="det+Ha"):
    path = RES / f"eliminated_memory_toy_ats_grid{'' if variant == 'det+Ha' else '_' + variant.replace('+', '_')}.pkl"
    try:
        with open(path, "rb") as f:
            out = pickle.load(f)
    except FileNotFoundError:
        out = {}
    D = load("eliminated_memory_vs_ats_Da.pkl")
    toy = load("eliminated_memory_toy.pkl")
    for k in sorted(D):
        if k in out:
            continue
        tk = (variant, k[1], k[0])
        out[k] = toy[tk]["rate"] if tk in toy else t.rate(t.toy_params(k[0], k[1], t.VARIANTS[variant]))
        print(f"{variant} ({k[0]}, {k[1]}): {out[k]:.3e}", flush=True)
        with open(path, "wb") as f:
            pickle.dump(out, f)
    return out


def compare():
    D = load("eliminated_memory_vs_ats_Da.pkl")
    Mn = minimal_on_ats_grid()
    MnD = minimal_on_ats_grid("det+Ha+Da")
    eps = sorted({k[1] for k in D})
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), facecolor=SURFACE, constrained_layout=True)
    for ax, e in zip(axes.flat, eps):
        ks = sorted(k for k in D if k[1] == e)
        x = np.array([k[0] for k in ks])
        ats = np.array([D[k]["ats"]["rate"] for k in ks])
        el = np.array([D[k]["SFS"] for k in ks])
        mn = np.array([Mn[k] for k in ks])
        ax.plot(x, ats, "-o", color=INK, lw=2, ms=4, label="full Floquet ATS")
        ax.plot(x, el, "--s", color="#2a78d6", lw=1.8, ms=4, mfc=SURFACE, label="eliminated model + $D_a$")
        ax.plot(x, mn, "-^", color="#eb6834", lw=1.8, ms=5, label="minimal model")
        ax.plot(x, [MnD[k] for k in ks], ":v", color="#b45309", lw=1.6, ms=4, label="minimal model + $D_a$")
        g = D[ks[0]]["params"]["g"] / (2 * np.pi) * 1e3
        ax.set_yscale("log")
        ax.set_title(f"$\\epsilon_p$ = {e:g}  ($g/2\\pi$ = {g:.1f} MHz)", loc="left", color=INK, fontsize=11)
        ax.set_xlabel(r"cat size $|\alpha|^2$", color=INK)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("bit-flip rate (1/ns)", color=INK)
    ax = axes.flat[-1]
    for e, col in zip(eps, ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]):
        ks = sorted(k for k in D if k[1] == e)
        x = np.array([k[0] for k in ks])
        ax.plot(x, [Mn[k] / D[k]["SFS"] for k in ks], "-", color=col, lw=2, label=f"$\\epsilon_p$ {e:g}")
        ax.plot(x, [Mn[k] / D[k]["ats"]["rate"] for k in ks], ":", color=col, lw=2)
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel(r"cat size $|\alpha|^2$", color=INK)
    ax.set_title("minimal / eliminated (solid), minimal / ATS (dotted)", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    style(ax)
    axes.flat[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(FIG / "minimal_vs_full.png", dpi=130, facecolor=SURFACE)
    print("wrote minimal_vs_full.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["cartoon", "portraits", "scales", "ratelaw", "quantum", "compare"]
    for name in todo:
        globals()[name]()
