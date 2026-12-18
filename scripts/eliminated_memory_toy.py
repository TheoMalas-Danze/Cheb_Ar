"""Minimal toy models for the optimal cat size: which ingredients of the eliminated memory model give a rate minimum,
and do they need a satellite?

The eliminated model (eliminated_memory_rates.py) is cut into switchable ingredients:
    jump    L = sqrt(kappa_b) c S,  c = (Delta_b + i kappa_b / 2)^-1,  S = g a^2 + eps_d / 2
    Delta_b = det * a_coef n + Kb * K_b n_b          (buffer detuning by the cat; buffer self-Kerr)
    H       = Ha * (-chi phi_a^4 n^2) + Hx * chi phi_a^2 phi_b^2 {n, n_b} + Hb * 3 chi phi_b^4 n_b^2 + Da * D_a n
    + kappa_1 D[a] always. Each switch is 0 or 1; all = 1 is the eliminated model + D_a.
Quantum: bit-flip rate (parity-odd block, SFS ordering, N = 80). Classical: the mean-field drift of the same (H, L),
    alpha_dot = -i dH/dalpha* + (L* dL/dalpha* - L dL*/dalpha*) / 2   (alpha, alpha* independent),
its fixed points (cats, saddles, satellites) and the cat's slowest relaxation rate lambda_slow.

Usage: python scripts/eliminated_memory_toy.py check            (generic drift vs eliminated_memory_upturn.drift)
       python scripts/eliminated_memory_toy.py run [VARIANT ...] (writes results/eliminated_memory_toy.pkl, merges)
       python scripts/eliminated_memory_toy.py plot             (writes results/eliminated_memory_toy.png)
"""

import multiprocessing as mp
import pathlib
import pickle
import sys

import numpy as np
import scipy.optimize as so

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eliminated_memory_rates as m  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "eliminated_memory_toy"
N = 80
PA, PB = m.PHI_A, m.PHI_B

KEYS = ("det", "Kb", "Ha", "Hx", "Hb", "Da")
VARIANTS = {  # name: switches on
    "plain": (),  # standard two-photon cat + kappa_1: no softening expected
    "det": ("det",),  # detuned two-photon jump only, H = 0
    "Ha": ("Ha",),  # two-photon cat + memory Kerr, no buffer detuning
    "det+Hx": ("det", "Hx"),  # cross-Kerr pieces only (detuning + its memory-buffer Hamiltonian)
    "det+Ha": ("det", "Ha"),  # detuned jump + memory Kerr
    "det+Hx+Ha": ("det", "Hx", "Ha"),
    "det+Ha+Da": ("det", "Ha", "Da"),  # minimal model + the second-order memory shift D_a
    "full-Da": ("det", "Kb", "Ha", "Hx", "Hb"),
    "full": KEYS,  # eliminated model + D_a (reference)
}
EPS = (0.5, 0.7, 0.9, 1.1)
ALPHAS = np.arange(2.0, 12.01, 0.5)


def toy_params(alpha_sq, eps, on):
    p = m.params(alpha_sq, eps, D_a_on=True)
    sw = {k: float(k in on) for k in KEYS}
    p.update(sw=sw, a_coef=sw["det"] * p["a_coef"], K_b=sw["Kb"] * p["K_b"], D_a=sw["Da"] * p["D_a"], D_b=0.0)
    return p


# --- quantum -----------------------------------------------------------------------------------------------------------
def toy_ops(p, N, pad=30, tol=1e-13, max_iter=2000):
    M = N + pad
    a = m.destroy(M)
    n = a.conj().T @ a
    S = p["g"] * a @ a + p["eps_d"] / 2 * np.eye(M)
    kb, Kb, chi, sw = p["kappa_b"], p["K_b"], p["chi"], p["sw"]
    d0 = p["a_coef"] * n

    def nb_of(D):
        return S.conj().T @ m.herm_fn(D, lambda w: 1 / (w**2 + kb**2 / 4)) @ S

    Delta = d0
    if Kb != 0:
        for w in (0.5, 0.25, 0.1):
            D = Delta
            for _ in range(max_iter):
                new = d0 + Kb * nb_of(D)
                res = np.linalg.norm(new - D) / max(np.linalg.norm(new), 1e-300)
                if res < tol or not np.isfinite(res):
                    break
                D = (1 - w) * D + w * new
            if res < tol:
                Delta = new
                break
        else:
            raise RuntimeError(f"Delta_b fixed point not converged: res {res:.2e}")
    nb = nb_of(Delta)
    c = m.herm_fn(Delta, lambda w: 1 / (w + 1j * kb / 2))
    L = np.sqrt(kb) * c @ S
    H = (sw["Ha"] * (-chi * PA**4 * n @ n) + sw["Hx"] * chi * PA**2 * PB**2 * (n @ nb + nb @ n)
         + sw["Hb"] * 3 * chi * PB**4 * nb @ nb + p["D_a"] * n)
    H = (H + H.conj().T) / 2
    return H[:N, :N], L[:N, :N], a[:N, :N]


def rate(p):
    H, L, a = toy_ops(p, N)
    lam = m.slowest(m.odd_liouvillian(H, [L, np.sqrt(p["kappa_1"]) * a]))
    return -lam[0].real


# --- classical ---------------------------------------------------------------------------------------------------------
def _delta(p, n, s, D_guess):
    """Delta_b(n, s) from Delta = d0 + K_b s / (Delta^2 + kb^2/4), analytic in s (Newton from the real root)."""
    d0, kb, Kb = p["a_coef"] * n, p["kappa_b"], p["K_b"]
    if Kb == 0:
        return d0
    D = D_guess
    for _ in range(60):
        f = (D - d0) * (D**2 + kb**2 / 4) - Kb * s
        df = (D**2 + kb**2 / 4) + 2 * D * (D - d0)
        step = f / df
        D = D - step
        if abs(step) < 1e-15 * (1 + abs(D)):
            break
    return D


def _real_delta(p, n, s):
    d0, kb, Kb = p["a_coef"] * n, p["kappa_b"], p["K_b"]
    if Kb == 0:
        return d0
    r = np.roots([1, -d0, kb**2 / 4, -d0 * kb**2 / 4 - Kb * s])
    return r[np.abs(r.imag) < 1e-7 * (1 + np.abs(r.real))].real.max()


def _symbols(p, z, zc, D0):
    """(H, L, Lc) as functions of independent z, zc (Lc = L* on the real section)."""
    g, kb, chi, sw = p["g"], p["kappa_b"], p["chi"], p["sw"]
    n = z * zc
    S, Sc = g * z**2 + p["eps_d"] / 2, g * zc**2 + p["eps_d"] / 2
    s = S * Sc
    D = _delta(p, n, s, D0)
    F = D**2 + kb**2 / 4
    nb = s / F
    H = (sw["Ha"] * (-chi * PA**4 * n**2) + sw["Hx"] * 2 * chi * PA**2 * PB**2 * n * nb
         + sw["Hb"] * 3 * chi * PB**4 * nb**2 + p["D_a"] * n)
    L = np.sqrt(kb) * S / (D + 1j * kb / 2)
    Lc = np.sqrt(kb) * Sc / (D - 1j * kb / 2)
    return H, L, Lc


def drift(p, al, h=1e-6):
    if not np.isfinite(al) or abs(al) > 40:
        return 1e6 * (1 + 1j)
    z, zc = al, np.conj(al)
    D0 = _real_delta(p, abs(al) ** 2, abs(p["g"] * al**2 + p["eps_d"] / 2) ** 2)
    H0, L0, Lc0 = _symbols(p, z, zc, D0)
    Hp, Lp, Lcp = _symbols(p, z, zc + h, D0)
    Hm, Lm, Lcm = _symbols(p, z, zc - h, D0)
    dH, dL, dLc = (Hp - Hm) / (2 * h), (Lp - Lm) / (2 * h), (Lcp - Lcm) / (2 * h)
    return -1j * dH + 0.5 * (Lc0 * dL - L0 * dLc)


def jac(p, al, h=1e-6):
    f = lambda v: np.array([drift(p, v[0] + 1j * v[1]).real, drift(p, v[0] + 1j * v[1]).imag])  # noqa: E731
    x = np.array([al.real, al.imag])
    return np.column_stack([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(2)])


def fixed_points(p, rmax=10.0, nr=24, nth=24):
    found = []
    for r in np.linspace(0.3, rmax, nr):
        for th in np.linspace(0, 2 * np.pi, nth, endpoint=False):
            fun = lambda v: [drift(p, v[0] + 1j * v[1]).real, drift(p, v[0] + 1j * v[1]).imag]  # noqa: E731
            sol = so.root(fun, [r * np.cos(th), r * np.sin(th)], method="hybr", tol=1e-12)
            if not sol.success:
                continue
            z = sol.x[0] + 1j * sol.x[1]
            if abs(drift(p, z)) > 1e-8 * max(1, abs(p["g"])) or abs(z) < 1e-5:
                continue
            if z.real < -1e-9 or (abs(z.real) <= 1e-9 and z.imag < 0):
                z = -z
            if all(abs(z - w) > 1e-4 for w in found):
                found.append(z)
    out = []
    for z in sorted(found, key=abs):
        ev = np.linalg.eigvals(jac(p, z))
        kind = "stable" if (ev.real < 0).all() else "saddle" if (ev.real > 0).sum() == 1 else "unstable"
        out.append(dict(z=z, n=abs(z) ** 2, kind=kind, ev=ev))
    return out


# --- driver ------------------------------------------------------------------------------------------------------------
def point(args):
    name, eps, A = args
    p = toy_params(A, eps, VARIANTS[name])
    fps = fixed_points(p)
    stab = [f for f in fps if f["kind"] == "stable"]
    cat = min(stab, key=lambda f: f["n"]) if stab else None
    return (name, eps, round(float(A), 3)), dict(
        rate=rate(p), n_stable=[f["n"] for f in stab], n_saddle=[f["n"] for f in fps if f["kind"] == "saddle"],
        n_cat=cat["n"] if cat else np.nan, slow_cat=-max(cat["ev"].real) if cat else np.nan, fixed_points=fps)


def check():
    import eliminated_memory_upturn as u

    for A, e in ((4.0, 0.9), (6.8, 0.9), (9.0, 0.7), (5.0, 1.1)):
        p_full = toy_params(A, e, KEYS)
        p_ref = m.params(A, e, D_a_on=True)
        for al in (1.0 + 0.5j, -2.0 + 2.3j, 3.1 - 1.7j):
            a, b = drift(p_full, al), u.drift(p_ref, al)
            print(f"({A}, {e}) alpha {al}: generic {a:.6e}  upturn.drift {b:.6e}  rel {abs(a - b) / abs(b):.1e}")


def run(names):
    try:
        with open(OUT.with_suffix(".pkl"), "rb") as f:
            res = pickle.load(f)
    except FileNotFoundError:
        res = {}
    jobs = [(nm, e, A) for nm in names for e in EPS for A in ALPHAS if (nm, e, round(float(A), 3)) not in res]
    print(f"{len(jobs)} points to compute ({len(res)} already in {OUT.with_suffix('.pkl').name})", flush=True)
    with mp.Pool(4) as pool:
        for k, r in pool.imap_unordered(point, jobs):
            res[k] = r
            kinds = "".join(f["kind"][1] for f in r["fixed_points"])
            print(f"{k[0]:10s} eps {k[1]} a2 {k[2]:5.2f} rate {r['rate']:.3e}  cat n {r['n_cat']:.2f} "
                  f"slow {r['slow_cat']:.3g}  #stable {len(r['n_stable'])} #saddle {len(r['n_saddle'])} [{kinds}]",
                  flush=True)
            with open(OUT.with_suffix(".pkl"), "wb") as f:
                pickle.dump(res, f)


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURFACE, INK, MUTED, GRID_C = "#fcfcfb", "#1f2328", "#6b7280", "#e5e7eb"
    COLS = ["#2a78d6", "#eb6834", "#8b5cf6", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#1f2328"]
    with open(OUT.with_suffix(".pkl"), "rb") as f:
        res = pickle.load(f)
    names = [nm for nm in VARIANTS if any(k[0] == nm for k in res)]
    fig, axes = plt.subplots(2, len(EPS), figsize=(4.4 * len(EPS), 8), facecolor=SURFACE, constrained_layout=True,
                             sharex=True)
    for j, e in enumerate(EPS):
        ax, ax2 = axes[0, j], axes[1, j]
        for nm, col in zip(names, COLS):
            ks = sorted(k for k in res if k[0] == nm and k[1] == e)
            if not ks:
                continue
            x = np.array([k[2] for k in ks])
            r = np.array([res[k]["rate"] for k in ks])
            sat = np.array([len(res[k]["n_stable"]) > 1 for k in ks])
            ln = ax.plot(x, r, "-", color=col, lw=1.8, label=nm)[0]
            ax.plot(x[sat], r[sat], "o", color=col, ms=6, mfc="none", mew=1.5)  # satellite present
            i = np.argmin(r)
            if 0 < i < len(r) - 1:
                ax.plot(x[i], r[i], "v", color=col, ms=7)
            ln2 = np.array([res[k]["slow_cat"] * res[k]["n_cat"] for k in ks])
            ax2.plot(x, ln2, "-", color=col, lw=1.8)
            ax2.plot(x[sat], ln2[sat], "o", color=col, ms=6, mfc="none", mew=1.5)
        ax.set_yscale("log")
        ax.set_title(rf"$\epsilon_p$ = {e:g} ($g/2\pi$ = {m.params(2, e)['g'] / (2 * np.pi) * 1e3:.1f} MHz)",
                     loc="left", color=INK, fontsize=11)
        ax2.set_xlabel(r"cat size $|\alpha|^2$", color=INK)
        if j == 0:
            ax.set_ylabel("bit-flip rate (1/ns)", color=INK)
            ax2.set_ylabel(r"$\lambda_{\rm slow}\, n_{\rm cat}$ (1/ns), classical cat", color=INK)
            ax.legend(frameon=False, fontsize=8.5, title="ingredients", title_fontsize=9)
        for a_ in (ax, ax2):
            a_.set_facecolor(SURFACE)
            a_.grid(True, lw=0.5, color=GRID_C)
            a_.set_axisbelow(True)
            for side in ("top", "right"):
                a_.spines[side].set_visible(False)
            a_.tick_params(colors=MUTED, labelcolor=INK)
    fig.suptitle("Toy models from the eliminated memory model: rate (top; v = minimum, o = satellite present) and "
                 "classical barrier proxy (bottom)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.savefig(OUT.with_suffix(".png"), dpi=140, facecolor=SURFACE)
    print(f"wrote {OUT.with_suffix('.png')}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check()
    elif cmd == "run":
        run(sys.argv[2:] or list(VARIANTS))
    else:
        plot()
