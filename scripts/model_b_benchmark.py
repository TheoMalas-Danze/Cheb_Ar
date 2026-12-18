"""Model B (energy-resolved two-photon jump) against the minimal / eliminated models and the full Floquet ATS.

Notation: n_a = a^dag a, N_a = phi_a^2 n_a, S = g2 a^2 + eps_d/2, alpha_0^2 = -eps_d / (2 g2), kappa_2 = 4 g2^2 / kappa_b,
r^2 = phi_b^2 / phi_a^2. The jump is built in the Fock basis, each process dressed by the buffer response at its own
energy cost (-chi M^2, M = phi_a^2 n_a + phi_b^2 n_b, one buffer photon created):
    J |n> = sqrt(n (n-1)) l(Delta_A(n)) |n-2> - alpha_0^2 l(Delta_D(n)) |n>,
    l(Delta) = (1 + 2 i Delta / kappa_b)^-1,  Delta_j(n) = -chi delta_j (2 phi_a^2 n + delta_j),
    delta_A = phi_b^2 - 2 phi_a^2 (a^2 b^dag),  delta_D = phi_b^2 (drive),
and J_0 = a^2 - alpha_0^2.
    B-Redfield: L rho = i chi [N_a^2, rho] + kappa_2/2 (J rho J_0^dag + J_0 rho J^dag - J_0^dag J rho - rho J^dag J_0)
    B-CP:       H = -chi N_a^2 + kappa_2/(4i) (J_0^dag J - J^dag J_0),  L = sqrt(kappa_2) J
Both + kappa_1 D[a] (kappa_1 = 0.005 kappa_2), as every model of buffer_detuning_compensation.py and the ATS grid.
Rate: -Re of the slowest eigenvalue of the parity-odd block (rho_eo + rho_oe), as eliminated_memory_rates.

The superoperator is built block-wise on the parity-odd sector (row-major vec, as odd_liouvillian); `check` compares
its spectrum with the full column-stacked superoperator, vec(A rho B) = (B^T (x) A) vec(rho), at small N, and the
chi -> 0 limit with the minimal model (both reduce to kappa_2 D[a^2 - alpha_0^2]).

Usage: python scripts/model_b_benchmark.py check
       python scripts/model_b_benchmark.py run [--procs 3]   (results/model_b_benchmark.pkl)
       python scripts/model_b_benchmark.py plot              (results/model_b_benchmark.png)
CPU only (numpy/scipy).
"""

import argparse
import multiprocessing as mp
import pathlib
import pickle
import sys
import time

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import buffer_detuning_compensation as bdc  # noqa: E402
import eliminated_memory_rates as m  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "model_b_benchmark"
N = 80
PA, PB = m.PHI_A, m.PHI_B
EPS = (0.7, 0.9, 1.1)
ALPHAS = np.arange(2.0, 12.01, 1.0)
B_MODELS = ("B-Redfield", "B-CP")
# diagnostic: B-CP with the conversion detuned by the full cross-Kerr, delta_A -> phi_b^2 (no memory Kerr in its
# energy cost, as the drive term and as Delta_b = a_c n of the minimal model)
B_FULL_XKERR = "B-CP, delta_A = phi_b^2"
# with the second-order RWA shifts D_a n_a + D_b n_b of the full ATS (ats._rwa_shifts, as eliminated + D_a + D_b):
# the minimal models get Delta_b = a_c n - D_b and H += D_a n; model B gets D_b on the drive term's energy cost,
# D_b - 2 D_a on the conversion's with delta_A as specified (memory energy counted, as its Kerr), D_b only with
# delta_A = phi_b^2 (buffer energy only, as the minimal model), and H += D_a n in both
SHIFTED = " + D_a + D_b"
SHIFT_MODELS = ("min" + SHIFTED, "minH" + SHIFTED, "B-CP" + SHIFTED, B_FULL_XKERR + SHIFTED)


# --- model B ----------------------------------------------------------------------------------------------------------
def b_ops(p, N=N, delta_A=PB**2 - 2 * PA**2, shift_A=0.0, shift_D=0.0):
    """(J, J_0, N_a, a) on N Fock states (J lowers or keeps n: exact on the truncated space, no padding needed)."""
    kb, chi, g = p["kappa_b"], p["chi"], p["g"]
    al0 = -p["eps_d"] / (2 * g)  # alpha_0^2

    def ell(D):
        return 1 / (1 + 2j * D / kb)

    def Delta(dj, n):
        return -chi * dj * (2 * PA**2 * n + dj)

    n = np.arange(N)
    J = np.diag(-al0 * ell(Delta(PB**2, n) + shift_D)).astype(complex)
    J[n[2:] - 2, n[2:]] += np.sqrt(n[2:] * (n[2:] - 1)) * ell(Delta(delta_A, n[2:]) + shift_A)
    a = m.destroy(N)
    J0 = a @ a - al0 * np.eye(N)
    Na = PA**2 * np.diag(n.astype(float))
    return J, J0, Na, a


def b_terms(p, kind, N=N):
    """The superoperator as a list of (coef, A, B), meaning coef * A rho B."""
    shifted = kind.endswith(SHIFTED)
    kind = kind.removesuffix(SHIFTED)
    D_a, D_b = (p["D_a"], p["D_b"]) if shifted else (0.0, 0.0)
    full = kind == B_FULL_XKERR
    J, J0, Na, a = b_ops(p, N, delta_A=PB**2 if full else PB**2 - 2 * PA**2,
                         shift_A=D_b if full else D_b - 2 * D_a, shift_D=D_b)
    I = np.eye(N)
    k2, k1, chi = 4 * p["g"] ** 2 / p["kappa_b"], p["kappa_1"], p["chi"]
    dag = lambda X: X.conj().T  # noqa: E731
    N2 = Na @ Na
    out = [(k1, a, dag(a)), (-k1 / 2, dag(a) @ a, I), (-k1 / 2, I, dag(a) @ a),
           (-1j * D_a, dag(a) @ a, I), (1j * D_a, I, dag(a) @ a)]
    if kind == "B-Redfield":
        out += [(1j * chi, N2, I), (-1j * chi, I, N2),
                (k2 / 2, J, dag(J0)), (k2 / 2, J0, dag(J)), (-k2 / 2, dag(J0) @ J, I), (-k2 / 2, I, dag(J) @ J0)]
    elif kind in ("B-CP", B_FULL_XKERR):
        H = -chi * N2 + k2 / 4j * (dag(J0) @ J - dag(J) @ J0)
        assert np.allclose(H, dag(H)), "B-CP Hamiltonian not Hermitian"
        out += [(-1j, H, I), (1j, I, H), (k2, J, dag(J)), (-k2 / 2, dag(J) @ J, I), (-k2 / 2, I, dag(J) @ J)]
    else:
        raise ValueError(kind)
    return out


def odd_superop(terms, N):
    """sum coef A rho B on the parity-odd sector (rho_eo + rho_oe), row-major vec (as m.odd_liouvillian)."""
    e, o = np.arange(0, N, 2), np.arange(1, N, 2)
    k = len(e) * len(o)
    Lv = np.zeros((2 * k, 2 * k), complex)
    blk = lambda A, r, c: A[np.ix_(r, c)]  # noqa: E731
    for c, A, B in terms:
        Lv[:k, :k] += c * np.kron(blk(A, e, e), blk(B, o, o).T)
        Lv[:k, k:] += c * np.kron(blk(A, e, o), blk(B, e, o).T)
        Lv[k:, :k] += c * np.kron(blk(A, o, e), blk(B, o, e).T)
        Lv[k:, k:] += c * np.kron(blk(A, o, o), blk(B, e, e).T)
    return Lv


def full_superop_colstack(terms, N):
    """The whole superoperator, column stacking: vec(A rho B) = (B^T (x) A) vec(rho) (for the check only)."""
    return sum(c * np.kron(B.T, A) for c, A, B in terms)


def rate_b(A, eps, kind, N=N):
    if kind.removesuffix(SHIFTED) in ("min", "minH"):
        p = m.params(A, eps, D_a_on=True, D_b_on=True)
        f = bdc.rate_min if kind.startswith("min" + SHIFTED) else bdc.rate_minH
        return f(A, eps, p["D_b"], D_a=p["D_a"])
    p = m.params(A, eps, D_a_on=kind.endswith(SHIFTED), D_b_on=kind.endswith(SHIFTED))
    lam = m.slowest(odd_superop(b_terms(p, kind, N), N))
    return -lam[0].real


# --- benchmark --------------------------------------------------------------------------------------------------------
def tasks():
    return [(kind, e, float(A)) for kind in B_MODELS + (B_FULL_XKERR,) + SHIFT_MODELS for e in EPS for A in ALPHAS]


def point(t):
    kind, e, A = t
    t0 = time.time()
    try:
        r = rate_b(A, e, kind)
    except Exception as exc:  # noqa: BLE001
        print(f"{t}: {exc!r}", flush=True)
        r = float("nan")
    return t, dict(rate=r, s=time.time() - t0)


def run(procs):
    pkl = OUT.with_suffix(".pkl")
    res = pickle.load(open(pkl, "rb")) if pkl.exists() else {}
    todo = [t for t in tasks() if t not in res]
    print(f"{len(todo)} points to run ({len(res)} saved)", flush=True)
    with mp.Pool(procs) as pool:
        for i, (t, r) in enumerate(pool.imap_unordered(point, todo), 1):
            res[t] = r
            print(f"[{i}/{len(todo)}] {t}: {r['rate']:.4e} ({r['s']:.0f} s)", flush=True)
            pickle.dump(res, open(pkl, "wb"))


def check():
    """Block vs full column-stacked superoperator (N = 12); chi -> 0 against the minimal model; N convergence."""
    for kind in B_MODELS:
        p = m.params(4.0, 1.1)
        Nc = 12
        terms = b_terms(p, kind, Nc)
        full = np.linalg.eigvals(full_superop_colstack(terms, Nc))
        i, j = np.divmod(np.arange(Nc * Nc), Nc)  # column stacking: index = row + Nc col -> (col, row) = divmod
        odd = (i + j) % 2 == 1
        Fo = full_superop_colstack(terms, Nc)[np.ix_(odd, odd)]
        from scipy.optimize import linear_sum_assignment

        ev_full_odd = np.linalg.eigvals(Fo)
        ev_blk = np.linalg.eigvals(odd_superop(terms, Nc))
        dist = np.abs(ev_full_odd[:, None] - ev_blk[None, :])
        r, c = linear_sum_assignment(dist)  # pair the two spectra one to one
        leak = np.abs(full_superop_colstack(terms, Nc)[np.ix_(~odd, odd)]).max()
        print(f"{kind}: N = {Nc}, odd-sector spectrum block vs column-stacked: max diff "
              f"{dist[r, c].max():.1e} (|lambda| up to {np.abs(full).max():.1f}); "
              f"odd -> even leak {leak:.1e}")
    for A, e in ((4.0, 0.9), (6.0, 1.1)):
        p0 = m.params(A, e, chi_scale=0.0)
        rb = [-m.slowest(odd_superop(b_terms(p0, k, 60), 60))[0].real for k in B_MODELS]
        c = m.herm_fn(np.zeros((90, 90)), lambda w: 1 / (w + 1j * p0["kappa_b"] / 2))
        a = m.destroy(90)
        S = p0["g"] * a @ a + p0["eps_d"] / 2 * np.eye(90)
        L = (np.sqrt(p0["kappa_b"]) * c @ S)[:60, :60]
        rmin = -m.slowest(m.odd_liouvillian(np.zeros((60, 60)), [L, np.sqrt(p0["kappa_1"]) * a[:60, :60]]))[0].real
        print(f"chi = 0, |alpha|^2 {A:g}, eps_p {e:g}: B-Redfield {rb[0]:.6e}, B-CP {rb[1]:.6e}, minimal {rmin:.6e}")
    for kind in B_MODELS:
        r = [rate_b(12.0, 1.1, kind, Nn) for Nn in (70, 80, 90)]
        print(f"{kind}, |alpha|^2 12, eps_p 1.1: N 70 / 80 / 90: " + " / ".join(f"{x:.6e}" for x in r))
    for kind in B_MODELS:  # stability of the Redfield form: the largest real part of the odd block
        ev = np.linalg.eigvals(odd_superop(b_terms(m.params(6.0, 1.1), kind, 50), 50))
        print(f"{kind}, |alpha|^2 6, eps_p 1.1, N 50: max Re(lambda) {ev.real.max():.3e}")


def plot():
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(REPO / "scripts"))
    from eliminated_memory_vs_ats import ats_rates

    res = pickle.load(open(OUT.with_suffix(".pkl"), "rb"))
    nd = bdc._load("ndep")
    ats = ats_rates()
    SURFACE, INK, MUTED, GRID_C = "#fcfcfb", "#1f2328", "#6b7280", "#e5e7eb"
    ATS = ("full ATS (Floquet, Krylov-Schur)", None, dict(color=MUTED, lw=3.5, alpha=0.45))
    series = [ATS,
              ("minimal", ("min", "f=0"), dict(color="#9ecae1", marker="o", ms=3)),
              ("minimal + ½{Δ_b, n_b}", ("minH", "f=0"), dict(color="#2171b5", marker="o", ms=3)),
              ("eliminated", "vs_ats:eliminated_memory_vs_ats", dict(color="#66c2a4", marker="s", ms=3)),
              ("B-Redfield", "B-Redfield", dict(color="#d55e00", marker="^", ms=4)),
              ("B-CP", "B-CP", dict(color="#cc79a7", marker="v", ms=4, ls="--")),
              ("B-CP, δ_A → φ_b² (conversion detuned by the full cross-Kerr)", B_FULL_XKERR,
               dict(color="#7b3294", marker="D", ms=3.5))]
    shifted = [ATS,
               ("minimal + D_a + D_b", "min" + SHIFTED, dict(color="#9ecae1", marker="o", ms=3)),
               ("minimal + ½{Δ_b, n_b} + D_a + D_b", "minH" + SHIFTED, dict(color="#2171b5", marker="o", ms=3)),
               ("eliminated + D_a + D_b", "vs_ats:eliminated_memory_vs_ats_Da_Db", dict(color="#006d2c", marker="s",
                                                                                      ms=3)),
               ("B-CP + D_a + D_b", "B-CP" + SHIFTED, dict(color="#cc79a7", marker="v", ms=4, ls="--")),
               ("B-CP, δ_A → φ_b², + D_a + D_b", B_FULL_XKERR + SHIFTED, dict(color="#7b3294", marker="D", ms=3.5))]
    fig, axes = plt.subplots(2, len(EPS), figsize=(5 * len(EPS), 8.2), facecolor=SURFACE, constrained_layout=True,
                             sharex=True)
    for e, ax, row in [(e, ax, row) for row, axr in zip((series, shifted), axes) for e, ax in zip(EPS, axr)]:
        for label, key, kw in row:
            if key is None:
                pts = sorted((A, v["rate"]) for (A, ee), v in ats.items() if abs(ee - e) < 1e-9 and v.get("rate"))
            elif isinstance(key, str) and key.startswith("vs_ats:"):
                g = pickle.load(open(REPO / "results" / f"{key[7:]}.pkl", "rb"))
                pts = sorted((A, v["SFS"]) for (A, ee), v in g.items() if abs(ee - e) < 1e-9 and np.isfinite(v["SFS"]))
            elif isinstance(key, tuple):
                pts = sorted((t[2], v["rate"]) for t, v in nd.items() if t[0] == key[0] and t[1] == e and t[3] == key[1])
            else:
                pts = sorted((t[2], v["rate"]) for t, v in res.items() if t[0] == key and t[1] == e)
            if pts and key == "B-Redfield":  # negative from |alpha|^2 4: a growing parity-odd mode (not CP)
                x, y = np.array(pts).T
                ax.semilogy(x, np.abs(y), label=label + " (|rate|; hollow: rate < 0)", **{**kw, "ls": ":"})
                ax.scatter(x[y < 0], np.abs(y[y < 0]), facecolor=SURFACE, edgecolor=kw["color"], zorder=3, s=22)
            elif pts:
                ax.semilogy(*zip(*pts), label=label, **kw)
        ax.set_title(f"ε_p = {e:g}" + (", with D_a and D_b" if row is shifted else ", without the RWA shifts"),
                     loc="left", color=INK, fontsize=10)
        ax.set_facecolor(SURFACE)
        ax.grid(True, lw=0.5, color=GRID_C)
    for axr in axes:
        axr[0].set_ylabel("bit-flip rate (1/ns)")
        axr[0].legend(frameon=False, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("|α|²")
    fig.suptitle("Model B (energy-resolved jump) vs the reduced models and the full ATS, δ_b = 0", x=0.01, ha="left",
                 color=INK)
    fig.savefig(OUT.with_suffix(".png"), dpi=130, facecolor=SURFACE)
    print(f"wrote {OUT.with_suffix('.png')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "plot"))
    ap.add_argument("--procs", type=int, default=3)
    args = ap.parse_args()
    {"check": check, "run": lambda: run(args.procs), "plot": plot}[args.cmd]()
