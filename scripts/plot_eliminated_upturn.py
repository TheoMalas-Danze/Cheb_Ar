"""Steady state and bit-flip mode of the eliminated memory-only Lindbladian across the upturn of one eps_p row.

Usage: python scripts/plot_eliminated_upturn.py [--eps 1.1] [--alphas 3,4,4.5,5,5.5,6,7,8] [--Db]
Model: eliminated_memory_rates.py with D_a (and D_b with --Db). Writes results/eliminated_upturn_eps<eps>[_Db].png:
  top    bit-flip rate vs |alpha|^2 (full ATS from results/eliminated_memory_vs_ats_Da.pkl, eliminated model);
  middle Wigner function of the steady state (even block rho_ee + rho_oo);
  row 3  Wigner function of the bit-flip mode (slowest mode of the odd block rho_eo + rho_oe, Hermitian part),
  rows 4-5 the same for the full Floquet ATS, from saved runs: rho_a = Tr_b rho_ss (steady_state_nbar.pkl,
  steady_state_grid.pkl) and Tr_b of the bit-flip Ritz vector (ritz_vectors_grid.pkl; only alpha_sq 4, 6, 8, 10).
  Stroboscopic times, frame rotating at (w_a, w_b): the frame of the eliminated model. Dots on every panel: the
  classical fixed points of the eliminated memory equation (filled: stable, open: unstable).
  Bit-flip modes are normalised to max |entry| = 1 and signed so that the upper half-plane is positive.
Wigner by the Hermite-function integral W(q, p) = 1/pi int dy <q - y|rho|q + y> e^{2 i p y}, alpha = (q + i p)/sqrt 2.
"""

import argparse
import pathlib
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
import scipy.optimize as so  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eliminated_memory_rates as m  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
SURFACE, INK, MUTED, GRID_C = "#fcfcfb", "#1f2328", "#6b7280", "#e5e7eb"


def parity_liouvillian(H, jumps, parity):
    """Dense Liouvillian on the blocks of one total parity: 'even' (rho_ee, rho_oo) or 'odd' (rho_eo, rho_oe)."""
    N = H.shape[0]
    e, o = np.arange(0, N, 2), np.arange(1, N, 2)
    blocks = [(e, e), (o, o)] if parity == "even" else [(e, o), (o, e)]
    sizes = [len(r) * len(c) for r, c in blocks]
    off = np.concatenate([[0], np.cumsum(sizes)])

    def sandwich(A, B):
        S = np.zeros((off[-1], off[-1]), complex)
        for i, (ri, ci) in enumerate(blocks):
            for j, (rj, cj) in enumerate(blocks):
                S[off[i]:off[i + 1], off[j]:off[j + 1]] = np.kron(A[np.ix_(ri, rj)], B[np.ix_(cj, ci)].T)
        return S

    I = np.eye(N)
    Lv = -1j * sandwich(H, I) + 1j * sandwich(I, H)
    for L in jumps:
        LdL = L.conj().T @ L
        Lv += sandwich(L, L.conj().T) - 0.5 * sandwich(LdL, I) - 0.5 * sandwich(I, LdL)
    return Lv, blocks, off


def to_matrix(x, blocks, off, N):
    rho = np.zeros((N, N), complex)
    for i, (r, c) in enumerate(blocks):
        rho[np.ix_(r, c)] = x[off[i]:off[i + 1]].reshape(len(r), len(c))
    return rho


def slow_mode(Lv, sigma):
    """Eigenpair of Lv closest to sigma (dense LU of Lv - sigma)."""
    lu = sla.lu_factor(Lv - sigma * np.eye(len(Lv)))
    op = spla.LinearOperator(Lv.shape, matvec=lambda x: sla.lu_solve(lu, x), dtype=complex)
    mu, v = spla.eigs(op, k=1, which="LM", tol=1e-14)
    return sigma + 1 / mu[0], v[:, 0]


def hermite_functions(N, q):
    """psi_n(q), n < N, by the stable normalised recursion; shape (N, len(q))."""
    psi = np.zeros((N, len(q)))
    psi[0] = np.pi ** -0.25 * np.exp(-q**2 / 2)
    if N > 1:
        psi[1] = np.sqrt(2) * q * psi[0]
    for n in range(2, N):
        psi[n] = np.sqrt(2 / n) * q * psi[n - 1] - np.sqrt((n - 1) / n) * psi[n - 2]
    return psi


def wigner(rho, xmax, npts=161, ny=321):
    """W on the alpha plane (Re alpha, Im alpha in [-xmax, xmax]), normalised so int W d^2 alpha = Tr rho."""
    N = rho.shape[0]
    q = np.linspace(-xmax, xmax, npts) * np.sqrt(2)
    p = q.copy()
    ymax = np.sqrt(2) * xmax + 6
    y = np.linspace(-ymax, ymax, ny)
    dy = y[1] - y[0]
    Q, Y = np.meshgrid(q, y, indexing="ij")
    A = hermite_functions(N, (Q - Y).ravel()).T  # (npts * ny, N)
    B = hermite_functions(N, (Q + Y).ravel()).T
    f = np.einsum("km,mn,kn->k", A, rho, B).reshape(npts, ny)  # <q - y|rho|q + y>
    W_qp = (f @ np.exp(2j * np.outer(y, p))).real * dy / np.pi  # (q, p)
    return np.linspace(-xmax, xmax, npts), 2 * W_qp  # d^2 alpha = dq dp / 2


def fixed_points(p):
    """Classical fixed points of the memory equation (Sec. 1.4 + D_a, D_b), with their stability."""
    g, kb, ac, Kb, Da, Db = p["g"], p["kappa_b"], p["a_coef"], p["K_b"], p["D_a"], p["D_b"]
    rho2 = m.PHI_B**2 / m.PHI_A**2

    def Delta(al):
        n, s = abs(al) ** 2, abs(g * al**2 + p["eps_d"] / 2) ** 2
        d0 = ac * n - Db
        r = np.roots([1, -d0, kb**2 / 4, -d0 * kb**2 / 4 - Kb * s])
        return r[abs(r.imag) < 1e-9 * (1 + abs(r))].real.max()

    def f(al):
        S = g * al**2 + p["eps_d"] / 2
        D = Delta(al)
        return -2j * g * np.conj(al) * S / (D + 1j * kb / 2) + 1j * (D + Db) / rho2 * al - 1j * Da * al

    def F(x):
        if not np.all(np.isfinite(x)) or np.hypot(*x) > 30:  # fsolve wandering off: push it back
            return [1e3, 1e3]
        v = f(x[0] + 1j * x[1])
        return [v.real, v.imag]

    pts = []
    for r in np.linspace(0, 7, 15):
        for th in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            sol, info, ier, _ = so.fsolve(F, [r * np.cos(th), r * np.sin(th)], full_output=True, xtol=1e-12)
            if ier == 1 and np.hypot(*F(sol)) < 1e-9 and not any(np.hypot(*(sol - q)) < 1e-5 for q, _ in pts):
                h = 1e-6
                J = np.array([(np.array(F(sol + h * d)) - np.array(F(sol - h * d))) / (2 * h) for d in np.eye(2)]).T
                pts.append((sol, np.linalg.eigvals(J).real.max() < 0))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=1.1)
    ap.add_argument("--alphas", default="3,4,4.5,5,5.5,6,7,8")
    ap.add_argument("--Db", action="store_true")
    ap.add_argument("--N", type=int, default=80)
    args = ap.parse_args()
    e, N = args.eps, args.N
    alphas = [float(x) for x in args.alphas.split(",")]
    kw = dict(D_a_on=True, D_b_on=args.Db)

    # rate curve: ATS (from the D_a sweep file) and this model on a fine |alpha|^2 grid
    with open(REPO / "results" / "eliminated_memory_vs_ats_Da.pkl", "rb") as fh:
        D = pickle.load(fh)
    ats = sorted((k[0], r["ats"]["rate"]) for k, r in D.items() if abs(k[1] - e) < 1e-9 and np.isfinite(r["ats"]["rate"]))
    a_fine = np.arange(1.5, max(alphas) + 0.01, 0.25)
    rates = [m.rate_eliminated(a, e, N=N, **kw)[0] for a in a_fine]

    cols = []
    for a in alphas:
        p = m.params(a, e, **kw)
        H, L, aop = m.eliminated_ops(p, N)
        jumps = [L, np.sqrt(p["kappa_1"]) * aop]
        Le, be, oe = parity_liouvillian(H, jumps, "even")
        _, x = slow_mode(Le, 1e-9)
        rho = to_matrix(x, be, oe, N)
        rho = (rho + rho.conj().T) / 2
        rho /= np.trace(rho).real
        Lo, bo, oo = parity_liouvillian(H, jumps, "odd")
        lam, x = slow_mode(Lo, 0.0)
        X = to_matrix(x, bo, oo, N)
        X = X + X.conj().T  # Hermitian bit-flip mode (real eigenvalue)
        X /= np.abs(X).max()
        nbar = np.trace(rho @ np.diag(np.arange(N))).real
        cols.append(dict(a=a, rho=rho, X=X, lam=lam, nbar=nbar, fp=fixed_points(p),
                         tail=np.diag(rho).real[N - 10:].sum()))
        print(f"alpha_sq {a}: rate {-lam.real:.3e} (Im {lam.imag:.1e}), <n> {nbar:.2f}, "
              f"P(n >= {N - 10}) {cols[-1]['tail']:.1e}, fixed points "
              + ", ".join(f"{complex(*q):.2f}{'s' if st else 'u'}" for q, st in cols[-1]["fp"]), flush=True)

    # full-ATS states at the same cells
    ats_rho, ats_q = {}, {}
    for name in ("steady_state_nbar", "steady_state_grid"):
        with open(REPO / "results" / f"{name}.pkl", "rb") as fh:
            for k, r in pickle.load(fh).items():
                st = r.get("steady") or {}
                if abs(k[1] - e) < 1e-9 and "rho_a" in st:
                    unresolved = bool(st.get("c_err_bound", 0) > abs(st.get("c", 0)) / 3)
                    ats_rho[round(k[0], 3)] = (np.asarray(st["rho_a"]), st["n_a_mean"], unresolved)
    with open(REPO / "results" / "ritz_vectors_grid.pkl", "rb") as fh:
        for k, r in pickle.load(fh).items():
            if abs(k[1] - e) < 1e-9 and "memory_operator" in r:
                rate = r["rate_ritz"]
                rate = -complex(rate["real"], rate["imag"]).real if isinstance(rate, dict) else -complex(rate).real
                ats_q[round(k[0], 3)] = (np.asarray(r["memory_operator"]), abs(rate))
    ats_rate = dict(ats)

    xmax = max(4.0, max(np.sqrt(a) for a in alphas) + 2.5,
               max(abs(complex(*q)) for c in cols for q, _ in c["fp"]) + 1.5)
    nc = len(cols)
    fig = plt.figure(figsize=(2.3 * nc, 14.0), facecolor=SURFACE, constrained_layout=True)
    gs = fig.add_gridspec(5, nc, height_ratios=[1.1, 1, 1, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    if ats:
        ax.plot(*zip(*ats), "-o", color="#08519c", lw=2, ms=5, label="full Floquet ATS")
    ax.plot(a_fine, rates, "--", color="#e6550d", lw=2, label="eliminated + $D_a$" + (" + $D_b$" if args.Db else ""))
    ax.plot([c["a"] for c in cols], [-c["lam"].real for c in cols], "s", color="#e6550d", mfc=SURFACE, ms=7, mew=2)
    for c in cols:
        ax.annotate(f"{c['a']:g}", (c["a"], -c["lam"].real), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=8, color=MUTED)
    ax.set_yscale("log")
    ax.set_xlabel(r"cat size $|\alpha|^2$", color=INK)
    ax.set_ylabel("bit-flip rate (1/ns)", color=INK)
    g_mhz = m.params(2, e)["g"] / (2 * np.pi) * 1e3
    ax.set_title(rf"$\epsilon_p$ = {e:g} ($g/2\pi$ = {g_mhz:.1f} MHz): bit-flip rate; squares = the columns below",
                 loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False)
    ax.set_facecolor(SURFACE)
    ax.grid(True, lw=0.5, color=GRID_C)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    def signed(M, x):
        """Bit-flip mode signed so that its Wigner function sums positive over Im alpha > 0."""
        _, W = wigner(M, xmax)
        return M if W[:, x > 0].sum() >= 0 else -M

    xgrid = np.linspace(-xmax, xmax, 161)
    for j, c in enumerate(cols):
        a = round(c["a"], 3)
        rho_ats = ats_rho.get(a)
        q_ats = ats_q.get(a)
        panels = [
            (c["rho"], rf"$|\alpha|^2$={c['a']:g}: steady state, $\langle n\rangle$={c['nbar']:.1f}"),
            (signed(c["X"], xgrid), rf"bit-flip mode, $\Gamma$={-c['lam'].real:.1e}/ns"),
            (None if rho_ats is None else rho_ats[0],
             "ATS: no run" if rho_ats is None else
             rf"ATS steady state, $\langle n\rangle$={rho_ats[1]:.1f}" + (" \u2020" if rho_ats[2] else "")),
            (None if q_ats is None else signed(q_ats[0], xgrid),
             "ATS bit-flip mode: not saved" if q_ats is None else rf"ATS bit-flip mode, $\Gamma$={q_ats[1]:.1e}/ns"),
        ]
        for i, (M, title) in enumerate(panels):
            axw = fig.add_subplot(gs[i + 1, j])
            axw.set_aspect("equal")
            axw.set_xlim(-xmax, xmax)
            axw.set_ylim(-xmax, xmax)
            axw.set_title(title, fontsize=8, color=INK if M is not None else MUTED)
            axw.tick_params(labelsize=7, colors=MUTED)
            if j == 0:
                axw.set_ylabel(["eliminated + $D_a$", "eliminated + $D_a$", "full ATS", "full ATS"][i]
                               + "\n" + r"Im $\alpha$", fontsize=8)
            if i == 3:
                axw.set_xlabel(r"Re $\alpha$", fontsize=8)
            if M is None:
                axw.set_facecolor("#f3f4f6")
                continue
            x, W = wigner(M, xmax)
            vmax = np.abs(W).max()
            axw.pcolormesh(x, x, W.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
            for q, stable in c["fp"]:
                axw.plot(*q, "o", ms=5, mfc="k" if stable else "none", mec="k", mew=1)
    if any(ats_rho[round(c["a"], 3)][2] for c in cols if round(c["a"], 3) in ats_rho):
        ax.text(0.99, 0.02, "\u2020 c not resolved: the relative height of the two ATS lobes is noise",
                transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
    out = REPO / "results" / f"eliminated_upturn_eps{e:g}{'_Db' if args.Db else ''}.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
