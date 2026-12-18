"""Why does the eliminated memory-only model (with D_a) have an optimal cat size?

1. Classical fixed points of the memory equation (docs: adiabatic_elimination_lindbladian.md, Sec. 1.4, + D_a):
   alpha_dot = -2 i g alpha* S / (Delta_b + i kappa_b/2) + i (Delta_b / rho^2 - D_a) alpha,
   along each eps_p row vs alpha_sq: cats, saddles, satellites, their stability.
2. Liouvillian (eliminated_memory_rates.py, SFS ordering): slowest eigenvalues of the parity-odd and parity-even
   blocks, and the Husimi symbols of the bit-flip mode -- right eigenvector (where the odd population sits) and left
   eigenvector (the committor-like observable: +-1 on the two cat basins; its value on a satellite says which way that
   satellite relaxes).

Usage: python scripts/eliminated_memory_upturn.py fixed   (classical table, all rows)
       python scripts/eliminated_memory_upturn.py modes EPS A1 A2 ...   (spectra + Husimi maps, writes PNG + pkl)
"""

import pathlib
import pickle
import sys

import numpy as np
import scipy.linalg as sla
import scipy.optimize as so
import scipy.sparse.linalg as spla

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eliminated_memory_rates as m  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
RHO2 = m.PHI_B**2 / m.PHI_A**2


# --- 1. classical -----------------------------------------------------------------------------------------------------
def delta_b(p, al):
    n = abs(al) ** 2
    s = abs(p["g"] * al**2 + p["eps_d"] / 2) ** 2
    d0, kb, Kb = p["a_coef"] * n - p["D_b"], p["kappa_b"], p["K_b"]
    if Kb == 0:
        return d0
    r = np.roots([1, -d0, kb**2 / 4, -d0 * kb**2 / 4 - Kb * s])
    return r[np.abs(r.imag) < 1e-7 * (1 + np.abs(r.real))].real.max()


def drift(p, al):
    if not np.isfinite(al) or abs(al) > 40:
        return 1e6 * (1 + 1j)
    S = p["g"] * al**2 + p["eps_d"] / 2
    D = delta_b(p, al)
    return (-2j * p["g"] * np.conj(al) * S / (D + 1j * p["kappa_b"] / 2)
            + 1j * ((D + p["D_b"]) / RHO2 - p["D_a"]) * al)


def jac(p, al, h=1e-7):
    f = lambda v: np.array([drift(p, v[0] + 1j * v[1]).real, drift(p, v[0] + 1j * v[1]).imag])  # noqa: E731
    x = np.array([al.real, al.imag])
    return np.column_stack([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(2)])


def fixed_points(p, rmax=9.0, nr=40, nth=48):
    """All fixed points with |alpha| <= rmax, one of each +- pair (Re > 0, or Im > 0 on the axis), plus 0."""
    found = []
    for r in np.linspace(0.3, rmax, nr):
        for th in np.linspace(0, 2 * np.pi, nth, endpoint=False):
            sol = so.root(lambda v: [drift(p, v[0] + 1j * v[1]).real, drift(p, v[0] + 1j * v[1]).imag],
                          [r * np.cos(th), r * np.sin(th)], method="hybr", tol=1e-12)
            if not sol.success:
                continue
            z = sol.x[0] + 1j * sol.x[1]
            if abs(drift(p, z)) > 1e-9 or abs(z) < 1e-6:
                continue
            if z.real < -1e-9 or (abs(z.real) <= 1e-9 and z.imag < 0):
                z = -z
            if all(abs(z - w) > 1e-5 for w in found):
                found.append(z)
    out = []
    for z in sorted(found, key=abs):
        ev = np.linalg.eigvals(jac(p, z))
        kind = "stable" if (ev.real < 0).all() else "saddle" if (ev.real > 0).sum() == 1 else "unstable"
        out.append(dict(z=z, n=abs(z) ** 2, kind=kind, ev=ev))
    ev0 = np.linalg.eigvals(jac(p, 0j))
    return out, ev0


def table():
    rows = {}
    for e in (0.3, 0.5, 0.7, 0.9, 1.1, 1.3):
        for A in np.arange(1.5, 12.01, 0.5):
            p = m.params(A, e, D_a_on=True)
            fps, ev0 = fixed_points(p)
            rows[(round(A, 2), e)] = fps
            desc = "  ".join(f"{f['kind'][:4]} n={f['n']:.2f} arg={np.angle(f['z']):+.2f}"
                             + (f" slow={-max(f['ev'].real):.3g}" if f["kind"] == "stable" else "") for f in fps)
            print(f"eps {e:.1f} a2 {A:5.2f} | {desc}", flush=True)
    with open(REPO / "results" / "eliminated_memory_fixed_points_Da.pkl", "wb") as f:
        pickle.dump(rows, f)


# --- 2. quantum -------------------------------------------------------------------------------------------------------
def parity_liouvillian(H, jumps, odd):
    """Dense Liouvillian on the blocks with m + n odd (odd=True: rho_eo, rho_oe) or even (rho_ee, rho_oo).
    Row-major vec: A rho B -> A (x) B^T. Returns (Lv, blocks) with blocks = [(rows, cols), ...] in vec order."""
    N = H.shape[0]
    e, o = np.arange(0, N, 2), np.arange(1, N, 2)
    blocks = [(e, o), (o, e)] if odd else [(e, e), (o, o)]
    sizes = [len(r) * len(c) for r, c in blocks]
    off = np.concatenate([[0], np.cumsum(sizes)])

    def sandwich(A, B):
        S = np.zeros((off[-1], off[-1]), complex)
        for i, (r, c) in enumerate(blocks):
            for j, (r2, c2) in enumerate(blocks):
                Ar, Bc = A[np.ix_(r, r2)], B[np.ix_(c2, c)]
                if np.any(Ar) and np.any(Bc):
                    S[off[i]:off[i + 1], off[j]:off[j + 1]] = np.kron(Ar, Bc.T)
        return S

    I = np.eye(N)
    Lv = -1j * sandwich(H, I) + 1j * sandwich(I, H)
    for L in jumps:
        LdL = L.conj().T @ L
        Lv += sandwich(L, L.conj().T) - 0.5 * sandwich(LdL, I) - 0.5 * sandwich(I, LdL)
    return Lv, blocks, off


def unvec(x, blocks, off, N):
    R = np.zeros((N, N), complex)
    for i, (r, c) in enumerate(blocks):
        R[np.ix_(r, c)] = x[off[i]:off[i + 1]].reshape(len(r), len(c))
    return R


def slow_modes(Lv, k=4, want_vectors=False):
    lu = sla.lu_factor(Lv)
    op = spla.LinearOperator(Lv.shape, matvec=lambda x: sla.lu_solve(lu, x), dtype=complex)
    if not want_vectors:
        mu = spla.eigs(op, k=k, which="LM", return_eigenvectors=False, tol=1e-13)
        lam = 1 / mu
        return lam[np.argsort(np.abs(lam))]
    mu, V = spla.eigs(op, k=k, which="LM", tol=1e-13)
    lam = 1 / mu
    idx = np.argsort(np.abs(lam))
    opH = spla.LinearOperator(Lv.shape, matvec=lambda x: sla.lu_solve(lu, x, trans=2), dtype=complex)
    muL, W = spla.eigs(opH, k=k, which="LM", tol=1e-13)
    lamL = np.conj(1 / muL)
    jdx = [int(np.argmin(np.abs(lamL - l))) for l in lam[idx]]
    return lam[idx], V[:, idx], W[:, jdx]


def husimi(Op, xs, ys):
    """<beta|Op|beta> on a grid, coherent states in the truncated Fock basis."""
    N = Op.shape[0]
    from scipy.special import gammaln

    nfac = np.exp(-0.5 * gammaln(np.arange(N) + 1))
    B = (xs[None, :] + 1j * ys[:, None]).ravel()
    C = np.exp(-np.abs(B)[:, None] ** 2 / 2) * B[:, None] ** np.arange(N) * nfac  # <n|beta>
    return np.einsum("bn,nm,bm->b", C.conj(), Op, C).reshape(len(ys), len(xs))


def modes(eps, alphas, N=70):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = {}
    fig, axes = plt.subplots(2, len(alphas), figsize=(3.6 * len(alphas), 7), constrained_layout=True, squeeze=False)
    for j, A in enumerate(alphas):
        p = m.params(A, eps, D_a_on=True)
        H, L, a = m.eliminated_ops(p, N)
        jumps = [L, np.sqrt(p["kappa_1"]) * a]
        Lo, bo, oo = parity_liouvillian(H, jumps, odd=True)
        lam_o, V, W = slow_modes(Lo, k=4, want_vectors=True)
        Le, _, _ = parity_liouvillian(H, jumps, odd=False)
        lam_e = slow_modes(Le, k=4)
        R = unvec(V[:, 0], bo, oo, N)
        R = R + R.conj().T  # Hermitian bit-flip mode rho_+ - rho_- (eo and oe parts of one real mode)
        Lop = unvec(W[:, 0], bo, oo, N).conj()  # O with Tr(O rho) = w^H vec(rho)  ->  O_nm = conj(w_mn)
        Lop = Lop.T
        Lop = Lop + Lop.conj().T
        fps, _ = fixed_points(p)
        cat = min((f for f in fps if f["kind"] == "stable"), key=lambda f: f["n"])  # the cat, else the satellite
        lim = 1.25 * max(np.sqrt(max(f["n"] for f in fps)), np.sqrt(A)) + 1
        xs = np.linspace(-lim, lim, 161)
        QR = husimi(R, xs, xs).real
        QL = husimi(Lop, xs, xs).real
        QL /= np.sign(husimi(Lop, np.array([cat["z"].real]), np.array([cat["z"].imag]))[0, 0].real) * \
            abs(husimi(Lop, np.array([cat["z"].real]), np.array([cat["z"].imag]))[0, 0])
        QR /= np.abs(QR).max()
        comm = {f"{f['kind']} n={f['n']:.1f}": float(husimi(Lop, np.array([f["z"].real]), np.array([f["z"].imag]))[0, 0].real
                                                 / husimi(Lop, np.array([cat["z"].real]), np.array([cat["z"].imag]))[0, 0].real)
                for f in fps}
        res[A] = dict(lam_odd=lam_o, lam_even=lam_e, fixed_points=fps, committor_at_fp=comm)
        print(f"eps {eps} a2 {A}: odd {np.round(-lam_o.real, 9)}  even {np.round(-lam_e.real, 9)}", flush=True)
        print(f"   committor (left bit-flip mode, normalised to +1 on cat+) at fixed points: "
              + ", ".join(f"{k}: {v:+.3f}" for k, v in comm.items()), flush=True)
        for row, (Q, cmap, title) in enumerate([(QR, "RdBu_r", "right: bit-flip mode"),
                                                (QL, "RdBu_r", "left: committor")]):
            ax = axes[row, j]
            ax.pcolormesh(xs, xs, Q, cmap=cmap, vmin=-1.1, vmax=1.1, shading="auto")
            for f in fps:
                for z in (f["z"], -f["z"]):
                    ax.plot(z.real, z.imag, {"stable": "o", "saddle": "x", "unstable": "s"}[f["kind"]],
                            color="k", mfc="none" if f["kind"] != "saddle" else None, ms=6)
            ax.plot(0, 0, "+", color="k")
            ax.set_aspect("equal")
            ax.set_title(f"$|\\alpha|^2$={A:g}, {title}\n$\\Gamma_{{bf}}$={-lam_o[0].real:.2e}", fontsize=9)
    fig.suptitle(f"Eliminated model + $D_a$, $\\epsilon_p$ = {eps}: Husimi symbols of the bit-flip mode "
                 "(o stable, x saddle, s unstable)")
    out = REPO / "results" / f"eliminated_memory_upturn_modes_e{eps:g}.png"
    fig.savefig(out, dpi=130)
    with open(out.with_suffix(".pkl"), "wb") as f:
        pickle.dump(res, f)
    print(f"wrote {out}")


# --- 3. classical basins vs quantum committor -------------------------------------------------------------------------
def delta_b_vec(p, al):
    """Largest real root of (Delta - d0)(Delta^2 + kb^2/4) = K_b s, vectorised (closed form of the md, Sec. 1.3)."""
    n = np.abs(al) ** 2
    s = np.abs(p["g"] * al**2 + p["eps_d"] / 2) ** 2
    d0, kb, Kb = p["a_coef"] * n - p["D_b"], p["kappa_b"], p["K_b"]
    pp = kb**2 / 4 - d0**2 / 3
    q = -2 * d0**3 / 27 - d0 * kb**2 / 6 - Kb * s
    D = q**2 / 4 + pp**3 / 27
    sq = np.sqrt(np.abs(D))
    u_pos = np.cbrt(-q / 2 + sq) + np.cbrt(-q / 2 - sq)
    with np.errstate(invalid="ignore", divide="ignore"):
        arg = np.clip(3 * q / (2 * pp) * np.sqrt(np.abs(3 / pp)), -1, 1)
        u_neg = 2 * np.sqrt(np.abs(pp) / 3) * np.cos(np.arccos(arg) / 3)
    return d0 / 3 + np.where(D >= 0, u_pos, u_neg)


def drift_vec(p, al):
    S = p["g"] * al**2 + p["eps_d"] / 2
    D = delta_b_vec(p, al)
    return (-2j * p["g"] * np.conj(al) * S / (D + 1j * p["kappa_b"] / 2)
            + 1j * ((D + p["D_b"]) / RHO2 - p["D_a"]) * al)


def basins(p, z_att, xs, T=400.0, dt=0.02):
    """+1 / -1: the grid point flows to +z_att / -z_att (RK4); 0 if neither (e.g. the origin's stable manifold)."""
    Z = (xs[None, :] + 1j * xs[:, None]).astype(complex)
    for _ in range(int(T / dt)):
        k1 = drift_vec(p, Z)
        k2 = drift_vec(p, Z + dt / 2 * k1)
        k3 = drift_vec(p, Z + dt / 2 * k2)
        k4 = drift_vec(p, Z + dt * k3)
        Z = Z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    tol = 0.3 * abs(z_att)
    return np.where(np.abs(Z - z_att) < tol, 1, np.where(np.abs(Z + z_att) < tol, -1, 0))


def boundary_distances(B, xs, z):
    """Distance from z to the nearest point of the other basin, overall and split into inner (|w| < |z|) / outer."""
    X, Y = np.meshgrid(xs, xs)
    W = X + 1j * Y
    other = B == -1
    d = np.abs(W - z)
    inner, outer = other & (np.abs(W) < abs(z)), other & (np.abs(W) >= abs(z))
    return (d[inner].min() if inner.any() else np.inf), (d[outer].min() if outer.any() else np.inf)


def basin_maps(eps, alphas, N=70, npts=161):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(alphas), figsize=(3.8 * len(alphas), 4.2), constrained_layout=True, squeeze=False)
    res = {}
    for j, A in enumerate(alphas):
        p = m.params(A, eps, D_a_on=True)
        fps, _ = fixed_points(p)
        stab = sorted((f for f in fps if f["kind"] == "stable"), key=lambda f: f["n"])
        lim = 1.6 * np.sqrt(max(f["n"] for f in fps)) + 1
        xs = np.linspace(-lim, lim, npts)
        # classical basins: attractor of +z_cat (and of the satellite, if any, coloured as its own side)
        B = basins(p, stab[0]["z"], xs)
        if len(stab) > 1:  # satellite: the points flowing to +-z_sat get the side of the satellite (committor said: cat's)
            B2 = basins(p, stab[1]["z"], xs)
            B = np.where(B == 0, B2, B)
        d_in, d_out = boundary_distances(B, xs, stab[0]["z"])
        # quantum committor (left bit-flip mode), as in modes()
        H, L, a = m.eliminated_ops(p, N)
        Lo, bo, oo = parity_liouvillian(H, [L, np.sqrt(p["kappa_1"]) * a], odd=True)
        lam, V, W = slow_modes(Lo, k=2, want_vectors=True)
        Lop = unvec(W[:, 0], bo, oo, N).conj().T
        Lop = Lop + Lop.conj().T
        QL = husimi(Lop, xs, xs).real
        zc = stab[0]["z"]
        QL /= husimi(Lop, np.array([zc.real]), np.array([zc.imag]))[0, 0].real
        res[A] = dict(rate=-lam[0].real, d_inner=d_in, d_outer=d_out, n_att=stab[0]["n"],
                      slow_att=-max(stab[0]["ev"].real), fixed_points=fps)
        print(f"eps {eps} a2 {A}: rate {-lam[0].real:.3e}  attractor n {stab[0]['n']:.2f}  "
              f"distance to other basin: inner {d_in:.2f}  outer {d_out:.2f}", flush=True)
        ax = axes[0, j]
        ax.pcolormesh(xs, xs, B, cmap="RdBu", vmin=-1.6, vmax=1.6, shading="auto")
        ax.contour(xs, xs, QL, levels=[0], colors="k", linewidths=1.2, linestyles="--")
        for f in fps:
            for z in (f["z"], -f["z"]):
                ax.plot(z.real, z.imag, {"stable": "o", "saddle": "x", "unstable": "s"}[f["kind"]], color="k",
                        mfc="w" if f["kind"] == "stable" else None, ms=6)
        ax.plot(0, 0, "x", color="k")
        ax.set_aspect("equal")
        ax.set_title(f"$|\\alpha|^2$={A:g}  $\\Gamma_{{bf}}$={-lam[0].real:.2e}\n"
                     f"to other basin: in {d_in:.2f}, out {d_out:.2f}", fontsize=9)
    fig.suptitle(f"Eliminated model + $D_a$, $\\epsilon_p$ = {eps}: classical basins (colour) and zero line of the "
                 "quantum committor (dashed)", fontsize=10)
    out = REPO / "results" / f"eliminated_memory_upturn_basins_e{eps:g}.png"
    fig.savefig(out, dpi=130)
    with open(out.with_suffix(".pkl"), "wb") as f:
        pickle.dump(res, f)
    print(f"wrote {out}")


# --- 4. exit point of the escape: maximum of the steady state on the committor's zero line ---------------------------
def exit_points(eps, alphas, N=70, npts=201):
    res = {}
    for A in alphas:
        p = m.params(A, eps, D_a_on=True)
        fps, _ = fixed_points(p)
        stab = sorted((f for f in fps if f["kind"] == "stable"), key=lambda f: f["n"])
        H, L, a = m.eliminated_ops(p, N)
        jumps = [L, np.sqrt(p["kappa_1"]) * a]
        Lo, bo, oo = parity_liouvillian(H, jumps, odd=True)
        lam, V, W = slow_modes(Lo, k=2, want_vectors=True)
        Le, be, oe = parity_liouvillian(H, jumps, odd=False)
        lu = sla.lu_factor(Le - 1e-12 * np.eye(Le.shape[0]))
        x = np.random.default_rng(0).standard_normal(Le.shape[0]) + 0j
        for _ in range(3):
            x = sla.lu_solve(lu, x)
            x /= np.linalg.norm(x)
        rho = unvec(x, be, oe, N)
        rho = (rho + rho.conj().T) / 2
        rho /= np.trace(rho)
        Lop = unvec(W[:, 0], bo, oo, N).conj().T
        Lop = Lop + Lop.conj().T
        lim = 1.6 * np.sqrt(max(f["n"] for f in fps)) + 1
        xs = np.linspace(-lim, lim, npts)
        QL = husimi(Lop, xs, xs).real
        zc = stab[0]["z"]
        QL /= husimi(Lop, np.array([zc.real]), np.array([zc.imag]))[0, 0].real
        Qs = husimi(rho, xs, xs).real / np.pi
        X, Y = np.meshgrid(xs, xs)
        Z = X + 1j * Y
        mask = (np.abs(QL) < 0.04) & (np.abs(Z) < 0.95 * lim)
        k = np.argmax(np.where(mask, Qs, -np.inf))
        z_exit = Z.ravel()[k]
        q_exit = Qs.ravel()[k]
        q_origin = float(husimi(rho, np.array([0.0]), np.array([0.0]))[0, 0].real / np.pi)
        q_att = float(husimi(rho, np.array([zc.real]), np.array([zc.imag]))[0, 0].real / np.pi)
        res[A] = dict(rate=-lam[0].real, z_exit=z_exit, q_exit=q_exit, q_origin=q_origin, q_att=q_att,
                      n_att=stab[0]["n"], slow_att=-max(stab[0]["ev"].real), n_stable=len(stab))
        print(f"eps {eps} a2 {A:4.1f}: rate {-lam[0].real:.3e} | attractor n {stab[0]['n']:5.2f} slow {-max(stab[0]['ev'].real):.3f}"
              f" ({len(stab)} stable pair{'s' if len(stab) > 1 else ''}) | exit |b|^2 {abs(z_exit)**2:6.2f} arg {np.angle(z_exit):+.2f}"
              f"  Q_exit/Q_att {q_exit / q_att:.2e}  Q_origin/Q_att {q_origin / q_att:.2e}", flush=True)
    with open(REPO / "results" / f"eliminated_memory_upturn_exit_e{eps:g}.pkl", "wb") as f:
        pickle.dump(res, f)


if __name__ == "__main__":
    if sys.argv[1] == "fixed":
        table()
    elif sys.argv[1] == "exit":
        exit_points(float(sys.argv[2]), [float(x) for x in sys.argv[3:]])
    elif sys.argv[1] == "basins":
        basin_maps(float(sys.argv[2]), [float(x) for x in sys.argv[3:]])
    else:
        modes(float(sys.argv[2]), [float(x) for x in sys.argv[3:]])
