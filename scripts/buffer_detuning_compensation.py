"""Can a bare buffer detuning cancel the buffer detuning by the cat? (minimal model of reports/minimal_model_bit_flip.md)

The cat shifts the buffer by its cross-Kerr, Delta_b(n) = a_c n (a_c = 2 chi phi_a^2 phi_b^2), so the two-photon loss
falls as kappa_2 / (1 + (n / n*)^2). Detuning the bare buffer by +delta (w_b = w_d + delta, H += delta b^dag b) gives
    Delta_b(n) = a_c n - delta,
back on resonance at n = n_t = delta / a_c. Three models, all + kappa_1 D[a], bit-flip rate from the parity-odd block:
    min    minimal model: L = sqrt(kb) (a_c n - delta + i kb/2)^-1 (g a^2 + eps_d/2), H = -chi phi_a^4 n^2   (dense, N)
    elim   eliminated memory model + D_a (variant "full" of eliminated_memory_toy.py); delta enters as D_b does
           (eliminated_memory_rates.eliminated_ops: Delta_b -> Delta_b - delta, H_c -> H_c - delta n_b)         (dense, N)
    2m     two-mode H_eff = g (a^2 b^dag + h.c.) + eps_d/2 (b + b^dag) - chi M^2 + delta b^dag b, jump sqrt(kb) b
           (eliminated_memory_rates.rate_two_mode + delta)                                                    (sparse)

Delta settings ("mode"):  "0" (no compensation), "track" (delta = a_c |alpha|^2, retuned at each cat size),
"nt=X" (delta = a_c X, fixed), and the scan "x=X" (delta = a_c X at the scan's cat sizes).

"With D_b" (task set "db", models "min+Db" and "elim+Db"): the static second-order buffer shift D_b (< 0) of the full
ATS is switched on as well, Delta_b(n) = a_c n - D_b - delta, and delta takes the values of the cluster notebook
notebooks/sweeps/buffer_detuning_ats.ipynb: "0", "Db" (-D_b), "Db+cat" (-D_b + a_c |alpha|^2), "cat" (a_c |alpha|^2).

Usage: python scripts/buffer_detuning_compensation.py run [--procs 4]   (results/buffer_detuning_compensation.pkl)
       python scripts/buffer_detuning_compensation.py run-db [--procs 4] (results/buffer_detuning_compensation_db.pkl)
       python scripts/buffer_detuning_compensation.py run-map [--procs 4] (results/buffer_detuning_compensation_map.pkl)
       python scripts/buffer_detuning_compensation.py run-ndep [--procs 3] (results/buffer_detuning_compensation_ndep.pkl)
       python scripts/buffer_detuning_compensation.py plot              (results/buffer_detuning_compensation.png)
       python scripts/buffer_detuning_compensation.py plot-ndep         (results/buffer_detuning_compensation_ndep.png)

n-dependent detuning (task set "ndep"): delta(n) = f a_c n + delta_0, i.e. Delta_b(n) = (1 - f) a_c n - delta_0; f = 1
cancels the cat's pull at every photon number. In the two-mode H this is f a_c n_a b^dag b, a fraction f of the
memory-buffer cross-Kerr cancelled; the eliminated model scales its cross-Kerr in Delta_b and in H_c alike.
CPU only (numpy/scipy).
"""

import argparse
import multiprocessing as mp
import pathlib
import pickle
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eliminated_memory_rates as m  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "buffer_detuning_compensation"
N = 80
NA, NB = 50, 12
PA, PB = m.PHI_A, m.PHI_B

EPS = (0.7, 0.9, 1.1)
ALPHAS = np.arange(2.0, 12.01, 1.0)
MODES = ("0", "track", "nt=6", "nt=9")
SCAN_EPS, SCAN_ALPHAS = 0.9, (6.0, 8.0, 10.0)
SCAN_X = np.arange(-4.0, 24.01, 1.0)
SCAN_MODELS = ("min", "minH", "elim")


def delta_of(p, A, mode):
    if mode == "0":
        return 0.0
    if mode == "track":
        return p["a_coef"] * A
    return p["a_coef"] * float(mode.split("=")[1])


def d_b(eps):
    return m._rwa_shifts(m.params(1.0, eps)["g"], m.W_A, PA, PB)[1]


DB_MODES = ("0", "Db", "Db+cat", "cat")
DB_EPS = (0.9, 1.1)
DB_ELIM_CELLS = ((4.0, 1.1), (5.0, 1.1), (6.0, 1.1), (6.0, 0.9))  # the cluster cells


def delta_db(p, A, eps, mode):
    """Total buffer shift passed to the models (Delta_b = a_c n - total): the physical D_b plus the bare detuning."""
    D_b = d_b(eps)
    return D_b + {"0": 0.0, "Db": -D_b, "Db+cat": -D_b + p["a_coef"] * A, "cat": p["a_coef"] * A}[mode]


# --- models ------------------------------------------------------------------------------------------------------------
def rate_min(A, eps, delta, cross=1.0, D_a=0.0):
    """`cross` scales the cat's pull a_c n (1 - f for an n-dependent bare detuning delta(n) = f a_c n + delta);
    `D_a` adds the memory shift D_a n to H (the static buffer shift D_b enters through `delta`)."""
    p = m.params(A, eps)
    M = N + 30
    a = m.destroy(M)
    n = a.conj().T @ a
    S = p["g"] * a @ a + p["eps_d"] / 2 * np.eye(M)
    c = m.herm_fn(cross * p["a_coef"] * n - delta * np.eye(M), lambda w: 1 / (w + 1j * p["kappa_b"] / 2))
    L = (np.sqrt(p["kappa_b"]) * c @ S)[:N, :N]
    H = (-p["chi"] * PA**4 * n @ n + D_a * n)[:N, :N]
    lam = m.slowest(m.odd_liouvillian(H, [L, np.sqrt(p["kappa_1"]) * a[:N, :N]]))
    return -lam[0].real


def rate_minH(A, eps, delta, cross=1.0, D_a=0.0):
    """The minimal model plus the Hamiltonian part of the eliminated detuned buffer, (1/2){Delta_b(n), n_b} with
    n_b = S^dag F(Delta_b)^-1 S (as eliminated_memory_rates, SFS ordering, K_b = 0): "det+Hx+Ha" of
    eliminated_memory_toy.py with the bare detuning's -delta n_b."""
    p = m.params(A, eps)
    M = N + 30
    a = m.destroy(M)
    n = a.conj().T @ a
    S = p["g"] * a @ a + p["eps_d"] / 2 * np.eye(M)
    kb = p["kappa_b"]
    D = cross * p["a_coef"] * n - delta * np.eye(M)
    c = m.herm_fn(D, lambda w: 1 / (w + 1j * kb / 2))
    nb = S.conj().T @ m.herm_fn(D, lambda w: 1 / (w**2 + kb**2 / 4)) @ S
    L = (np.sqrt(kb) * c @ S)[:N, :N]
    H = -p["chi"] * PA**4 * n @ n + D_a * n + (D @ nb + nb @ D) / 2
    H = ((H + H.conj().T) / 2)[:N, :N]
    lam = m.slowest(m.odd_liouvillian(H, [L, np.sqrt(p["kappa_1"]) * a[:N, :N]]))
    return -lam[0].real


def rate_elim(A, eps, delta, cross=1.0):
    p = m.params(A, eps, D_a_on=True)
    p["D_b"] = delta  # D_b b^dag b and delta b^dag b enter the elimination the same way
    p["cross_scale"] = cross
    H, L, a = m.eliminated_ops(p, N)
    lam = m.slowest(m.odd_liouvillian(H, [L, np.sqrt(p["kappa_1"]) * a]))
    return -lam[0].real


def rate_2m(A, eps, delta, Na=NA, Nb=NB):
    """eliminated_memory_rates.rate_two_mode with + delta b^dag b; also returns <n_b> tail weight check."""
    p = m.params(A, eps)
    a1, b1 = sp.diags(np.sqrt(np.arange(1, Na)), 1), sp.diags(np.sqrt(np.arange(1, Nb)), 1)
    Ia, Ib = sp.identity(Na), sp.identity(Nb)
    a, b = sp.kron(a1, Ib).tocsr(), sp.kron(Ia, b1).tocsr()
    na, nb = a.T @ a, b.T @ b
    Mop = PA**2 * na + PB**2 * nb
    H = (p["g"] * (a @ a @ b.T + a.T @ a.T @ b) + p["eps_d"] / 2 * (b + b.T) - p["chi"] * Mop @ Mop
         + delta * nb).astype(complex)
    jumps = [np.sqrt(p["kappa_b"]) * b, np.sqrt(p["kappa_1"]) * a]
    na_diag = np.repeat(np.arange(Na), Nb)
    rows, cols = np.where(na_diag % 2 == 0)[0], np.where(na_diag % 2 == 1)[0]

    def sub(X, idx):
        return X[idx][:, idx].tocsr()

    Ir, Ic = sp.identity(len(rows)), sp.identity(len(cols))
    Lv = -1j * sp.kron(sub(H, rows), Ic) + 1j * sp.kron(Ir, sub(H, cols).T)
    for L in jumps:
        L = L.astype(complex)
        LdL = (L.conj().T @ L).tocsr()
        Lv = Lv + sp.kron(sub(L, rows), sub(L, cols).conj()) - 0.5 * sp.kron(sub(LdL, rows), Ic) \
            - 0.5 * sp.kron(Ir, sub(LdL, cols).T)
    lu = spla.splu(Lv.tocsc())
    op = spla.LinearOperator(Lv.shape, matvec=lu.solve, dtype=complex)
    mu = spla.eigs(op, k=3, which="LM", return_eigenvectors=False, tol=1e-13)
    lam = 1 / mu
    return -lam[np.argmin(np.abs(lam))].real


MODELS = {"min": rate_min, "minH": rate_minH, "elim": rate_elim, "2m": rate_2m}
# the two-mode model needs N_b >= 10 at delta = 0 (Gamma 0.054 at N_b 8, 0.024 at N_b 10, eps_p 0.9, |alpha|^2 8):
# 3.3 GB and ~3 min a point, so it is left out of the grid; the full Floquet ATS on the cluster plays that role.
GRID_MODELS = ("min",)  # elim on the full grid (no D_b) costs hours; its delta scan and run-db are what matter


def tasks():
    out = []
    for e in EPS:
        for A in ALPHAS:
            for mode in MODES:
                for name in GRID_MODELS:
                    out.append((name, e, float(A), mode))
    for A in SCAN_ALPHAS:
        for x in SCAN_X:
            for name in SCAN_MODELS:
                out.append((name, SCAN_EPS, float(A), f"x={x:g}"))
    # fast models first (s a point), then the elim scan, then the elim grid (~150 s a point)
    return sorted(out, key=lambda t: (t[0] == "elim", not t[3].startswith("x=")))


def point(t):
    name, e, A, mode = t
    p = m.params(A, e)
    kw = {}
    if mode.startswith("f="):  # n-dependent bare detuning delta(n) = f a_c n (+ -D_b with ",Db")
        f, _, comp = mode[2:].partition(",")
        kw["cross"] = 1.0 - float(f)
        delta = (d_b(e) if name.endswith("+Db") else 0.0) - (d_b(e) if comp == "Db" else 0.0)
    elif name.endswith("+Db"):
        delta = delta_db(p, A, e, mode)
    else:
        delta = delta_of(p, A, mode if not mode.startswith("x=") else "nt=" + mode[2:])
    t0 = time.time()
    try:
        r = MODELS[name.removesuffix("+Db")](A, e, delta, **kw)
    except Exception as exc:  # noqa: BLE001
        r = float("nan")
        print(f"{t}: {exc!r}", flush=True)
    return t, dict(rate=r, delta=delta, a_c=p["a_coef"], kappa_b=p["kappa_b"], s=time.time() - t0)


def tasks_db():
    out = [("min+Db", e, float(A), mode) for e in DB_EPS for A in ALPHAS[:-2] for mode in DB_MODES]
    return out + [("elim+Db", e, A, mode) for A, e in DB_ELIM_CELLS for mode in DB_MODES]


MAP_EPS = (0.9, 1.1)
MAP_ALPHAS = np.arange(4.0, 12.01, 1.0)
MAP_X = np.arange(-12.0, 16.01, 1.0)


def tasks_map():
    """minH over (|alpha|^2, x = delta / a_c): the best delta per cat size, and the best cat size overall."""
    return [("minH", e, float(A), f"x={x:g}") for e in MAP_EPS for A in MAP_ALPHAS for x in MAP_X]


NDEP_F = (0.0, 0.25, 0.5, 0.75, 1.0)
NDEP_ELIM_F = (0.0, 1.0)


def tasks_ndep():
    """n-dependent bare detuning delta(n) = f a_c n: the fraction f of the cat's pull cancelled at every photon number
    (in the two-mode H, a fraction f of the memory-buffer cross-Kerr cancelled). min and minH (no D_b), and the
    eliminated model + D_a + D_b with the static D_b left ("f=X") or compensated too ("f=X,Db")."""
    out = [(name, e, float(A), f"f={f:g}") for name in ("min", "minH") for e in EPS for A in ALPHAS for f in NDEP_F]
    out += [("elim+Db", e, float(A), f"f={f:g}{s}") for e in DB_EPS for A in ALPHAS[:-2] for f in NDEP_ELIM_F
            for s in ("", ",Db")]
    return sorted(out, key=lambda t: t[0] == "elim+Db")


TASK_SETS = {"": tasks, "db": tasks_db, "map": tasks_map, "ndep": tasks_ndep}


def run(procs, which=""):
    OUT.parent.mkdir(exist_ok=True)
    pkl = (OUT.parent / f"{OUT.name}_{which}").with_suffix(".pkl") if which else OUT.with_suffix(".pkl")
    res = pickle.load(open(pkl, "rb")) if pkl.exists() else {}
    todo = [t for t in TASK_SETS[which]() if t not in res]
    print(f"{len(todo)} points to run ({len(res)} saved)", flush=True)
    with mp.Pool(procs) as pool:
        for i, (t, r) in enumerate(pool.imap_unordered(point, todo), 1):
            res[t] = r
            print(f"[{i}/{len(todo)}] {t}: {r['rate']:.4e} ({r['s']:.0f} s)", flush=True)
            if i % 20 == 0:
                pickle.dump(res, open(pkl, "wb"))
    pickle.dump(res, open(pkl, "wb"))


def _load(which=""):
    pkl = (OUT.parent / f"{OUT.name}_{which}").with_suffix(".pkl") if which else OUT.with_suffix(".pkl")
    return pickle.load(open(pkl, "rb")) if pkl.exists() else {}


def plot():
    """results/buffer_detuning_compensation.png: the delta scans, the minH map and its best delta, the cluster cells."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    res, db, mp_ = _load(), _load("db"), _load("map")
    SURFACE, INK, MUTED, GRID_C = "#fcfcfb", "#1f2328", "#6b7280", "#e5e7eb"
    BLUES = ("#9ecae1", "#4292c6", "#08306b")
    titles = {"min": "minimal (δ in L only)", "minH": "minimal + Hamiltonian part ½{Δ_b, n_b}",
              "elim": "eliminated + D_a"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), facecolor=SURFACE, constrained_layout=True)

    def style(ax):
        ax.set_facecolor(SURFACE)
        ax.grid(True, lw=0.5, color=GRID_C)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # row 1: Gamma against x = delta / a_c at eps_p = 0.9, three cat sizes, per model
    for ax, name in zip(axes[0], SCAN_MODELS):
        for A, col in zip(SCAN_ALPHAS, BLUES):
            pts = sorted((float(t[3][2:]), r["rate"]) for t, r in {**res, **mp_}.items()
                         if t[0] == name and t[1] == SCAN_EPS and t[2] == A and t[3].startswith("x="))
            if pts:
                ax.semilogy(*zip(*pts), color=col, marker="o", ms=2.5, lw=1.6, label=f"|α|² = {A:g}")
                ax.axvline(A, color=col, lw=0.8, ls=":")
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{titles[name]}, ε_p = {SCAN_EPS}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("δ / a_c  (buffer on resonance at n = δ / a_c; dotted: n = |α|²)")
        style(ax)
    axes[0, 0].set_ylabel("Γ (1/ns)")
    axes[0, 0].legend(frameon=False, fontsize=8)

    # row 2, left and middle: minH map at eps_p 0.9 and its best delta; Gamma(|alpha|^2) at delta = 0 and best
    ax_map, ax_best, ax_cells = axes[1]
    e = MAP_EPS[0]
    grid = {(t[2], float(t[3][2:])): r["rate"] for t, r in mp_.items() if t[1] == e}
    if grid:
        As, xs = sorted({k[0] for k in grid}), sorted({k[1] for k in grid})
        Z = np.array([[grid.get((A, x), np.nan) for A in As] for x in xs])
        pc = ax_map.pcolormesh(As, xs, Z, norm=LogNorm(np.nanmin(Z), np.nanmax(Z)), cmap="viridis_r", shading="nearest")
        fig.colorbar(pc, ax=ax_map, label="Γ (1/ns)")
        ax_map.plot(As, As, color="w", lw=1, ls=":", label="δ = a_c|α|²")
        best = [xs[int(np.nanargmin(Z[:, i]))] for i in range(len(As))]
        ax_map.plot(As, best, "o-", color="#d55e00", ms=3, label="best δ")
        ax_map.set_xlabel("|α|²")
        ax_map.set_ylabel("δ / a_c")
        ax_map.set_title(f"{titles['minH']}, ε_p = {e}", loc="left", fontsize=10, color=INK)
        ax_map.legend(frameon=False, fontsize=8, loc="upper left")
    for e, col in zip(MAP_EPS, ("#2a78d6", "#d55e00")):
        g = {(t[2], float(t[3][2:])): r["rate"] for t, r in mp_.items() if t[1] == e}
        if not g:
            continue
        As = sorted({k[0] for k in g})
        ax_best.semilogy(As, [g.get((A, 0.0), np.nan) for A in As], "-", color=col, marker="o", ms=3,
                         label=f"ε_p {e}: δ = 0")
        ax_best.semilogy(As, [min(v for k, v in g.items() if k[0] == A) for A in As], "--", color=col, marker="s",
                         ms=3, label=f"ε_p {e}: best δ")
    ax_best.set_xlabel("|α|²")
    ax_best.set_ylabel("Γ (1/ns)")
    ax_best.set_title("minH: bit-flip rate, δ = 0 vs best δ per cat size", loc="left", fontsize=10, color=INK)
    ax_best.legend(frameon=False, fontsize=8)
    style(ax_best)

    # row 2, right: eliminated model + D_a + D_b at the cluster cells, ratio to delta = 0
    cells = DB_ELIM_CELLS
    w = 0.25
    for k, (mode, col) in enumerate(zip(DB_MODES[1:], ("#2a78d6", "#d55e00", "#009e73"))):
        ratios = [db.get(("elim+Db", e, A, mode), {}).get("rate", np.nan) /
                  db.get(("elim+Db", e, A, "0"), {}).get("rate", np.nan) for A, e in cells]
        ax_cells.bar(np.arange(len(cells)) + (k - 1) * w, ratios, w, color=col,
                     label={"Db": "δ = −D_b", "Db+cat": "δ = −D_b + a_c|α|²", "cat": "δ = a_c|α|²"}[mode])
    ax_cells.axhline(1, color=INK, lw=0.8)
    ax_cells.set_yscale("log")
    ax_cells.set_xticks(range(len(cells)), [f"|α|² {A:g}, ε_p {e:g}" for A, e in cells], fontsize=8)
    ax_cells.set_ylabel("Γ(δ) / Γ(0)")
    ax_cells.set_title("eliminated + D_a + D_b at the cluster cells", loc="left", fontsize=10, color=INK)
    ax_cells.legend(frameon=False, fontsize=8)
    style(ax_cells)
    fig.savefig(OUT.with_suffix(".png"), dpi=130, facecolor=SURFACE)
    print(f"wrote {OUT.with_suffix('.png')}")


def plot_ndep():
    """results/buffer_detuning_compensation_ndep.png: Gamma against |alpha|^2 for the n-dependent detuning
    delta(n) = f a_c n, per model (rows) and eps_p (columns); the full ATS at delta_b = 0 for reference."""
    import matplotlib.pyplot as plt

    res = _load("ndep")
    ats = {}
    for name in ("sweep_alpha_eps_rate_rule", "front_fine_eps11"):
        pkl = REPO / "results" / f"{name}.pkl"
        if pkl.exists():
            for (A, e), o in pickle.load(open(pkl, "rb")).items():
                if (o or {}).get("history"):
                    ats.setdefault(e, {}).setdefault(A, o["history"][-1]["rate"])
    SURFACE, INK, MUTED, GRID_C = "#fcfcfb", "#1f2328", "#6b7280", "#e5e7eb"
    cols = dict(zip(NDEP_F, ("#1f2328", "#9ecae1", "#4292c6", "#2171b5", "#d55e00")))
    rows = (("min", "minimal (Δ_b in L only)"), ("minH", "minimal + ½{Δ_b, n_b}"),
            ("elim+Db", "eliminated + D_a + D_b"))
    fig, axes = plt.subplots(len(rows), len(EPS), figsize=(4.6 * len(EPS), 3.4 * len(rows)), facecolor=SURFACE,
                             constrained_layout=True, sharex=True)
    for (name, title), axr in zip(rows, axes):
        for e, ax in zip(EPS, axr):
            modes = sorted({t[3] for t in res if t[0] == name and t[1] == e})
            for mode in modes:
                f, _, comp = mode[2:].partition(",")
                pts = sorted((t[2], r["rate"]) for t, r in res.items() if t[0] == name and t[1] == e and t[3] == mode)
                ax.semilogy(*zip(*pts), "--" if comp else "-", color=cols[float(f)], marker="o", ms=2.5, lw=1.5,
                            label=f"f = {f}" + (", δ₀ = −D_b" if comp else ""))
            if name == "elim+Db" and e in ats:
                A0, r0 = zip(*sorted(ats[e].items()))
                ax.semilogy(A0, r0, color=MUTED, lw=3, alpha=0.4, label="full ATS, δ_b = 0")
            if not modes:
                ax.set_visible(False)
                continue
            ax.set_title(f"{title}, ε_p = {e:g}", loc="left", fontsize=9, color=INK)
            ax.set_facecolor(SURFACE)
            ax.grid(True, lw=0.5, color=GRID_C)
            ax.legend(frameon=False, fontsize=7)
        axr[0].set_ylabel("Γ (1/ns)")
    for ax in axes[-1]:
        ax.set_xlabel("|α|²")
    fig.suptitle("n-dependent bare buffer detuning δ(n) = f a_c n (f = 1: the cat's pull cancelled at every n)",
                 x=0.01, ha="left", color=INK)
    out = OUT.parent / f"{OUT.name}_ndep.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "run-db", "run-map", "run-ndep", "plot", "plot-ndep", "time"))
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    if args.cmd.startswith("run"):
        run(args.procs, args.cmd[4:])
    elif args.cmd == "plot":
        plot()
    elif args.cmd == "plot-ndep":
        plot_ndep()
    else:
        for t in (("min", 0.9, 8.0, "track"), ("elim", 0.9, 8.0, "track"), ("2m", 0.9, 8.0, "track"),
                  ("min", 0.9, 8.0, "0"), ("2m", 0.9, 8.0, "0")):
            print(point(t))
