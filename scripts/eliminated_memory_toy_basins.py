"""Classical phase-space geometry of the toy models of eliminated_memory_toy.py: basins, separatrix, distances.

The separatrix between the two cat basins is the stable manifold of the origin saddle. It is traced by integrating the
reversed flow from +-delta v_s (v_s: stable eigenvector of the origin), which converges onto it, so a curve costs a few
seconds against minutes for a basin map.

Usage:
  python scripts/eliminated_memory_toy_basins.py map EPS VARIANT A1 A2 ...
      RK4 basin map on a grid + separatrix + cats (results/eliminated_memory_toy_basins_<variant>_e<eps>.png)
  python scripts/eliminated_memory_toy_basins.py geometry [VARIANT ...]
      for every point of results/eliminated_memory_toy.pkl: cat position, Jacobian eigenvalues, distance from the
      cat to the separatrix (results/eliminated_memory_toy_geometry.pkl)
"""

import pathlib
import pickle
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eliminated_memory_toy as t  # noqa: E402
import eliminated_memory_upturn as u  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
TOY = REPO / "results" / "eliminated_memory_toy.pkl"
GEOM = REPO / "results" / "eliminated_memory_toy_geometry.pkl"


def drift_vec(p, Z, h=1e-6):
    """Mean-field drift on an array of alpha (toy symbols; the closed-form cubic of upturn.py when K_b != 0)."""
    if p["K_b"] != 0:
        assert all(p["sw"][k] for k in t.KEYS), "K_b != 0 only implemented for the full model"
        return u.drift_vec(p, Z)
    Z = np.asarray(Z, complex)
    zc = np.conj(Z)
    H0, L0, Lc0 = t._symbols(p, Z, zc, None)
    Hp, Lp, Lcp = t._symbols(p, Z, zc + h, None)
    Hm, Lm, Lcm = t._symbols(p, Z, zc - h, None)
    return -1j * (Hp - Hm) / (2 * h) + 0.5 * (Lc0 * (Lp - Lm) / (2 * h) - L0 * (Lcp - Lcm) / (2 * h))


def rk4(p, Z, dt):
    k1 = drift_vec(p, Z)
    k2 = drift_vec(p, Z + dt / 2 * k1)
    k3 = drift_vec(p, Z + dt / 2 * k2)
    k4 = drift_vec(p, Z + dt * k3)
    return Z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def separatrix(p, rmax, delta=1e-6, dt=-2e-3, tmax=400.0):
    """The two branches of the origin's stable manifold, out to |alpha| = rmax (reversed-time RK4)."""
    w, V = np.linalg.eig(t.jac(p, 0j))
    v = V[:, np.argmin(w.real)].real
    Z = delta * np.array([v[0] + 1j * v[1], -(v[0] + 1j * v[1])])
    path = [Z]
    for _ in range(int(tmax / abs(dt))):
        Z = rk4(p, Z, dt)
        path.append(Z)
        if (np.abs(Z) > rmax).all():
            break
    P = np.array(path)
    return [P[np.abs(P[:, k]) <= rmax, k] for k in range(2)]


def basins(p, z_att, xs, T=200.0, dt=0.01):
    """+1 / -1: the grid point flows to +z_att / -z_att (RK4); 0 if neither."""
    Z = (xs[None, :] + 1j * xs[:, None]).astype(complex)
    for _ in range(int(T / dt)):
        Z = rk4(p, Z, dt)
        with np.errstate(invalid="ignore", divide="ignore"):
            Z = np.where(np.abs(Z) > 30, 30 * Z / np.abs(Z), Z)
    tol = 0.3 * abs(z_att)
    return np.where(np.abs(Z - z_att) < tol, 1, np.where(np.abs(Z + z_att) < tol, -1, 0))


def cat_of(fps):
    stab = [f for f in fps if f["kind"] == "stable"]
    return min(stab, key=lambda f: f["n"]) if stab else None


def basin_map(eps, name, alphas, npts=141):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(TOY, "rb") as f:
        res = pickle.load(f)
    fig, axes = plt.subplots(1, len(alphas), figsize=(3.6 * len(alphas), 3.9), constrained_layout=True, squeeze=False)
    for ax, A in zip(axes[0], alphas):
        p = t.toy_params(A, eps, t.VARIANTS[name])
        q = res[(name, eps, A)]
        z = cat_of(q["fixed_points"])["z"]
        lim = 2.2 * abs(z) + 1
        xs = np.linspace(-lim, lim, npts)
        B = basins(p, z, xs)
        X, Y = np.meshgrid(xs, xs)
        d = np.abs(X + 1j * Y - z)[B == -1].min()
        sep = separatrix(p, 1.5 * lim)
        d_sep = min(np.abs(b - z).min() for b in sep)
        print(f"{name} eps {eps} a2 {A}: rate {q['rate']:.2e} |z| {abs(z):.2f} distance to other basin: grid {d:.2f}, "
              f"separatrix {d_sep:.2f}", flush=True)
        ax.pcolormesh(xs, xs, B, cmap="RdBu", vmin=-1.6, vmax=1.6, shading="auto")
        for b in sep:
            ax.plot(b.real, b.imag, "k--", lw=1)
        for s in (1, -1):
            ax.plot((s * z).real, (s * z).imag, "o", color="k", mfc="w", ms=6)
        ax.plot(0, 0, "x", color="k")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"$|\\alpha|^2$={A:g}  $\\Gamma$={q['rate']:.1e}\ndist. to other basin {d_sep:.2f} (|z| {abs(z):.2f})",
                     fontsize=9)
    fig.suptitle(f"toy '{name}', $\\epsilon_p$={eps}: classical basins (colour), separatrix (dashed)", fontsize=10)
    out = REPO / "results" / f"eliminated_memory_toy_basins_{name.replace('+', '_')}_e{eps:g}.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def geometry(names):
    with open(TOY, "rb") as f:
        res = pickle.load(f)
    try:
        with open(GEOM, "rb") as f:
            out = pickle.load(f)
    except FileNotFoundError:
        out = {}
    for k in sorted(res):
        if k[0] not in names or k in out:
            continue
        cat = cat_of(res[k]["fixed_points"])
        if cat is None:
            continue
        p = t.toy_params(k[2], k[1], t.VARIANTS[k[0]])
        z = cat["z"]
        sep = separatrix(p, 2.5 * abs(z) + 2)
        d = min(np.abs(b - z).min() for b in sep)
        out[k] = dict(z=z, ev=cat["ev"], d=d, rate=res[k]["rate"])
        print(f"{k[0]:8s} eps {k[1]} a2 {k[2]:5.2f}: |z|^2 {abs(z) ** 2:6.2f} d {d:.3f} d/|z| {d / abs(z):.3f}  "
              f"ev {cat['ev'][0]:.3f}  rate {res[k]['rate']:.2e}", flush=True)
        with open(GEOM, "wb") as f:
            pickle.dump(out, f)


if __name__ == "__main__":
    if sys.argv[1] == "map":
        basin_map(float(sys.argv[2]), sys.argv[3], [float(a) for a in sys.argv[4:]])
    else:
        geometry(sys.argv[2:] or ["plain", "det", "Ha", "det+Ha", "full"])
