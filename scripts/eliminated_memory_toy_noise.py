"""What sets the bit-flip rate of the toy models: Gaussian tail of the cat's fluctuations at the separatrix?

For each point: rho_+ = rho_ss + R / Tr(l R) (R: right bit-flip mode, l: left one normalised to +1 at the + cat, so
rho_+ is the metastable state of the + cat), its covariance, the classical separatrix (eliminated_memory_toy_basins)
and the nearest separatrix point w. Variance of the quadrature along u = (w - z)/|w - z|:
    sigma_u^2 = Var(X_u),  X_u = (u* a + u a^dag) / 2   (1/4 for a coherent state),
so a Gaussian tail gives  Gamma ~ prefactor * exp(-d^2 / (2 sigma_u^2)),  d = |w - z|  (= exp(-2 d^2) for vacuum noise).

Usage: python scripts/eliminated_memory_toy_noise.py run    (results/eliminated_memory_toy_noise.pkl)
"""

import pathlib
import pickle
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eliminated_memory_stepping_stone as ss  # noqa: E402
import eliminated_memory_toy as t  # noqa: E402
import eliminated_memory_toy_basins as tb  # noqa: E402
import eliminated_memory_upturn as u  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "eliminated_memory_toy_noise.pkl"
N = 80
POINTS = {
    "Ha": {e: np.arange(3.0, 9.01, 1.0) for e in (0.7, 0.9, 1.1)},
    "det+Ha": {0.7: np.arange(3.0, 11.01, 0.5), 0.9: np.arange(3.0, 10.51, 0.5), 1.1: np.arange(3.0, 9.01, 0.5)},
    "plain": {0.9: np.arange(3.0, 9.01, 1.0)},
}


def point(name, eps, A):
    p = t.toy_params(A, eps, t.VARIANTS[name])
    H, L, a = t.toy_ops(p, N)
    jumps = [L, np.sqrt(p["kappa_1"]) * a]
    rho_ss = ss.steady_state(H, jumps)
    Lo, bo, oo = u.parity_liouvillian(H, jumps, odd=True)
    lam, V, W = u.slow_modes(Lo, k=2, want_vectors=True)
    R = u.unvec(V[:, 0], bo, oo, N)
    R = R + R.conj().T
    Lop = u.unvec(W[:, 0], bo, oo, N).conj().T
    Lop = Lop + Lop.conj().T
    fps = t.fixed_points(p)
    cat = tb.cat_of(fps)
    z = cat["z"]
    lz = u.husimi(Lop, np.array([z.real]), np.array([z.imag]))[0, 0].real
    Lop = Lop / lz  # committor: +1 at the + cat
    rho_p = rho_ss + R / np.trace(Lop @ R).real
    rho_p = (rho_p + rho_p.conj().T) / 2
    ma = np.trace(rho_p @ a)
    # covariance of (x, y), a = x + i y, symmetric ordering
    x, y = (a + a.conj().T) / 2, (a - a.conj().T) / 2j
    mx, my = np.trace(rho_p @ x).real, np.trace(rho_p @ y).real
    C = np.array([[np.trace(rho_p @ (x @ x)).real - mx**2, np.trace(rho_p @ (x @ y + y @ x)).real / 2 - mx * my],
                  [0.0, np.trace(rho_p @ (y @ y)).real - my**2]])
    C[1, 0] = C[0, 1]
    sep = tb.separatrix(p, 2.5 * abs(z) + 2)
    pts = np.concatenate(sep)
    i = np.argmin(np.abs(pts - z))
    w = pts[i]
    d = abs(w - z)
    uvec = np.array([(w - z).real, (w - z).imag]) / d
    var_u = uvec @ C @ uvec
    origin_saddle = not any(f["kind"] == "saddle" for f in fps)  # fixed_points excludes the origin
    return dict(rate=-lam[0].real, z=z, mean_a=ma, cov=C, d=d, w=w, var_u=var_u, var_max=np.linalg.eigvalsh(C).max(),
                min_eig_rho=np.linalg.eigvalsh(rho_p).min(), ev=cat["ev"], origin_saddle=origin_saddle, p=p)


def run():
    try:
        with open(OUT, "rb") as f:
            res = pickle.load(f)
    except FileNotFoundError:
        res = {}
    for name, rows in POINTS.items():
        for eps, alphas in rows.items():
            for A in alphas:
                k = (name, eps, round(float(A), 3))
                if k in res:
                    continue
                r = point(name, eps, k[2])
                res[k] = r
                print(f"{name:7s} eps {eps} a2 {k[2]:5.2f}: rate {r['rate']:.2e}  |<a>_+ - z| {abs(r['mean_a'] - r['z']):.2f}  "
                      f"d {r['d']:.3f}  var_u {r['var_u']:.3f}  var_max {r['var_max']:.3f}  d^2/2var {r['d'] ** 2 / (2 * r['var_u']):.2f}"
                      f"  lnG {np.log(r['rate']):.2f}  min eig rho+ {r['min_eig_rho']:.1e}  origin saddle {r['origin_saddle']}",
                      flush=True)
                with open(OUT, "wb") as f:
                    pickle.dump(res, f)


if __name__ == "__main__":
    run()
