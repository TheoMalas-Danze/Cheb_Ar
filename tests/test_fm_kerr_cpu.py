"""CPU checks of the FM-driven Kerr model and its Krylov-Schur pipeline (``docs/fm_kerr.md``).

A single mode at small ``n_max`` is cheap enough for jax on CPU, so unlike the
ATS pipelines this one runs end to end here. Checked against the numpy dense
one-period map of ``models/fm_kerr.py``:

1. the dense Magnus map converges in its step count, and frames ``"a"`` and
   ``"b"`` give the same map (they coincide at ``t = T``);
2. ``solve_point_fm_kerr`` in frame ``"a"`` reproduces the dense slowest
   eigenvalue; frame ``"b"`` gives the same; a two-period block gives ``mu**2``
   and the same ``Gamma``;
3. ``A = 0``: the slowest mode is a complex pair, which the ``"LM"`` target
   finds and ``"LR"`` would miss (``docs/fm_kerr.md`` §4), and it matches
   ``exp(lambda T)`` of the static Liouvillian;
4. the lab-frame trajectory equals the frame-``"a"`` one mapped through
   ``U(t) = exp(-i theta(t) n)``.

Needs the patched dynamiqs checkout on the path (it imports on CPU):

    PYTHONPATH=../dynamiqs:src JAX_PLATFORMS=cpu python tests/test_fm_kerr_cpu.py

About 30 s.
"""

import numpy as np

import dynamiqs as dq

from floquet_lindblad.models import fm_kerr as fk
from floquet_lindblad.pipeline.fm_kerr import lab_frame_check_fm_kerr, solve_point_fm_kerr

dq.set_progress_meter(False)

N = 7  # far too small for the physics; enough to compare two codes on the same truncation
KS = dict(require_gpu=False, m=20, k=6, max_cycles=12, rtol_loop=1e-8, atol_loop=1e-9,
          rtol_final=1e-10, atol_final=1e-11, res_tol=1e-8, res_tol_loop=1e-6, n_blocks_final=3)


def nearest(mu, ref):
    return float(np.min(np.abs(np.asarray(ref) - mu)))


def main_dense():
    mu_250, _ = fk.spectrum(fk.dense_propagator(N, "a", steps_per_period=250))
    mu_1000, _ = fk.spectrum(fk.dense_propagator(N, "a", steps_per_period=1000))
    mu_b, _ = fk.spectrum(fk.dense_propagator(N, "b", steps_per_period=2000))
    conv = max(nearest(z, mu_1000) for z in mu_250[:10])
    ab = max(nearest(z, mu_1000) for z in mu_b[:10])
    print(f"[dense] 250 vs 1000 steps: {conv:.1e} | frame b vs a: {ab:.1e}")
    assert conv < 1e-7 and ab < 1e-7
    assert abs(mu_1000[0] - 1) < 1e-10  # trace preserving
    return mu_1000


def main_pipeline(mu_dense):
    ra = solve_point_fm_kerr(n_max=N, frame="a", **KS)
    rb = solve_point_fm_kerr(n_max=N, frame="b", **KS)
    r2 = solve_point_fm_kerr(n_max=N, frame="a", n_periods=2, **KS)
    print(f"[ks] a: mu = {ra['mu']:.10f} (dense {mu_dense[1]:.10f}), b: {rb['mu']:.10f}, "
          f"2T: {r2['mu']:.10f} vs mu_a^2 = {ra['mu'] ** 2:.10f}")
    assert ra["converged"] and rb["converged"] and r2["converged"]
    assert abs(ra["mu"] - mu_dense[1]) < 1e-7
    assert abs(rb["mu"] - ra["mu"]) < 1e-6
    assert abs(r2["mu"] - ra["mu"] ** 2) < 1e-7
    assert abs(r2["Gamma"] / ra["Gamma"] - 1) < 1e-6
    assert abs(ra["Gamma_RQ_n"] / ra["Gamma"] - 1) < 1e-6


def main_static():
    r = solve_point_fm_kerr(n_max=N, frame="a", phys={"A": 0.0}, **KS)
    T = fk.fm_kerr_params()["T_mod"]
    lam = np.linalg.eigvals(fk.static_liouvillian(N))
    lam = lam[np.argsort(-lam.real)][1:]  # drop the steady state
    mu_static = np.exp(lam * T)
    slowest = mu_static[np.argmax(np.abs(mu_static))]
    largest_real = mu_static[np.argmax(mu_static.real)]
    print(f"[A=0] mu = {r['mu']:.10f}, static slowest {slowest:.10f}; largest Re would be {largest_real:.6f}")
    assert r["converged"]
    assert abs(abs(r["mu"]) - abs(slowest)) < 1e-8 and abs(r["mu"].imag) > 0.1  # a complex pair
    assert nearest(r["mu"], [slowest, np.conj(slowest)]) < 1e-8
    assert abs(largest_real - slowest) > 0.1  # "LR" would have returned another mode


def main_lab():
    c = lab_frame_check_fm_kerr(n_max=N, n_periods=1, n_save_per_period=4, rtol=1e-9, atol=1e-10)
    print(f"[lab] max ||rho_lab - U rho_I U^dag|| = {c['dist_frame'].max():.1e}, "
          f"without U at t = T: {c['dist_no_frame_strob'][-1]:.2f}")
    assert c["dist_frame"].max() < 1e-6
    assert c["dist_no_frame_strob"][-1] > 0.1  # w_0 T is not a multiple of 2 pi


if __name__ == "__main__":
    mu = main_dense()
    main_pipeline(mu)
    main_static()
    main_lab()
    print("all fm_kerr CPU checks passed")
