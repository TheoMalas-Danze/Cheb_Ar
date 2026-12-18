"""CPU checks of the host-side parts of ``pipeline/satellite.py``.

The two tasks need the GPU propagator. What does not is checked here:

* :func:`gaussian_state` reproduces the closure's moments (``<a>``,
  ``sigma2 = <da da^dag>``, ``sigma2_tilde = <da^2>``), is a state, reduces to
  a coherent state for ``sigma2 = 1``, ``sigma2_tilde = 0``, and refuses
  unphysical moments;
* :func:`gaussian_state_two_mode` reproduces all eight moments of a correlated
  two-mode state (the satellite's second moments, smaller means), equals the
  product of one-mode states when ``c = d = 0``, and refuses correlations no
  state has;
* the partial traces of ``_reduced`` against ``np.kron``, and ``_align_phase``
  on a Hermitian matrix times a phase;
* :func:`converge_slow_modes` on a dense non-normal matrix with a slow cluster
  (a real eigenvalue, a complex pair, two more real ones) above a bulk: the
  wanted eigenvalues and eigenvectors against ``np.linalg.eig``.

    PYTHONPATH=src:../dynamiqs JAX_PLATFORMS=cpu python tests/test_satellite_cpu.py
"""

import numpy as np
from scipy.special import gammaln

import jax

jax.config.update("jax_enable_x64", True)

from floquet_lindblad.pipeline.satellite import (  # noqa: E402
    _align_phase,
    _reduced,
    converge_slow_modes,
    gaussian_state,
    gaussian_state_two_mode,
)
from floquet_lindblad.solvers.krylov_schur import KrylovSchurLindblad  # noqa: E402


def moments(rho):
    """``<a>``, ``<da da^dag>`` and ``<da^2>`` of a Fock-basis state."""
    n = rho.shape[0]
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    mu = np.trace(rho @ a)
    nn = np.trace(rho @ a.conj().T @ a).real - abs(mu) ** 2
    a2 = np.trace(rho @ a @ a) - mu**2
    return mu, nn + 1, a2


def main_gaussian():
    mu, s2, s2t = -2.42 + 2.69j, 3.98, 1.5 * np.exp(0.7j)
    rho, lost = gaussian_state(mu, s2, s2t, n_cut=250)
    mu_c, s2_c, s2t_c = moments(rho)
    ev = np.linalg.eigvalsh(rho)
    print(f"Gaussian: lost {lost:.1e}, trace {np.trace(rho).real:.12f}, eig_min {ev.min():+.1e}")
    print(f"  <a>      {mu_c:.10f} (want {mu})")
    print(f"  sigma2   {s2_c:.10f} (want {s2})")
    print(f"  sigma2~  {s2t_c:.10f} (want {s2t:.10f})")
    assert lost < 1e-12 and ev.min() > -1e-12
    assert abs(mu_c - mu) < 1e-9 and abs(s2_c - s2) < 1e-9 and abs(s2t_c - s2t) < 1e-9

    beta = 1.1 - 0.4j
    rho, _ = gaussian_state(beta, 1.0, 0.0, n_cut=60)
    n = np.arange(60)
    coh = np.exp(-abs(beta) ** 2 / 2 + n * np.log(beta) - 0.5 * gammaln(n + 1))
    err = np.abs(rho - np.outer(coh, coh.conj())).max()
    print(f"coherent limit: max error {err:.1e}")
    assert err < 1e-12

    try:
        gaussian_state(0.0, 1.5, 1.0, n_cut=40)  # (sigma2 - 1) sigma2 = 0.75 < |sigma2_tilde|^2 = 1
    except ValueError as exc:
        print(f"unphysical moments refused: {exc}")
    else:
        raise AssertionError("unphysical moments accepted")


# The satellite's second moments (SATELLITE_RUN_VALUES.json), with smaller means for a small box.
TWO_MODE = dict(mu_a=1.5 - 1.0j, mu_b=0.3 - 0.6j, sigma2_a=1.9874480047854153,
                sigma2_tilde_a=0.2212985853131272 + 0.8377640499601715j, sigma2_b=1.5163223389632012,
                sigma2_tilde_b=0.5178149406597116 + 0.38413001947300107j,
                c=-0.08049884444051136 - 0.6701756503785377j, d=-0.4271982361958117 - 0.2434263496093581j)


def two_mode_moments(rho, n_a, n_b):
    """The eight moments of :func:`gaussian_state_two_mode`'s arguments, read back from a state."""
    a = np.kron(np.diag(np.sqrt(np.arange(1, n_a)), 1), np.eye(n_b))
    b = np.kron(np.eye(n_a), np.diag(np.sqrt(np.arange(1, n_b)), 1))
    E = lambda X: np.trace(rho @ X)  # noqa: E731
    ma, mb = E(a), E(b)
    return dict(mu_a=ma, mu_b=mb, sigma2_a=E(a.conj().T @ a).real - abs(ma) ** 2 + 1, sigma2_tilde_a=E(a @ a) - ma**2,
                sigma2_b=E(b.conj().T @ b).real - abs(mb) ** 2 + 1, sigma2_tilde_b=E(b @ b) - mb**2,
                c=E(a @ b) - ma * mb, d=E(a @ b.conj().T) - ma * np.conj(mb))


def main_two_mode():
    n_a, n_b = 60, 40  # (40, 24) leaves 6e-7 in the top levels
    rho, lost, info = gaussian_state_two_mode(**TWO_MODE, n_a=n_a, n_b=n_b, n_big_a=100, n_big_b=60, p_min=1e-14)
    m = two_mode_moments(rho, n_a, n_b)
    err = max(abs(m[k] - TWO_MODE[k]) for k in m)
    ev = np.linalg.eigvalsh(rho)
    print(f"two-mode Gaussian: nu {np.round(info['nu'], 6)}, purity {info['purity']:.4f} (state {np.vdot(rho, rho).real:.4f}), "
          f"lost {lost:.1e}, eig_min {ev.min():+.1e}, worst moment error {err:.1e}")
    assert lost < 1e-9 and ev.min() > -1e-12 and err < 1e-7
    assert abs(np.vdot(rho, rho).real - info["purity"]) < 1e-8

    prod = dict(TWO_MODE, c=0, d=0)
    rho, _, _ = gaussian_state_two_mode(**prod, n_a=n_a, n_b=n_b, n_big_a=100, n_big_b=60, p_min=1e-14)
    ra, _ = gaussian_state(prod["mu_a"], prod["sigma2_a"], prod["sigma2_tilde_a"], n_cut=n_a)
    rb, _ = gaussian_state(prod["mu_b"], prod["sigma2_b"], prod["sigma2_tilde_b"], n_cut=n_b)
    err = np.abs(rho - np.kron(ra, rb)).max()
    print(f"two-mode, c = d = 0: max |rho - kron(rho_a, rho_b)| {err:.1e}")
    assert err < 1e-10

    try:
        gaussian_state_two_mode(**dict(TWO_MODE, c=1.5), n_a=10, n_b=10, n_big_a=20, n_big_b=20)
    except ValueError as exc:
        print(f"unphysical correlations refused: {exc}")
    else:
        raise AssertionError("unphysical correlations accepted")


def main_reduced():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    ra, rb = _reduced(np.kron(A, B), 5, 3)
    err = max(np.abs(ra - np.trace(B) * A).max(), np.abs(rb - np.trace(A) * B).max())
    H = A + A.conj().T
    Hp, defect = _align_phase(np.exp(0.9j) * H)
    sign_err = min(np.abs(Hp - H).max(), np.abs(Hp + H).max())
    print(f"partial traces: max error {err:.1e}; phase alignment: error {sign_err:.1e}, defect {defect:.1e}")
    assert err < 1e-12 and sign_err < 1e-12 and defect < 1e-12


def main_slow_modes():
    rng = np.random.default_rng(2)
    n = 300
    slow = np.array([0.9995, 0.995 + 0.003j, 0.995 - 0.003j, 0.99, 0.985])
    bulk = 0.7 * np.sqrt(rng.uniform(size=n - len(slow))) * np.exp(2j * np.pi * rng.uniform(size=n - len(slow)))
    lam = np.concatenate([slow, bulk])
    S = np.eye(n) + 0.3 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(n)
    A = S @ np.diag(lam) @ np.linalg.inv(S)
    Aj = jax.numpy.asarray(A)
    solver = KrylovSchurLindblad.from_operator(lambda v: Aj @ v, n)
    x0 = rng.normal(size=n) + 1j * rng.normal(size=n)
    out = converge_slow_modes(solver, x0, m=30, k=12, n_want=5, res_tol=1e-10, max_cycles=60, log=None)

    w, X = np.linalg.eig(A)
    order = np.argsort(-np.abs(w))[:5]
    print(f"slow modes: converged {out['converged']} after {out['n_apply']} applications, {out['n_cycles']} cycles")
    worst_val = worst_vec = 0.0
    for th, rr, v in zip(out["theta"], out["res_rel"], out["vectors"]):
        j = order[np.argmin(np.abs(w[order] - th))]
        x = X[:, j] / np.linalg.norm(X[:, j])
        overlap = abs(np.vdot(x, np.asarray(v)))
        worst_val, worst_vec = max(worst_val, abs(th - w[j])), max(worst_vec, 1 - overlap)
        print(f"  theta {th:.10f}  exact {w[j]:.10f}  res_rel {rr:.1e}  1 - |<x, v>| {1 - overlap:.1e}")
    found = sorted(np.round(out["theta"], 8), key=lambda z: (z.real, z.imag))
    assert out["converged"]
    assert np.allclose(found, sorted(np.round(slow, 8), key=lambda z: (z.real, z.imag)), atol=1e-8)
    assert worst_val < 1e-9 and worst_vec < 1e-9


def main():
    main_gaussian()
    main_two_mode()
    main_reduced()
    main_slow_modes()
    print("all satellite checks passed")


if __name__ == "__main__":
    main()
