"""CPU checks of the two-well memory basis (``models.two_well``), off the cluster.

1. **The basis.** Orthonormal columns of definite parity, ``K`` eigenvalues
   ascending, the zero doublet spanning the cats ``|±β⟩``.
2. **Projection = change of basis when nothing is dropped.** With every state
   kept (``n_states = n_big``), the projected Hamiltonian has the spectrum of
   the Fock one at ``n_a = n_big``: ``polynomial_matrix(memory_basis=P)`` is
   ``P† (...) P`` and nothing else.
3. **Monomials are projected, not multiplied.** ``a†a`` in the basis is
   ``P† a†a P``, not ``(P† a P)† (P† a P)``.
4. **The builder.** ``TwoWellPolynomialLindbladian`` returns a Hermitian ``H``
   of dimension ``n_states n_b``, its jump operators, the basis diagnostics,
   and raises when ``n_big`` is too small.
5. **Joint basis: applying ``G`` term by term** (``_apply_terms``, no big
   matrix) equals the dense ``polynomial_matrix``, and so does its adjoint.
6. **Joint basis: the states.** Orthonormal, of definite memory parity,
   alternating even/odd, phase convention, reproducible after a cache clear,
   ``G† G`` ascending per parity, zero modes = dark states of the ideal model.
7. **Joint basis keeping all of S0 = change of basis.** The Lindbladian's
   spectrum (dense superoperator, tiny model) is the product-basis one.
8. **Joint builder.** ``n_b = 1``, dims ``(k, 1)``, Hermitian ``H``, the
   diagnostics in ``params``; refuses ``n_b != 1``, a cut through a
   near-degenerate pair, and a parity-mixing model.

Run with the workspace pixi python:

    PYTHONPATH=src JAX_PLATFORMS=cpu python tests/test_two_well.py
"""

import sys
import types

import numpy as np

try:
    import dynamiqs  # noqa: F401
except ModuleNotFoundError:  # the builder only needs asqarray: keep the matrix
    _stub = types.ModuleType("dynamiqs")
    _stub.asqarray = lambda x, dims=None: np.asarray(x)
    _stub.set_precision = lambda *_args, **_kwargs: None
    sys.modules["dynamiqs"] = _stub

from floquet_lindblad.models.polynomial import PolynomialLindbladian, _ladder, polynomial_matrix  # noqa: E402
from floquet_lindblad.models.two_well import (  # noqa: E402
    JointPolynomialLindbladian,
    TwoWellPolynomialLindbladian,
    _apply_terms,
    _joint_spectrum,
    joint_basis,
    two_well_basis,
)

BETA_SQ = -4.1 + 0.3j  # off-axis on purpose: nothing may assume a real or imaginary beta


def coherent(beta, n):
    k = np.arange(n)
    logfact = np.cumsum(np.log(np.maximum(k, 1)))
    c = np.exp(-abs(beta) ** 2 / 2 + k * np.log(beta + 0j) - logfact / 2)
    return c / np.linalg.norm(c)


def main_basis(n_states=12, n_big=90):
    P, mu = two_well_basis(n_states, BETA_SQ, n_big)
    ortho = np.abs(P.conj().T @ P - np.eye(n_states)).max()
    parity = (np.abs(P[0::2]) ** 2).sum(axis=0)  # 1 (even) or 0 (odd) for each column
    mixed = np.minimum(parity, 1 - parity).max()
    beta = np.sqrt(BETA_SQ)
    cat_out = max(1 - np.linalg.norm(P[:, :2].conj().T @ coherent(s * beta, n_big)) ** 2 for s in (1, -1))
    print(f"1. basis ({n_states} of {n_big}): |P†P - 1| = {ortho:.1e}, parity mixing = {mixed:.1e}, "
          f"mu = {mu[:4].round(6)} ..., cats outside the zero doublet: {cat_out:.1e}")
    assert ortho < 1e-12 and mixed < 1e-12
    assert np.all(np.diff(mu) >= -1e-12) and abs(mu[0]) < 1e-9 and abs(mu[1]) < 1e-9 and mu[2] > 1
    assert cat_out < 1e-12
    # phase convention: largest component of each state real positive; real basis for real beta_sq
    top = P[np.abs(P).argmax(axis=0), np.arange(n_states)]
    P_real, _ = two_well_basis(n_states, -4.1 + 0j, n_big)
    print(f"   phases: max |arg(top component)| = {np.abs(np.angle(top)).max():.1e}, "
          f"real beta_sq -> max |Im P| = {np.abs(P_real.imag).max():.1e}")
    assert np.abs(np.angle(top)).max() < 1e-12 and np.abs(P_real.imag).max() == 0
    # order: even first, alternating (the zero doublet's two K differ only by rounding)
    assert np.allclose(parity, np.arange(n_states) % 2 == 0, atol=1e-12)


def sample_terms(g=0.056, eps=0.46, D_a=-0.0026):
    return {(2, 0, 0, 1): g, (0, 2, 1, 0): g, (0, 0, 1, 0): eps / 2, (0, 0, 0, 1): eps / 2,
            (1, 1, 0, 0): D_a, (1, 1, 1, 1): 0.01, (2, 2, 0, 0): -0.003}


def main_full_basis(n_big=30, n_b=4):
    P, _ = two_well_basis(n_big, BETA_SQ, n_big)
    H_fock = polynomial_matrix(sample_terms(), n_big, n_b)
    H_well = polynomial_matrix(sample_terms(), n_big, n_b, memory_basis=P)
    err = np.abs(np.linalg.eigvalsh(H_fock) - np.linalg.eigvalsh(H_well)).max() / np.abs(H_fock).max()
    print(f"2. all {n_big} states kept: spectra of H (Fock vs two-well) differ by {err:.1e} (relative)")
    assert err < 1e-12


def main_monomials(n_states=10, n_big=80):
    P, _ = two_well_basis(n_states, BETA_SQ, n_big)
    a = _ladder(n_big)
    n_proj = polynomial_matrix({(1, 1, 0, 0): 1.0}, n_states, 1, memory_basis=P)
    a_proj = polynomial_matrix({(0, 1, 0, 0): 1.0}, n_states, 1, memory_basis=P)
    exact = np.abs(n_proj - P.conj().T @ a.T @ a @ P).max()
    product = np.abs(n_proj - a_proj.conj().T @ a_proj).max()
    print(f"3. a†a: |projected - P† a†a P| = {exact:.1e}; differs from the product of projected a by {product:.1e}")
    assert exact < 1e-12 and product > 1e-3


def main_builder(n_states=10, n_b=4):
    params = dict(alpha_sq=4.0, epsilon_p=0.1, kappa_b=0.48)
    poly = PolynomialLindbladian(terms=tuple(sorted(sample_terms().items())),
                                 jumps=((1e-4, "a", (((0, 1, 0, 0), 1.0),)), (0.48, "b", (((0, 0, 0, 1), 1.0),))),
                                 params=params, T_block=1.0, name="sample")
    model = TwoWellPolynomialLindbladian.from_polynomial(poly, beta_sq=BETA_SQ, n_big=90)
    lind = model(n_a=n_states, n_b=n_b, **params)
    H = np.asarray(lind.H)
    herm = np.abs(H - H.conj().T).max()
    p = lind.params
    print(f"4. builder '{model.__name__}': H {H.shape}, |H - H†| = {herm:.1e}, {len(lind.jump_ops)} jumps, "
          f"mu last/next = {p['two_well_mu_last']:.1f} / {p['two_well_mu_next']:.1f}, "
          f"top weight = {p['two_well_top_weight']:.0e}")
    assert H.shape == (n_states * n_b,) * 2 and herm < 1e-14 and len(lind.jump_ops) == 2
    assert lind.V is None and p["two_well_mu_next"] > p["two_well_mu_last"]
    small = TwoWellPolynomialLindbladian.from_polynomial(poly, beta_sq=BETA_SQ, n_big=24)
    try:
        small(n_a=n_states, n_b=n_b, **params)
    except ValueError as exc:
        print(f"   n_big = 24 refused: {exc}")
    else:
        raise AssertionError("n_big = 24 should be too small")


IDEAL_G, IDEAL_EPS = 0.056, 0.46  # ideal model: dark states at a² = -eps / (2 g)
IDEAL_TERMS = ((((2, 0, 0, 1), IDEAL_G), ((0, 2, 1, 0), IDEAL_G), ((0, 0, 1, 0), IDEAL_EPS / 2),
                ((0, 0, 0, 1), IDEAL_EPS / 2)))
IDEAL_JUMPS = ((0.48, "b", (((0, 0, 0, 1), 1.0),)),)
FULL_TERMS = tuple(sorted(sample_terms().items()))
FULL_JUMPS = ((1e-3, "a", (((0, 1, 0, 0), 1.0),)), (0.48, "b", (((0, 0, 0, 1), 1.0),)),
              (2e-4, "a†a", (((1, 1, 0, 0), 1.0),)), (3e-4, "a b†", (((0, 1, 1, 0), 1.0),)))


def main_apply_terms(n1=12, n2=5):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n1 * n2, 7)) + 1j * rng.normal(size=(n1 * n2, 7))
    terms = FULL_TERMS + (((0, 1, 1, 0), 0.3 + 0.2j),)  # a non-Hermitian, complex term too
    dense = polynomial_matrix(terms, n1, n2)
    err = np.abs(_apply_terms(terms, X, n1, n2) - dense @ X).max()
    err_adj = np.abs(_apply_terms(terms, X, n1, n2, adjoint=True) - dense.conj().T @ X).max()
    print(f"5. _apply_terms vs polynomial_matrix: {err:.1e}, adjoint {err_adj:.1e}")
    assert err < 1e-12 and err_adj < 1e-12


def main_joint_states(k=16, n_mem=10, n_buf=5):
    beta_sq = -IDEAL_EPS / (2 * IDEAL_G)
    Q, w, info = joint_basis(k, IDEAL_TERMS, IDEAL_JUMPS, beta_sq, n_mem, n_buf, n_big=90)
    ortho = np.abs(Q.conj().T @ Q - np.eye(k)).max()
    mem_even = (np.abs(Q.reshape(n_mem, n_buf, k)[0::2]) ** 2).sum(axis=(0, 1))
    order_ok = np.allclose(mem_even, np.arange(k) % 2 == 0, atol=1e-12)
    top = Q[np.abs(Q).argmax(axis=0), np.arange(k)]
    _joint_spectrum.cache_clear()
    Q2, _, _ = joint_basis(k, IDEAL_TERMS, IDEAL_JUMPS, beta_sq, n_mem, n_buf, n_big=90)
    # dark states: the two-well cat doublet x buffer vacuum = S0 states 0 (even) and n_buf (odd)
    dark = np.zeros((n_mem * n_buf, 2)); dark[0, 0] = dark[n_buf, 1] = 1
    dark_out = 1 - np.linalg.norm(Q[:, :2].conj().T @ dark) ** 2 / 2
    print(f"6. joint states ({k} of {n_mem} x {n_buf}): |Q†Q - 1| = {ortho:.1e}, parity order ok: {order_ok}, "
          f"max |arg top| = {np.abs(np.angle(top)).max():.1e}, rebuilt identical: {np.array_equal(Q, Q2)}, "
          f"G†G[:4] = {w[:4].round(8)}, dark states outside the zero modes: {dark_out:.1e}, {info}")
    assert ortho < 1e-12 and order_ok and np.abs(np.angle(top)).max() < 1e-12 and np.array_equal(Q, Q2)
    assert np.all(np.diff(w[0::2]) >= 0) and np.all(np.diff(w[1::2]) >= 0)
    assert abs(w[0]) < 1e-12 and abs(w[1]) < 1e-12 and dark_out < 1e-12


def superoperator(H, Js):
    n = H.shape[0]; I = np.eye(n)
    S = -1j * (np.kron(I, H) - np.kron(H.T, I))
    for J in Js:
        JdJ = J.conj().T @ J
        S += np.kron(J.conj(), J) - 0.5 * np.kron(I, JdJ) - 0.5 * np.kron(JdJ.T, I)
    return S


def main_joint_full(n_mem=6, n_buf=3):
    beta_sq = -4.0
    params = dict(alpha_sq=4.0, epsilon_p=0.1, kappa_b=0.48)
    poly = PolynomialLindbladian(terms=FULL_TERMS, jumps=FULL_JUMPS, params=params, T_block=1.0, name="sample")
    P, _ = two_well_basis(n_mem, beta_sq, 90)
    H0 = polynomial_matrix(FULL_TERMS, n_mem, n_buf, memory_basis=P)
    J0 = [np.sqrt(r) * polynomial_matrix(t, n_mem, n_buf, memory_basis=P) for r, _, t in FULL_JUMPS]
    model = JointPolynomialLindbladian.from_polynomial(poly, beta_sq=beta_sq, n_mem=n_mem, n_buf=n_buf,
                                                       n_big=90)
    lind = model(n_a=n_mem * n_buf, n_b=1, **params)
    H1 = np.asarray(lind.H); J1 = [np.asarray(J) for J in lind.jump_ops]
    ev0 = np.linalg.eigvals(superoperator(H0, J0))
    ev1 = np.linalg.eigvals(superoperator(H1, J1))
    # nearest-neighbour match both ways (a sort can pair complex-conjugate partners wrongly)
    d = np.abs(ev0[:, None] - ev1[None, :])
    err = max(d.min(axis=1).max(), d.min(axis=0).max()) / np.abs(ev0).max()
    print(f"7. all of S0 ({n_mem} x {n_buf}) kept: Liouvillian spectra (product vs joint) differ by {err:.1e} (relative)")
    assert err < 1e-10


def main_joint_builder(k=20):
    # shaped like sympy_simple: drive + exchange + detuning, the four jumps (the Kerr of
    # sample_terms would need a larger S0 at this k: the edge guard refuses it)
    params = dict(alpha_sq=4.0, epsilon_p=0.1, kappa_b=0.48)
    terms = IDEAL_TERMS + (((1, 1, 0, 0), -0.0026),)
    poly = PolynomialLindbladian(terms=terms, jumps=FULL_JUMPS, params=params, T_block=1.0, name="sample")
    model = JointPolynomialLindbladian.from_polynomial(poly, beta_sq=-IDEAL_EPS / (2 * IDEAL_G), n_mem=16,
                                                       n_buf=8, n_big=90)
    lind = model(n_a=k, n_b=1, **params)
    H = np.asarray(lind.H); p = lind.params
    print(f"8. joint builder '{model.__name__}': H {H.shape}, |H - H†| = {np.abs(H - H.conj().T).max():.1e}, "
          f"{len(lind.jump_ops)} jumps, edge {p['joint_edge_weight']:.0e} ({p['joint_n_edge_states']} states), "
          f"cut gap {p['joint_cut_gap']:.1e}, "
          f"G†G last/next {p['joint_K_last']:.2e} / {p['joint_K_next']:.2e}")
    assert H.shape == (k, k) and np.abs(H - H.conj().T).max() < 1e-14 and len(lind.jump_ops) == 4 and lind.V is None
    assert all(isinstance(v, (int, float)) for v in p.values() if not isinstance(v, complex))
    refusals = {
        "n_b != 1": lambda: model(n_a=k, n_b=2, **params),
        "near-degenerate cut": lambda: JointPolynomialLindbladian.from_polynomial(
            poly, beta_sq=-IDEAL_EPS / (2 * IDEAL_G), n_mem=16, n_buf=8, n_big=90, min_cut_gap=1.0)(
            n_a=k, n_b=1, **params),
        "parity mixing": lambda: JointPolynomialLindbladian.from_polynomial(
            PolynomialLindbladian(terms=terms + (((1, 0, 0, 0), 0.01), ((0, 1, 0, 0), 0.01)),
                                  jumps=FULL_JUMPS, params=params, T_block=1.0, name="odd"),
            beta_sq=-4.1, n_mem=16, n_buf=8, n_big=90)(n_a=k, n_b=1, **params),
    }
    for what, call in refusals.items():
        try:
            call()
        except ValueError as exc:
            print(f"   refused ({what}): {exc}")
        else:
            raise AssertionError(f"should refuse: {what}")


def main():
    main_basis()
    main_full_basis()
    main_monomials()
    main_builder()
    main_apply_terms()
    main_joint_states()
    main_joint_full()
    main_joint_builder()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
