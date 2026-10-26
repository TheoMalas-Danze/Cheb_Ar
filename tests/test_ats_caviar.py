"""CPU checks of the Caviar effective model, off the cluster.

``floquet_lindblad.models.ats_caviar`` maps the full-ATS model onto Caviar and
reads back its static RWA Hamiltonian. Caviar runs on CPU in well under a
second at these orders, so the mapping is checked here, in four steps:

1. **The sympy RWA is reproduced.** The cubic model at RWA order 2 is the
   model of ``notebooks/sympy_rwa_ats.ipynb``; every coefficient of that
   notebook (g, D_a, D_b, K_a, K_b, chi, eps_2, the drive) must come back to
   ~1e-9 relative, and nothing else but a constant.
2. **The junction mapping.** The full ``sin(X) - X`` term at order 1 is the
   time average of the Josephson term: the three-wave coupling is the cubic
   one times the normal-ordering factor ``exp(-(phi_a² + phi_b²)/2)``, every
   other kept product is at zero harmonic (or is the drive), and the linear
   part of ``sin`` does not survive.
3. **The detuning convention.** ``shift_a``, ``shift_b`` move the ``a†a``,
   ``b†b`` coefficients by ``-shift D`` (bare frequency below the frame, as in
   ``build_ats_hamiltonian_interaction_detuned``).
4. **Hermiticity** of every returned model.
5. **The dressing convention.** ``e^{-iS} b e^{iS}`` built here from Caviar's
   generators, plus its conjugate, must equal Caviar's own dressed ``b + b†``
   (``rwa_with_rotating_operators``): that fixes the sign and the factor ``i``
   of the frame change, which Caviar does not document.
6. **The polynomial builder.** ``models.polynomial.polynomial_matrix`` on the
   sympy-model coefficients equals the RWA notebooks' Hamiltonian, built term
   by term from the truncated ladder matrices.

Run with the workspace pixi python:

    PYTHONPATH=src JAX_PLATFORMS=cpu python tests/test_ats_caviar.py
"""

import sys
import types

import numpy as np

# `floquet_lindblad.models.ats` calls `dynamiqs.set_precision` at import time
# and nothing else is needed here; without the GPU stack a stub is enough.
try:
    import dynamiqs  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("dynamiqs")
    _stub.set_precision = lambda *_args, **_kwargs: None
    sys.modules["dynamiqs"] = _stub

from floquet_lindblad.models.ats import PHI_A, PHI_B, W_A  # noqa: E402
import caviar as cv  # noqa: E402

from floquet_lindblad.models import ats_caviar  # noqa: E402
from floquet_lindblad.models.ats_caviar import (  # noqa: E402
    NAMED_TERMS,
    dressed_operators,
    effective_hamiltonian,
    effective_lindbladian,
    term_label,
)
from floquet_lindblad.models.polynomial import polynomial_matrix  # noqa: E402

ALPHA_SQ = 3.0
EPS_P = 0.1


def sympy_coefficients(params, phi_a=PHI_A, phi_b=PHI_B):
    """Second-order coefficients of ``notebooks/sympy_rwa_ats.ipynb``, by name."""
    g, eps_d, Om = params["g"], params["epsilon_d"], params["w_d"] / 2
    pa2, pb2 = phi_a**2, phi_b**2
    K_a = g**2 * (40 * pa2 + 27 * pb2) / (6 * Om * pb2)
    K_b = 2 * g**2 * pb2 * (58 * pa2 + 25 * pb2) / (15 * Om * pa2**2)
    chi = g**2 * (135 * pa2 + 92 * pb2) / (15 * Om * pa2)
    return {
        "g": g,
        "drive": eps_d / 2,
        "D_a": params["D_a"],
        "D_b": params["D_b"],
        "minus_K_a_half": -K_a / 2,
        "minus_K_b_half": -K_b / 2,
        "minus_chi": -chi,
        "eps_2": -eps_d * g / (8 * Om),
    }


def check_hermitian(terms, tol=1e-12):
    scale = max(abs(c) for c in terms.values())
    for (m, n, p, q), c in terms.items():
        c_dag = terms.get((n, m, q, p), 0)
        assert abs(c - np.conj(c_dag)) < tol * scale, (term_label((m, n, p, q)), c, c_dag)


def main_sympy():
    terms, params = effective_hamiltonian(
        expansion=3, rwa_order=2, nonlinearity="cubic", alpha_sq=ALPHA_SQ, epsilon_p=EPS_P
    )
    check_hermitian(terms)
    ref = sympy_coefficients(params)
    print(f"1. cubic model, RWA order 2 vs sympy (alpha_sq={ALPHA_SQ}, eps_p={EPS_P}), rad/ns")
    print(f"   {'term':>16} {'caviar':>14} {'sympy':>14} {'rel. diff':>9}")
    for name, key in NAMED_TERMS.items():
        c = terms[key]
        rel = abs(c - ref[name]) / abs(ref[name])
        print(f"   {name:>16} {c.real:14.6e} {ref[name]:14.6e} {rel:9.1e}")
        assert abs(c.imag) < 1e-12 * abs(ref[name]), (name, c)
        assert rel < 1e-9, (name, c, ref[name])
    # nothing beyond the sympy terms, their conjugates and a constant
    expected = set(NAMED_TERMS.values())
    expected |= {(n, m, q, p) for (m, n, p, q) in expected} | {(0, 0, 0, 0)}
    extra = set(terms) - expected
    assert not extra, [term_label(k) for k in extra]


def main_junction():
    terms, params = effective_hamiltonian(
        expansion=5, rwa_order=1, nonlinearity="full", alpha_sq=ALPHA_SQ, epsilon_p=EPS_P
    )
    check_hermitian(terms)
    no_factor = np.exp(-(PHI_A**2 + PHI_B**2) / 2)
    g = terms[NAMED_TERMS["g"]].real
    print(f"\n2. full sin(X) - X, expansion 5, RWA order 1: g = {g:.10f} rad/ns, "
          f"g_cubic * exp(-sigma²/2) = {params['g'] * no_factor:.10f}")
    assert abs(g - params["g"] * no_factor) < 1e-10 * params["g"], (g, params["g"] * no_factor)
    drive = terms[NAMED_TERMS["drive"]].real
    assert abs(drive - params["epsilon_d"] / 2) < 1e-12 * drive, drive
    # time average of the expansion-5 junction: only products at zero harmonic
    # (a at 1, b at 2 in units of w_d/2) survive, plus the drive b, b†, static
    # through its own e^{-i w_d t}; the linear part of sin must not survive
    drive_keys = {NAMED_TERMS["drive"], (0, 0, 0, 1)}
    for key in set(terms) - drive_keys:
        m, n, p, q = key
        resonant = (m - n) + 2 * (p - q) == 0
        assert resonant, f"non-resonant term {term_label(key)} at order 1"
    assert (1, 0, 0, 0) not in terms and (0, 1, 0, 0) not in terms
    # even-degree products only from cos(-pi/2) != 0 in floating point: ~1e-16
    for key, c in terms.items():
        if sum(key) % 2 == 0:
            assert abs(c) < 1e-14 * params["g"], (term_label(key), c)
    print("   kept terms:", ", ".join(term_label(k) for k in sorted(terms)))


def main_detuning():
    base, params = effective_hamiltonian(
        expansion=3, rwa_order=2, nonlinearity="cubic", alpha_sq=ALPHA_SQ, epsilon_p=EPS_P
    )
    shifted, shifted_params = effective_hamiltonian(
        expansion=3, rwa_order=2, nonlinearity="cubic", alpha_sq=ALPHA_SQ, epsilon_p=EPS_P,
        shift_a=1.0, shift_b=0.5,
    )
    check_hermitian(shifted)
    d_a = (shifted[NAMED_TERMS["D_a"]] - base[NAMED_TERMS["D_a"]]).real
    d_b = (shifted[NAMED_TERMS["D_b"]] - base[NAMED_TERMS["D_b"]]).real
    print(f"\n3. detuning: a†a moved by {d_a:.6e} (-1.0 D_a = {-params['D_a']:.6e}), "
          f"b†b by {d_b:.6e} (-0.5 D_b = {-0.5 * params['D_b']:.6e})")
    # exact at this order: a static term enters the RWA only from order 2 on, and
    # its order-2 cross terms with the oscillating ones vanish at frequency 0
    assert abs(d_a + params["D_a"]) < 1e-9 * abs(params["D_a"]), d_a
    assert abs(d_b + 0.5 * params["D_b"]) < 1e-9 * abs(params["D_b"]), d_b
    # shift_a = 1 cancels the second-order a†a shift of the cubic model
    assert abs(shifted[NAMED_TERMS["D_a"]]) < 1e-9 * abs(params["D_a"])
    assert shifted_params["w_a"] == W_A - params["D_a"]
    assert shifted_params["w_b"] == 2 * W_A - 0.5 * params["D_b"]


def main_dressing(expansion=5, rwa_order=3):
    kwargs = dict(alpha_sq=ALPHA_SQ, epsilon_p=EPS_P)
    _, dressed, params = dressed_operators(
        expansion=expansion, rwa_order=rwa_order, dressing_order=rwa_order, tol=0.0, **kwargs
    )
    f_a = params["f_a_hz"]
    # b_dressed + its conjugate, as {(exponents, frequency in Hz): coefficient}
    mine = {}
    for h, comp in dressed["b"].items():
        for (m, n, p, q), c in comp.items():
            for e, f, v in (((m, n, p, q), h * f_a, c), ((n, m, q, p), -h * f_a, np.conj(c))):
                mine[(e, f)] = mine.get((e, f), 0) + v
    H, _ = ats_caviar.build_caviar_hamiltonian(**kwargs)
    _, rotating = cv.rwa_with_rotating_operators(
        H, cv.cutoff.Order(expansion, rwa_order), time_limit=None, maximum_product_size=10**9
    )
    ref = {}
    for freq, comp in rotating[cv.Operator("b")].items():
        for ops, c in comp.items():  # labelled by the energy taken: flip to Monomial sign
            key = (ats_caviar._exponents(ops), -freq)
            ref[key] = ref.get(key, 0) + complex(c)
    err = max(abs(mine.get(k, 0) - ref.get(k, 0)) for k in set(mine) | set(ref))
    print(f"\n5. dressed b + b† vs caviar.rwa_with_rotating_operators (expansion {expansion}, "
          f"order {rwa_order}): {len(ref)} terms, max |diff| = {err:.1e}")
    assert err < 1e-12, err
    lead = dressed["b"][-2][(0, 0, 0, 1)]
    assert abs(lead - 1) < 1e-3, lead  # b itself, renormalized at order S²

    model = effective_lindbladian(expansion=expansion, rwa_order=rwa_order, **kwargs)
    print(f"   effective_lindbladian: {len(model.terms)} H terms, {len(model.jumps)} jump operators:")
    for rate, label, comp in model.jumps:
        big = max(comp, key=lambda kc: abs(kc[1]))
        print(f"     {label:>6}  {len(comp):4d} terms, largest {term_label(big[0])} "
              f"(rate x |c|^2 = {rate * abs(big[1]) ** 2:.2e})")


def main_polynomial(n_a=9, n_b=5):
    terms, p = effective_hamiltonian(
        expansion=3, rwa_order=2, nonlinearity="cubic", alpha_sq=ALPHA_SQ, epsilon_p=EPS_P
    )
    terms.pop((0, 0, 0, 0))  # the notebooks drop the constant
    ref = sympy_coefficients(p)
    a = np.kron(np.diag(np.sqrt(np.arange(1, n_a)), 1), np.eye(n_b))
    b = np.kron(np.eye(n_a), np.diag(np.sqrt(np.arange(1, n_b)), 1))
    ad, bd = a.T, b.T
    H_ref = (ref["drive"] * (b + bd) + ref["g"] * (a @ a @ bd + ad @ ad @ b)
             + ref["D_a"] * ad @ a + ref["D_b"] * bd @ b
             + ref["minus_K_a_half"] * ad @ ad @ a @ a + ref["minus_K_b_half"] * bd @ bd @ b @ b
             + ref["minus_chi"] * ad @ a @ bd @ b + ref["eps_2"] * (ad @ ad + a @ a))
    err = np.abs(polynomial_matrix(terms, n_a, n_b) - H_ref).max() / np.abs(H_ref).max()
    print(f"\n6. polynomial_matrix vs the notebooks' H ({n_a} x {n_b}): rel. max |diff| = {err:.1e}")
    assert err < 1e-9, err


def main():
    main_sympy()
    main_junction()
    main_detuning()
    main_dressing()
    main_polynomial()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
