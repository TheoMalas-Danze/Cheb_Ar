"""High-order RWA of the full-ATS model with Caviar.

Builds the driven full-ATS Hamiltonian of :mod:`floquet_lindblad.models.ats`
(detuned variant, :func:`~floquet_lindblad.models.ats.build_ats_hamiltonian_interaction_detuned`)
as a :class:`caviar.Hamiltonian` and returns its time-independent effective
(rotating-wave) Hamiltonian at a chosen order, as numbers:

    H = w_a a†a + w_b b†b + epsilon_d cos(w_d t) (b + b†) - E' [sin(X) - X]

with ``E' = 2 E_J sin(epsilon_p)``, ``X = phi_a (a + a†) + phi_b (b + b†)``,
``w_a = w_d/2 - shift_a D_a`` and ``w_b = w_d - shift_b D_b``. The frame
rotates ``a`` at ``w_d/2`` and ``b`` at ``w_d``; three-wave mixing ``a†² b`` and
the drive are exactly resonant there, so every kept term is static and the
``Order`` cutoff (which eliminates every oscillating term) is the right one.

Caviar runs on CPU (no GPU, no dynamiqs propagation), so this module is usable
off the cluster. It is not imported by :mod:`floquet_lindblad.models` so that
cluster workers do not need ``caviar``: compute the coefficients client-side
and ship them as numbers.

Units: the model builders use angular frequency (rad/ns); Caviar uses Hz with
integer mode frequencies. Conversion happens here only; inputs and outputs
are in rad/ns. Rounding ``w_d/2`` to an integer number of Hz moves only the
energy denominators, by a relative ~1e-10.
"""

import math

import caviar as cv
import numpy as np

from floquet_lindblad.models.ats import (
    E_J,
    KAPPA_B,
    PHI_A,
    PHI_B,
    W_A,
    _derived_params,
    _rwa_shifts,
)

#: Multiply a frequency in rad/ns by this to get Hz.
HZ_PER_RAD_NS = 1e9 / (2 * np.pi)

_A = cv.Operator("a")
_B = cv.Operator("b")

#: Exponents ``(m, n, p, q)`` of ``a†^m a^n b†^p b^q`` for the terms of the
#: second-order sympy RWA (``notebooks/sympy_rwa_ats.ipynb``), by the name
#: used there. The ``*_half``/``minus_*`` names carry the sign and factor of
#: the coefficient: e.g. the ``a†² a²`` coefficient is ``-K_a/2``.
NAMED_TERMS = {
    "g": (2, 0, 0, 1),  # a†² b (and h.c.)
    "drive": (0, 0, 1, 0),  # b†: epsilon_d / 2 (and h.c.)
    "D_a": (1, 1, 0, 0),  # a†a
    "D_b": (0, 0, 1, 1),  # b†b
    "minus_K_a_half": (2, 2, 0, 0),  # a†² a²
    "minus_K_b_half": (0, 0, 2, 2),  # b†² b²
    "minus_chi": (1, 1, 1, 1),  # a†a b†b
    "eps_2": (2, 0, 0, 0),  # a†² (and h.c.)
}


def _hz(x):
    return x * HZ_PER_RAD_NS


def build_caviar_hamiltonian(
    *,
    alpha_sq,
    w_d=2 * W_A,
    shift_a=0.0,
    shift_b=0.0,
    kappa_b=KAPPA_B,
    E_J=E_J,
    phi_a=PHI_A,
    phi_b=PHI_B,
    epsilon_p=0.1,
    nonlinearity="full",
):
    """The full-ATS Hamiltonian as a :class:`caviar.Hamiltonian`.

    Same parameters and conventions as
    :func:`~floquet_lindblad.models.ats.build_ats_hamiltonian_interaction_detuned`
    (``shift_a = shift_b = 0`` is the plain model at ``w_a = w_d / 2``).

    ``nonlinearity``:

    - ``"full"`` — ``-E' [sin(X) - X]``, the full model's ``sinm`` term. Caviar
      resums it in normal order, so its ``expansion`` order counts
      normal-ordered operators (``a†² b`` already carries the
      ``exp(-(phi_a² + phi_b²)/2)`` factor at expansion 3). ``sin`` is entered
      as ``cos(X - pi/2)`` and ``cos(-pi/2)`` is ~6e-17 in floating point, so
      the output carries spurious even terms of the junction at ~1e-16 rad/ns.
    - ``"cubic"`` — the plain (not normal-ordered) cubic term ``E' X³ / 6`` only,
      the model of ``notebooks/sympy_rwa_ats.ipynb``. At RWA order 2 it
      reproduces that notebook's coefficients.

    Both keep the counter-rotating half of the drive.

    Returns ``(H, params)``; ``params`` is the ``_derived_params`` dict plus the
    coordinates ``alpha_sq``, ``epsilon_p``, the block ``T_block = 2 pi / (w_d/2)``,
    the bare ``w_a``, ``w_b``, ``D_a``, ``D_b`` (second order, sympy), the
    shifts, ``E_prime`` and the Caviar frame frequencies ``f_a_hz``, ``f_b_hz``.
    """
    Omega = w_d / 2
    params, _ = _derived_params(
        alpha_sq, Omega, kappa_b, E_J, phi_a, phi_b, epsilon_p, n_periods=1
    )
    params.pop("T_drive")  # a jax scalar; the effective model is static
    D_a, D_b = _rwa_shifts(params["g"], Omega, phi_a, phi_b)
    E_prime = 2 * E_J * np.sin(epsilon_p)

    # frame: a at w_d/2, b at w_d (exactly twice, as integers)
    f_a = round(_hz(Omega))
    f_b = 2 * f_a
    a, b = _A, _B
    H = cv.Hamiltonian().add_mode(a, f_a).add_mode(b, f_b)

    if nonlinearity == "full":
        # -E' sin(X) = -E' cos(X - pi/2); drop_low_order=False keeps its linear
        # part, which the explicit +E' X below cancels as in `_nonlinear_op`.
        junction = (
            cv.Junction(_hz(E_prime), offset=-math.pi / 2, drop_low_order=False)
            .add_mode(a, phi_a)
            .add_mode(b, phi_b)
        )
        H = (
            H.add_junction(junction)
            .add_term(cv.Monomial(a.dag(), _hz(E_prime * phi_a), 0), add_hermitian=True)
            .add_term(cv.Monomial(b.dag(), _hz(E_prime * phi_b), 0), add_hermitian=True)
        )
    elif nonlinearity == "cubic":
        # -E' (sin X - X) = +E' X^3 / 6 + O(X^5)
        cubic = (
            cv.TaylorPotential()
            .add_mode(a, phi_a)
            .add_mode(b, phi_b)
            .set_derivative(3, _hz(E_prime))
        )
        H = H.add_taylor_potential(cubic)
    else:
        raise ValueError(f"nonlinearity must be 'full' or 'cubic', got {nonlinearity!r}")

    # epsilon_d cos(w_d t) (b + b†), co- and counter-rotating halves
    half_drive = _hz(params["epsilon_d"] / 2)
    H = H.add_term(cv.Monomial(b.dag(), half_drive, -f_b), add_hermitian=True)
    H = H.add_term(cv.Monomial(b.dag(), half_drive, +f_b), add_hermitian=True)

    # bare detunings from the frame: w_a - w_d/2 = -shift_a D_a, w_b - w_d = -shift_b D_b
    if shift_a:
        H = H.add_term(cv.Monomial(a.dag() @ a, _hz(-shift_a * D_a), 0))
    if shift_b:
        H = H.add_term(cv.Monomial(b.dag() @ b, _hz(-shift_b * D_b), 0))

    params.update(
        alpha_sq=alpha_sq,
        epsilon_p=epsilon_p,
        T_block=2 * np.pi / Omega,
        w_a=Omega - shift_a * D_a,
        w_b=w_d - shift_b * D_b,
        D_a=D_a,
        D_b=D_b,
        shift_a=shift_a,
        shift_b=shift_b,
        E_prime=E_prime,
        nonlinearity=nonlinearity,
        f_a_hz=f_a,
        f_b_hz=f_b,
    )
    return H, params


def _exponents(operators):
    """``(m, n, p, q)`` of a normal-ordered Caviar product ``a†^m a^n b†^p b^q``."""
    counts = {("a", False): 0, ("a", True): 0, ("b", False): 0, ("b", True): 0}
    for op in cv.OperatorProduct.from_list(operators):
        counts[(op.name, op.is_annihilation)] += 1
    return (counts[("a", False)], counts[("a", True)], counts[("b", False)], counts[("b", True)])


def _to_terms(monomials):
    """Caviar static monomials -> ``{(m, n, p, q): coefficient in rad/ns}``."""
    terms = {}
    for m in monomials:
        if m.frequency != 0:  # cannot happen with an Order cutoff
            raise RuntimeError(f"oscillating term left in the effective model: {m}")
        key = _exponents(m.operators)
        terms[key] = terms.get(key, 0) + complex(m.prefactor) / HZ_PER_RAD_NS
    return terms


def effective_hamiltonian(
    *,
    expansion,
    rwa_order,
    time_limit=None,
    maximum_product_size=10**9,
    **model_kwargs,
):
    """Static effective Hamiltonian at a given expansion and RWA order.

    ``expansion`` and ``rwa_order`` are those of :class:`caviar.cutoff.Order`:
    the operator order of the expanded nonlinearity and the order of the
    perturbation theory (2 is the sympy notebook's). ``model_kwargs`` go to
    :func:`build_caviar_hamiltonian`.

    Returns ``(terms, params)`` with ``terms`` a dict mapping the exponents
    ``(m, n, p, q)`` of ``a†^m a^n b†^p b^q`` to the coefficient in rad/ns
    (complex; Hermitian pairs both present, ``(0, 0, 0, 0)`` is the constant).
    ``params`` gains ``expansion`` and ``rwa_order``.
    """
    H, params = build_caviar_hamiltonian(**model_kwargs)
    monomials = cv.rwa(
        H,
        cv.cutoff.Order(expansion, rwa_order),
        time_limit=time_limit,
        maximum_product_size=maximum_product_size,
    )
    params.update(expansion=expansion, rwa_order=rwa_order)
    return _to_terms(monomials), params


def compensating_shift_a(*, expansion, rwa_order, steps=3, **model_kwargs):
    """``shift_a`` that cancels the ``a†a`` coefficient of the effective model.

    In units of the second-order ``D_a``, as the detuned builder's ``shift_a``
    (1 for the cubic model at order 2). The bare detuning is static, so it
    enters the effective ``a†a`` linearly up to cross terms of order
    ``D_a / w_a``; each step after the first divides the leftover by about
    that ratio. ``steps`` RWA runs in all: with 2, the leftover ``a†a`` grows
    from ~1e-12 rad/ns at ``eps_p = 0.1`` to ~3e-6 at ``eps_p = 1.3``.
    """
    model_kwargs = {k: v for k, v in model_kwargs.items() if k != "shift_a"}
    key = NAMED_TERMS["D_a"]
    shift = 0.0
    for _ in range(steps):
        terms, params = effective_hamiltonian(
            expansion=expansion, rwa_order=rwa_order, shift_a=shift, **model_kwargs
        )
        shift += terms[key].real / params["D_a"]
    return shift


# --- normal-ordered two-mode polynomials, for the dressed jump operators --- #
# A polynomial is {((m, n, p, q), frequency_hz): coefficient}, the term
# coefficient * a†^m a^n b†^p b^q * exp(i frequency t) (Caviar's sign).


def _mul_mode(m, n, p, q):
    """``a†^m a^n a†^p a^q`` in normal order: ``(weight, (m', n'))`` pairs."""
    for k in range(min(n, p) + 1):
        yield math.factorial(k) * math.comb(n, k) * math.comb(p, k), (m + p - k, n + q - k)


def _mul(A, B):
    out = {}
    for (ea, fa), ca in A.items():
        for (eb, fb), cb in B.items():
            for wa, (ma, na) in _mul_mode(ea[0], ea[1], eb[0], eb[1]):
                for wb, (mb, nb) in _mul_mode(ea[2], ea[3], eb[2], eb[3]):
                    key = ((ma, na, mb, nb), fa + fb)
                    out[key] = out.get(key, 0) + ca * cb * wa * wb
    return out


def _axpy(Y, X, s):
    """``Y + s X`` (new dict)."""
    out = dict(Y)
    for k, v in X.items():
        out[k] = out.get(k, 0) + s * v
    return out


def _commutator(A, B):
    return _axpy(_mul(A, B), _mul(B, A), -1)


def _dress(O, generators, order, tol):
    """``e^{-iS} O e^{iS}`` up to total perturbation order ``order``.

    ``generators[n]`` is ``S^(n)`` (Hermitian, dimensionless; Caviar's
    convention, checked in ``tests/test_ats_caviar.py`` against
    ``caviar.rwa_with_rotating_operators``). Terms below ``tol`` are dropped
    after each nested commutator.
    """
    total = dict(O)
    chain = {0: dict(O)}  # (ad_{-iS})^j O / j!, graded by perturbation order
    for j in range(1, order + 1):
        nxt = {}
        for o, P in chain.items():
            for n, S_n in enumerate(generators):
                if n == 0 or not S_n or o + n > order:
                    continue
                nxt[o + n] = _axpy(nxt.get(o + n, {}), _commutator(S_n, P), -1j / j)
        chain = {o: {k: v for k, v in P.items() if abs(v) > tol} for o, P in nxt.items()}
        chain = {o: P for o, P in chain.items() if P}
        if not chain:
            break
        for P in chain.values():
            total = _axpy(total, P, 1)
    return {k: v for k, v in total.items() if abs(v) > tol}


def dressed_operators(*, expansion, rwa_order, dressing_order=None, tol=1e-14,
                      time_limit=None, maximum_product_size=10**9, **model_kwargs):
    """Effective Hamiltonian plus the dressed annihilation operators.

    The frame change of the RWA turns the interaction-frame ``a e^{-i w_a t}``
    and ``b e^{-i w_b t}`` into ``e^{-iS} (.) e^{iS}``: a sum of polynomials,
    each at a harmonic ``h`` of ``w_d / 2`` (``b`` itself sits at ``h = -2``).

    ``dressing_order`` is the perturbation order of the dressing (default
    ``rwa_order - 1``: a dissipator is ``kappa / w_a ~ 1e-2`` smaller than the
    Hamiltonian term of the same order).

    Returns ``(terms, dressed, params)``: ``dressed["a"]`` / ``dressed["b"]``
    map each harmonic ``h`` to ``{(m, n, p, q): coefficient}``.
    """
    if dressing_order is None:
        dressing_order = max(1, rwa_order - 1)
    H, params = build_caviar_hamiltonian(**model_kwargs)
    monomials, generator_lists = cv.rwa_with_generators(
        H,
        cv.cutoff.Order(expansion, rwa_order),
        time_limit=time_limit,
        maximum_product_size=maximum_product_size,
    )
    generators = []
    for gen in generator_lists:
        S_n = {}
        for m in gen:
            key = (_exponents(m.operators), m.frequency)
            S_n[key] = S_n.get(key, 0) + complex(m.prefactor)
        generators.append(S_n)

    f_a = params["f_a_hz"]
    # interaction-frame a e^{-i w_a t}, b e^{-i w_b t}, w_b = 2 w_a
    bare = {"a": ((0, 1, 0, 0), -f_a), "b": ((0, 0, 0, 1), -2 * f_a)}
    dressed = {}
    for mode, (exps, freq) in bare.items():
        poly = _dress({(exps, freq): 1.0}, generators[: dressing_order + 1], dressing_order, tol)
        by_harmonic = {}
        for (e, f), c in poly.items():
            h, rem = divmod(f, f_a)
            if rem:
                raise RuntimeError(f"frequency {f} Hz is not a harmonic of {f_a} Hz")
            by_harmonic.setdefault(h, {})[e] = c
        dressed[mode] = by_harmonic
    params.update(expansion=expansion, rwa_order=rwa_order, dressing_order=dressing_order)
    return _to_terms(monomials), dressed, params


def effective_lindbladian(*, expansion, rwa_order, dissipators="dressed", dressing_order=None,
                          min_rate=1e-8, name="caviar", tol=1e-14, time_limit=None,
                          maximum_product_size=10**9, **model_kwargs):
    """The effective model as a builder for ``pipeline.solve_point_ks``.

    Hamiltonian from :func:`effective_hamiltonian`; jump operators:

    - ``dissipators="bare"`` — ``sqrt(kappa_1) a``, ``sqrt(kappa_b) b``, as the
      sympy RWA notebooks.
    - ``dissipators="dressed"`` — the full model's flat ``D[sqrt(kappa) a]``,
      ``D[sqrt(kappa_b) b]`` carried through the frame change, in the secular
      approximation: one jump operator ``sqrt(kappa) L_h`` per harmonic ``h``
      of the dressed operator (harmonics differ by ``w_a >> kappa_b``). A
      component that is only a constant is dropped (``D[c] = 0``), and so is
      one whose largest term, sized on the cat, ``kappa |c|² alpha_sq^(m+n)``,
      is below ``min_rate`` (rad/ns): every jump costs a GPU matrix product
      per step, and a channel of rate ``r`` adds about ``r e^{-2 alpha_sq}``
      to the bit-flip rate, so the default ``1e-8`` is far below anything
      measurable.

    Returns a :class:`~floquet_lindblad.models.polynomial.PolynomialLindbladian`
    (plain numbers only, so it ships to a worker without Caviar).
    """
    from floquet_lindblad.models.polynomial import PolynomialLindbladian

    if dissipators == "dressed":
        terms, dressed, params = dressed_operators(
            expansion=expansion, rwa_order=rwa_order, dressing_order=dressing_order, tol=tol,
            time_limit=time_limit, maximum_product_size=maximum_product_size, **model_kwargs,
        )
    elif dissipators == "bare":
        terms, params = effective_hamiltonian(
            expansion=expansion, rwa_order=rwa_order, time_limit=time_limit,
            maximum_product_size=maximum_product_size, **model_kwargs,
        )
        dressed = {"a": {-1: {(0, 1, 0, 0): 1.0}}, "b": {-2: {(0, 0, 0, 1): 1.0}}}
    else:
        raise ValueError(f"dissipators must be 'dressed' or 'bare', got {dissipators!r}")

    rates = {"a": params["kappa_1"], "b": params["kappa_b"]}
    cat = max(params["alpha_sq"], 1.0)
    jumps = []
    for mode, by_harmonic in dressed.items():
        for h, comp in sorted(by_harmonic.items()):
            if set(comp) == {(0, 0, 0, 0)}:
                continue
            # size on a cat of |alpha|^2 = alpha_sq, buffer near vacuum: a^k ~ alpha^k
            weight = max(abs(c) ** 2 * cat ** (k[0] + k[1]) for k, c in comp.items())
            if rates[mode] * weight < min_rate:
                continue
            jumps.append((rates[mode], f"{mode}@{h:+d}", tuple(sorted(comp.items()))))
    params.update(dissipators=dissipators, min_rate=min_rate)
    return PolynomialLindbladian(
        terms=tuple(sorted(terms.items())),
        jumps=tuple(jumps),
        params=params,
        T_block=params["T_block"],
        name=name,
    )


def term_label(key):
    """Readable label of the exponents ``(m, n, p, q)``, e.g. ``a†² b``."""
    parts = []
    for symbol, power in zip(("a†", "a", "b†", "b"), key):
        if power == 1:
            parts.append(symbol)
        elif power > 1:
            parts.append(f"{symbol}{power}")
    return " ".join(parts) or "1"
