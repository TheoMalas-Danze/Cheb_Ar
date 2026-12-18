"""Time-independent two-mode Lindbladians given as normal-ordered polynomials.

An effective (RWA) model is a Hamiltonian ``H = sum c a†^m a^n b†^p b^q`` and
jump operators of the same form, each with a rate. This module turns those
coefficients into the :class:`~floquet_lindblad.models.base.Lindbladian` that
``pipeline.solve_point_ks`` runs, so an RWA model goes through exactly the
Krylov-Schur recipe of the full model (one block = one drive period,
``T_block = 2 pi / w_a`` by default, as in the RWA notebooks).

It needs neither Caviar nor any model-specific code: the coefficients are
computed client-side (e.g. :func:`floquet_lindblad.models.ats_caviar.effective_lindbladian`)
and travel to the worker as plain numbers inside a :class:`PolynomialLindbladian`,
which is the builder handed to ``solve_point_ks(hamiltonian=...)``.

Operators are built from the truncated ladder matrices, ``a†^m a^n`` as the
product of the truncated ``a†`` and ``a`` powers: the same convention as
``dq.dag(a) @ dq.dag(a) @ a @ a`` in the RWA notebooks.
"""

from dataclasses import dataclass, field

import numpy as np

from floquet_lindblad.models.base import Lindbladian


def _ladder(n):
    return np.diag(np.sqrt(np.arange(1, n, dtype=float)), 1)


def polynomial_matrix(terms, n_a, n_b, memory_basis=None):
    """Dense ``(n_a n_b, n_a n_b)`` matrix of ``sum c a†^m a^n b†^p b^q``.

    ``terms`` maps (or lists pairs of) exponents ``(m, n, p, q)`` to
    coefficients. Mode ``a`` is the first tensor factor, as in
    ``ats._two_mode_operators``.

    ``memory_basis`` (``(n_big, n_a)``, orthonormal columns) writes mode ``a``
    in that basis instead of the Fock one: each ``a†^m a^n`` is built in the
    ``n_big``-level Fock space and projected, ``P† a†^m a^n P`` (see
    ``models.two_well``).
    """
    items = terms.items() if isinstance(terms, dict) else terms
    n_fock_a = n_a if memory_basis is None else memory_basis.shape[0]
    a, b = _ladder(n_fock_a), _ladder(n_b)
    pow_a = [np.linalg.matrix_power(a, k) for k in range(n_fock_a)]
    pow_b = [np.linalg.matrix_power(b, k) for k in range(n_b)]
    zero_a, zero_b = np.zeros((n_fock_a, n_fock_a)), np.zeros((n_b, n_b))

    def part(powers, zero, m, n):
        # a†^m a^n; any power at or above the dimension is the zero matrix
        if m >= len(powers) or n >= len(powers):
            return zero
        return powers[m].T @ powers[n]

    M = np.zeros((n_a * n_b, n_a * n_b), dtype=complex)
    for (m, n, p, q), c in items:
        A, B = part(pow_a, zero_a, m, n), part(pow_b, zero_b, p, q)
        if memory_basis is not None:
            A = memory_basis.conj().T @ A @ memory_basis
        if c and A.any() and B.any():
            M += c * np.kron(A, B)
    return M


@dataclass(frozen=True)
class PolynomialLindbladian:
    """Builder of a time-independent Lindbladian from polynomial coefficients.

    Attributes
    ----------
    terms : tuple of ((m, n, p, q), complex)
        Hamiltonian coefficients (rad/ns), Hermitian pairs both present.
    jumps : tuple of (rate, label, terms)
        Jump operators ``sqrt(rate) * sum c a†^m a^n b†^p b^q``; ``label``
        says where each comes from (e.g. ``"b@-2"``: harmonic -2 of the
        dressed ``b``).
    params : dict
        Bookkeeping stored with the result. Must hold ``alpha_sq``,
        ``epsilon_p`` and ``kappa_b``: the pipeline's own coordinates are
        checked against them.
    T_block : float
        One block of the propagator. The model is static, so this is only a
        time step; the RWA notebooks use one drive period, ``2 pi / w_a``.
    name : str
        Recorded as the result's ``hamiltonian``.
    """

    terms: tuple
    jumps: tuple
    params: dict = field(hash=False)
    T_block: float
    name: str = "polynomial"

    @property
    def __name__(self):  # `solve_point_ks` records `hamiltonian.__name__`
        return self.name

    def _matrix(self, terms, n_a, n_b):
        """The operator of ``terms`` at truncation ``(n_a, n_b)`` (overridden by
        ``two_well.TwoWellPolynomialLindbladian`` to change the basis of ``a``)."""
        return polynomial_matrix(terms, n_a, n_b)

    def __call__(self, *, n_a, n_b, alpha_sq, epsilon_p, n_periods=1, kappa_b=None):
        """The ``Lindbladian`` at truncation ``(n_a, n_b)``.

        The other keywords are the pipeline's sweep coordinates. The model is
        fixed by the coefficients, so they are only checked against
        ``params`` (a mismatch means the wrong builder was submitted).
        """
        import jax.numpy as jnp

        import dynamiqs as dq

        for key, value in (("alpha_sq", alpha_sq), ("epsilon_p", epsilon_p),
                           ("kappa_b", kappa_b)):
            if value is not None and not np.isclose(value, self.params[key], rtol=1e-12):
                raise ValueError(f"{key}={value} does not match the model's {self.params[key]}")

        dims = (n_a, n_b)
        H = self._matrix(self.terms, n_a, n_b)
        if not np.allclose(H, H.conj().T, rtol=0, atol=1e-12 * np.abs(H).max()):
            raise ValueError("Hamiltonian is not Hermitian")
        jump_ops = [
            dq.asqarray(jnp.asarray(np.sqrt(rate) * self._matrix(t, n_a, n_b)), dims=dims)
            for rate, _, t in self.jumps
        ]
        # numbers only: the pipeline turns every params value into a float/complex
        params = {k: v for k, v in self.params.items()
                  if isinstance(v, (int, float, complex, np.number))}
        T_block = n_periods * self.T_block
        return Lindbladian(dq.asqarray(jnp.asarray(H), dims=dims), jump_ops, T_block, params)
