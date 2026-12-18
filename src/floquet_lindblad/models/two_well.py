"""A two-well basis for the memory mode: a truncation that follows the cat.

In the Fock basis the memory needs ``n_a ~ alpha_sq + several sqrt(alpha_sq)``
levels, most of them spent describing the two coherent blobs. This basis
instead keeps the lowest eigenvectors of the auxiliary Kerr Hamiltonian

    K = (a†² - β*²)(a² - β²)

(the operator of Dubovitskii, arXiv:2407.17299). Its zero-eigenvalue doublet
spans the cat manifold ``|±β⟩``; the next doublets are the shifted-Fock-like
excitations of the two wells, ordered by their leakage rate under ``D[a² -
β²]``, with the barrier states between the wells further up. The number of
states needed is set by how far the dynamics leaves the cat manifold, not by
``alpha_sq``.

``K`` is diagonalized in a large Fock space (``n_big`` levels), separately in
each parity sector: the basis has definite parity, and a truncation keeps
whole doublets. Operators are projected monomial by monomial from that Fock
space, ``P† a†^m a^n P`` (``polynomial.polynomial_matrix(memory_basis=P)``), so
the truncated model is still a Lindbladian (a Galerkin projection of ``H`` and
of each jump operator), and the exponentially small inter-well matrix elements
that carry the bit-flip are computed directly, not as differences.

The basis is only a basis: the dynamics is the model's own (buffer, detuning,
dressed channels), and the truncation is checked like a Fock one, by the
weight on the last kept states (the pipeline's ``tail_a``, which follows the
basis order, i.e. increasing ``K``).

**Joint basis** (:class:`JointPolynomialLindbladian`). A product truncation
``M x n_b`` wastes most of its states: the buffer is excited only together with
the lowest memory excitations. The joint basis keeps instead the lowest
eigenvectors of ``G† G``, with ``G = H - (i/2) sum_k L_k† L_k`` the model's own
no-jump generator (memory and buffer together). Its zero modes are the dark
states (cat x vacuum, exactly for the ideal model), and its low states the
slowest-leaking joint excitations. ``G† G`` is diagonalized inside a product
space ``S0`` (``n_mem`` two-well states x ``n_buf`` buffer levels), ``G``
itself applied in a larger Fock space, and the operators are projected
monomial by monomial as above, so the result is again a Lindbladian.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from floquet_lindblad.models.polynomial import PolynomialLindbladian, _ladder, polynomial_matrix

# Fock levels at the top of the n_big space whose weight is checked
N_TOP_CHECK = 10


@lru_cache(maxsize=64)
def two_well_basis(n_states, beta_sq, n_big):
    """Lowest ``n_states`` eigenvectors of ``K = (a†² - β*²)(a² - β²)``.

    Parameters
    ----------
    n_states : int
        Number of basis states, even: ``n_states / 2`` from each parity sector.
    beta_sq : complex
        ``β²``, the square of the cat amplitude the basis is centred on.
    n_big : int
        Fock levels in which ``K`` is diagonalized and the operators built.

    Returns
    -------
    P : array (n_big, n_states)
        Orthonormal columns: even and odd states alternating (even first), each
        parity by increasing eigenvalue of ``K``; the largest component of each
        column is real positive. Machine-independent, so a state vector saved
        in this basis on the cluster reads the same locally.
    mu : array (n_states,)
        The eigenvalues of ``K``.
    """
    if n_states % 2 or not 0 < n_states <= n_big:
        raise ValueError(f"n_states = {n_states} must be even and in (0, n_big = {n_big}]")
    X = np.linalg.matrix_power(_ladder(n_big), 2) - beta_sq * np.eye(n_big)
    K = X.conj().T @ X
    P = np.zeros((n_big, n_states), dtype=complex)
    mu = np.zeros(n_states)
    half = n_states // 2
    if complex(beta_sq).imag == 0:
        K = K.real  # real symmetric: real eigenvectors
    for parity in (0, 1):  # K commutes with the photon-number parity
        idx = np.arange(parity, n_big, 2)
        w, v = np.linalg.eigh(K[np.ix_(idx, idx)])
        v = v[:, :half]
        # eigh fixes each vector only up to a phase, and which phase depends on the
        # LAPACK build: make the largest component real positive, so that a state
        # vector saved on one machine (a Ritz vector) reads the same on another
        top = np.abs(v).argmax(axis=0)
        v = v * (np.abs(v[top, np.arange(half)]) / v[top, np.arange(half)])
        # even and odd states interleaved, even first: the order of increasing K,
        # except inside the zero doublet, whose two K are 0 up to rounding and would
        # otherwise sort differently from one machine to another
        P[idx, parity::2] = v
        mu[parity::2] = w[:half]
    P.flags.writeable = mu.flags.writeable = False  # cached: shared between calls
    return P, mu


@dataclass(frozen=True)
class TwoWellPolynomialLindbladian(PolynomialLindbladian):
    """A :class:`PolynomialLindbladian` with mode ``a`` in the two-well basis.

    The pipeline's ``n_a`` is the number of two-well states (even); ``n_b`` is
    the buffer's Fock truncation, as before.

    Attributes
    ----------
    beta_sq : complex
        ``β²`` of ``K``: e.g. the dark-state value ``-epsilon_d / (2 g)`` of
        ``H = epsilon_d/2 (b + b†) + g (a² b† + h.c.)``.
    n_big : int
        Fock levels in which the basis and the operators are built.
    max_top_weight : float
        Largest weight a basis state may have on the top ``N_TOP_CHECK``
        levels of the ``n_big`` space; above it the build raises (``n_big``
        too small).
    """

    beta_sq: complex = 0.0
    n_big: int = 140
    max_top_weight: float = 1e-24

    @classmethod
    def from_polynomial(cls, model, *, beta_sq, n_big=140, name=None):
        """The same coefficients as ``model``, with ``a`` in the two-well basis."""
        return cls(terms=model.terms, jumps=model.jumps, params=model.params,
                   T_block=model.T_block, name=name or f"{model.name}_two_well",
                   beta_sq=complex(beta_sq), n_big=n_big)

    def _matrix(self, terms, n_a, n_b):
        P, _ = two_well_basis(n_a, complex(self.beta_sq), self.n_big)
        return polynomial_matrix(terms, n_a, n_b, memory_basis=P)

    def __call__(self, *, n_a, n_b, **kwargs):
        P, mu = two_well_basis(n_a, complex(self.beta_sq), self.n_big)
        top = float((np.abs(P[-N_TOP_CHECK:]) ** 2).sum(axis=0).max())
        if top > self.max_top_weight:
            raise ValueError(f"n_big = {self.n_big} too small for {n_a} two-well states "
                             f"(top-level weight {top:.1e} > {self.max_top_weight:.0e})")
        lind = super().__call__(n_a=n_a, n_b=n_b, **kwargs)
        _, mu_next = two_well_basis(n_a + 2, complex(self.beta_sq), self.n_big)
        beta_sq = complex(self.beta_sq)
        return lind._replace(params=lind.params | {
            "two_well_beta_sq_re": beta_sq.real,
            "two_well_beta_sq_im": beta_sq.imag,
            "two_well_n_big": self.n_big,
            "two_well_mu_last": float(mu[-1]),  # K of the last kept doublet ...
            "two_well_mu_next": float(mu_next[-1]),  # ... and of the first dropped one
            "two_well_top_weight": top,
        })


def _check_top_weight(P, n_big, max_top_weight, what):
    top = float((np.abs(P[-N_TOP_CHECK:]) ** 2).sum(axis=0).max())
    if top > max_top_weight:
        raise ValueError(f"n_big = {n_big} too small for {what} "
                         f"(top-level weight {top:.1e} > {max_top_weight:.0e})")
    return top


@lru_cache(maxsize=256)
def _monomial(n, m, k):
    """``a†^m a^k`` from the ``n``-level truncated ladder (``polynomial_matrix``'s convention)."""
    a = _ladder(n)
    if m >= n or k >= n:
        return np.zeros((n, n))
    M = np.linalg.matrix_power(a, m).T @ np.linalg.matrix_power(a, k)
    M.flags.writeable = False
    return M


def _apply_terms(terms, X, n1, n2, adjoint=False):
    """``(sum c a†^m a^n ⊗ b†^p b^q) X`` (or its adjoint) on the columns of ``X``,
    ``X`` of shape ``(n1 n2, cols)``, mode ``a`` first; no ``(n1 n2)²`` matrix is formed."""
    Xr = X.reshape(n1, n2, -1)
    out = np.zeros(Xr.shape, dtype=complex)
    items = terms.items() if isinstance(terms, dict) else terms
    for (m, n, p, q), c in items:
        A, B = _monomial(n1, m, n), _monomial(n2, p, q)
        if adjoint:  # the ladder matrices are real
            A, B, c = A.T, B.T, np.conj(c)
        out += c * np.einsum("ij,kl,jlc->ikc", A, B, Xr, optimize=True)
    return out.reshape(n1 * n2, -1)


@lru_cache(maxsize=16)
def _joint_spectrum(terms, jumps, beta_sq, n_mem, n_buf, n_big, nb_big, confine=0.0):
    """``G† G + confine K_mem`` on ``S0 = span(two-well(n_mem) x Fock(n_buf))``, per memory parity.

    ``K_mem = (a†² - β*²)(a² - β²) ⊗ 1`` (diagonal in ``S0``) pushes up the states far from
    the cat that ``G† G`` alone ranks low: high-occupation memory states on which the
    exchange ``g (a² b† + h.c.)`` interferes destructively, so that ``G ψ ≈ 0``.

    Returns ``((w_even, Q_even), (w_odd, Q_odd))``: eigenvalues ascending, eigenvectors
    as columns in ``S0`` coordinates (memory index first), the largest component of
    each real positive.
    """
    P, mu = two_well_basis(n_mem, beta_sq, n_big)
    V = np.kron(P, np.eye(nb_big)[:, :n_buf])  # S0 -> (n_big x nb_big) Fock
    GV = _apply_terms(terms, V, n_big, nb_big)
    for rate, _, t in jumps:
        JV = _apply_terms(t, V, n_big, nb_big)
        GV -= 0.5j * rate * _apply_terms(t, JV, n_big, nb_big, adjoint=True)
    K = GV.conj().T @ GV
    K = 0.5 * (K + K.conj().T) + confine * np.diag(np.repeat(mu, n_buf))
    # memory parity of each S0 state: two-well states alternate even/odd, even first
    even = (np.arange(n_mem * n_buf) // n_buf) % 2 == 0
    cross = np.linalg.norm(K[np.ix_(even, ~even)]) / np.linalg.norm(K)
    if cross > 1e-12:
        raise ValueError(f"G mixes the memory parities (relative cross block {cross:.1e}): "
                         "the per-parity joint basis does not apply to this model")
    sectors = []
    for mask in (even, ~even):
        idx = np.flatnonzero(mask)
        w, v = np.linalg.eigh(K[np.ix_(idx, idx)])
        top = np.abs(v).argmax(axis=0)
        v = v * (np.abs(v[top, np.arange(v.shape[1])]) / v[top, np.arange(v.shape[1])])
        Q = np.zeros((n_mem * n_buf, len(idx)), dtype=complex)
        Q[idx] = v
        w.flags.writeable = Q.flags.writeable = False
        sectors.append((w, Q))
    return tuple(sectors)


def joint_basis(n_states, terms, jumps, beta_sq, n_mem, n_buf, n_big=140, nb_margin=6, confine=0.0):
    """Lowest ``n_states`` joint states (``n_states / 2`` per memory parity, alternating, even first).

    ``confine`` (rate², e.g. ``g²``) weighs the memory confinement added to ``G† G``
    (see ``_joint_spectrum``).

    Returns ``(Q, w, info)``: ``Q`` of shape ``(n_mem n_buf, n_states)`` in ``S0`` coordinates,
    ``w`` the ``G† G`` eigenvalues, and ``info`` with the truncation diagnostics:
    ``edge_weight`` (largest weight of a kept state on the last two memory states or the
    top two buffer levels of ``S0``) and ``n_edge_states`` (kept states with more than
    1e-3 there), ``cut_gap`` (smallest
    relative gap, over both parities, between the last kept and the first dropped
    eigenvalue: a cut through a near-degenerate pair is not reproducible), and the
    ``G† G`` of the last kept and first dropped states.
    """
    half = n_states // 2
    if n_states % 2 or not 0 < half <= (n_mem * n_buf) // 2:
        raise ValueError(f"n_states = {n_states} must be even and at most n_mem n_buf = {n_mem * n_buf}")
    sectors = _joint_spectrum(terms, jumps, complex(beta_sq), n_mem, n_buf, n_big, n_buf + nb_margin,
                              float(confine))
    Q = np.zeros((n_mem * n_buf, n_states), dtype=complex)
    w = np.zeros(n_states)
    for s, (ws, Qs) in enumerate(sectors):
        Q[:, s::2] = Qs[:, :half]
        w[s::2] = ws[:half]
    edge_mask = np.zeros((n_mem, n_buf), bool)
    edge_mask[-2:] = edge_mask[:, -2:] = True
    edge_w = (np.abs(Q) ** 2)[edge_mask.ravel()].sum(axis=0)
    full = half == len(sectors[0][0])  # all of S0 kept: nothing is cut
    gaps = [np.inf if full else (ws[half] - ws[half - 1]) / max(abs(ws[half]), 1e-300) for ws, _ in sectors]
    info = {"edge_weight": float(edge_w.max()), "n_edge_states": int((edge_w > 1e-3).sum()),
            "cut_gap": float(min(gaps)),
            "K_last": float(max(ws[half - 1] for ws, _ in sectors)),
            "K_next": np.inf if full else float(min(ws[half] for ws, _ in sectors))}
    return Q, w, info


@dataclass(frozen=True)
class JointPolynomialLindbladian(PolynomialLindbladian):
    """A :class:`PolynomialLindbladian` in the joint memory-buffer basis of ``G† G``.

    In ``solve_point_ks``, ``n_a`` is the number of joint states (even) and ``n_b``
    must be 1: the basis is not a product, so the pipeline's ``tail_a`` is the weight
    on the 3 highest joint states and ``tail_b`` carries no information (it is 1).

    Attributes
    ----------
    beta_sq : complex
        Centre of the two-well memory basis of ``S0`` (see ``two_well_basis``).
    n_mem, n_buf : int
        ``S0 = two-well(n_mem) x Fock(n_buf)``, the space ``G† G`` is diagonalized in.
    n_big : int
        Fock levels of the memory in which ``G`` is applied and the two-well basis built;
        the buffer gets ``n_buf + nb_margin``.
    confine : float
        Weight (rate²) of the memory confinement ``K_mem`` added to ``G† G``.
    max_top_weight : float
        Build refused when a two-well state reaches the top of ``n_big``.

    ``S0`` should be a product truncation that is converged on its own (as for
    ``TwoWellPolynomialLindbladian``): the joint basis compresses it. ``G† G`` also ranks
    low a few states far from the cat (high memory occupation, ``G ψ ≈ 0`` by interference
    in the exchange term), which sit at the edge of ``S0`` whatever its size; they cost
    basis states but do not bias the projection, and an oversized ``S0`` adds more of them
    (seen on the ``alpha_sq = 7`` Ritz vector: 49 states hold it to 1e-11 in ``S0`` = 26 x 19,
    73 in 50 x 25). ``edge_weight`` and ``n_edge_states`` are recorded, not enforced.
    A confinement ``confine K_mem`` does not help: it pushes up the high-``K_mem`` memory
    states of the bit-flip path too (75 states at ``confine = g²``).
    min_cut_gap : float
        Build refused when the truncation separates two ``G† G`` eigenvalues closer than
        this (relative): which of them is kept would depend on rounding.
    """

    beta_sq: complex = 0.0
    n_mem: int = 40
    n_buf: int = 25
    n_big: int = 140
    nb_margin: int = 6
    confine: float = 0.0
    max_top_weight: float = 1e-24
    min_cut_gap: float = 1e-8

    @classmethod
    def from_polynomial(cls, model, *, beta_sq, name=None, **sizes):
        """The same coefficients as ``model``, in the joint basis; ``sizes`` sets the other fields."""
        return cls(terms=model.terms, jumps=model.jumps, params=model.params,
                   T_block=model.T_block, name=name or f"{model.name}_joint",
                   beta_sq=complex(beta_sq), **sizes)

    def basis(self, n_states):
        """``(Q, w, info)`` of :func:`joint_basis` for this model."""
        return joint_basis(n_states, self.terms, self.jumps, complex(self.beta_sq),
                           self.n_mem, self.n_buf, self.n_big, self.nb_margin, self.confine)

    def _matrix(self, terms, n_a, n_b):
        P, _ = two_well_basis(self.n_mem, complex(self.beta_sq), self.n_big)
        Q, _, _ = self.basis(n_a)
        return Q.conj().T @ polynomial_matrix(terms, self.n_mem, self.n_buf, memory_basis=P) @ Q

    def __call__(self, *, n_a, n_b, **kwargs):
        if n_b != 1:
            raise ValueError(f"n_b = {n_b}: the joint basis is not a product, pass n_b = 1 "
                             "(n_a = number of joint states)")
        P, _ = two_well_basis(self.n_mem, complex(self.beta_sq), self.n_big)
        top = _check_top_weight(P, self.n_big, self.max_top_weight, f"{self.n_mem} two-well states")
        _, _, info = self.basis(n_a)
        if info["cut_gap"] < self.min_cut_gap:
            raise ValueError(f"{n_a} joint states cut through a near-degenerate pair "
                             f"(relative gap {info['cut_gap']:.1e}); use n_a +- 2")
        lind = super().__call__(n_a=n_a, n_b=n_b, **kwargs)
        beta_sq = complex(self.beta_sq)
        return lind._replace(params=lind.params | {
            "two_well_beta_sq_re": beta_sq.real,
            "two_well_beta_sq_im": beta_sq.imag,
            "two_well_n_big": self.n_big,
            "two_well_top_weight": top,
            "joint_n_mem": self.n_mem,
            "joint_n_buf": self.n_buf,
            "joint_confine": float(self.confine),
            "joint_K_last": info["K_last"],  # G†G of the last kept state ...
            "joint_K_next": info["K_next"],  # ... and of the first dropped one
            "joint_edge_weight": info["edge_weight"],
            "joint_n_edge_states": info["n_edge_states"],
            "joint_cut_gap": info["cut_gap"],
        })
