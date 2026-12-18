"""Full Floquet ATS propagated in a two-well subspace of the ``H_F`` interaction frame.

The design is in ``docs/two_well_interaction_frame.tex``. In short:

1. **Frame.** ``H_F = w_a a†a + w_b b†b - 2 E_J sin(epsilon_p) (N - N_0)``, with
   ``N = sin(phi) - phi`` and ``N_0`` its resonant part (Fock matrix elements
   between equal ``n_a + 2 n_b``), is diagonalized in a large Fock space
   (``n_big`` x ``n_b + nb_margin``). The integrated part is the drive and
   ``-2 E_J sin(epsilon_p) N_0``: the cat-stabilizing Hamiltonian. The split is
   the one of ``ats.build_ats_hamiltonian_interaction_split``.
2. **Subspace.** ``Q = P ⊗ E``: the ``M = n_a`` two-well states of
   ``two_well.two_well_basis`` (centred on the dark state ``β² = -epsilon_d /
   (2 g e^{-(phi_a² + phi_b²)/2})`` by default) times the first ``n_b`` buffer
   levels. ``basis="fock"`` takes ``Q`` = the plain ``n_a x n_b`` Fock
   truncation, with the large space equal to it: then the model is exactly
   ``interaction_split``, which is what the validation compares.
3. **Projection.** In the frame, an operator projected on the subspace is
   ``o(t) = Q(t)† O Q(t)``, ``Q(t) = e^{-i H_F t} Q``: the basis turns with the
   frame. The state is ``rho_I = Q r Q†`` and ``r`` (``k x k``, ``k = n_a n_b``)
   follows the drive, ``N_0`` and the dissipators of the projected jumps, with
   ``L†L`` replaced by ``j† j`` so that the reduced equation is a Lindbladian.
   The end of each period applies ``u = Q† e^{-i H_F T} Q`` as ``r -> u r u†``
   (passed as the solver's ``output_phase``, which takes a matrix).
4. **Time dependence.** The projected operators are evaluated once, at
   ``n_cheb`` Chebyshev nodes of ``[0, T]``, and expanded in Chebyshev
   polynomials, so that a step costs ``n_cheb k²`` per operator rather than a
   rotation in the large space. Each operator is a :class:`ChebyshevTimeQArray`,
   whose Chebyshev matrices are inputs of the compiled solver (not constants
   baked into it) and which evaluates in one contraction. The dominant harmonic is factored out first:
   ``Q(t)† a Q(t) = e^{-i Ω t} A(t)``, ``Q(t)† b Q(t) = e^{-2 i Ω t} B(t)``
   (``Ω = w_d / 2``), and only the slow ``A``, ``B``, ``n_0``, ``A†A``, ``B†B``
   are expanded. A phase does not change a dissipator, so the jumps are
   ``sqrt(kappa_1) A`` and ``sqrt(kappa_b) B``.
"""

from dataclasses import dataclass, replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from dynamiqs.time_qarray import TimeQArray

from floquet_lindblad.models.ats import E_J, KAPPA_B, PHI_A, PHI_B, W_A, _derived_params
from floquet_lindblad.models.base import Lindbladian
from floquet_lindblad.models.polynomial import _ladder
from floquet_lindblad.models.two_well import _check_top_weight, two_well_basis


def chebyshev_nodes(P, T):
    """The ``P`` Chebyshev nodes of ``[0, T]``, ``x_q = cos(pi (q + 1/2) / P)`` mapped from ``[-1, 1]``."""
    x = np.cos(np.pi * (np.arange(P) + 0.5) / P)
    return 0.5 * T * (x + 1.0)


def _shift_a(X, nA, nB):
    """``a X`` for ``X`` of shape ``(nA nB, k)``, mode ``a`` first."""
    Xr = X.reshape(nA, nB, -1)
    out = jnp.zeros_like(Xr).at[:-1].set(jnp.sqrt(jnp.arange(1, nA))[:, None, None] * Xr[1:])
    return out.reshape(nA * nB, -1)


def _shift_b(X, nA, nB):
    """``b X`` for ``X`` of shape ``(nA nB, k)``, mode ``a`` first."""
    Xr = X.reshape(nA, nB, -1)
    out = jnp.zeros_like(Xr).at[:, :-1].set(jnp.sqrt(jnp.arange(1, nB))[None, :, None] * Xr[:, 1:])
    return out.reshape(nA * nB, -1)


class ChebyshevTimeQArray(TimeQArray):
    """``O(t) = m(t) sum_p T_p(2 (t - t0) / T - 1) O_p`` with ``m(t) = sum_j amps_j e^{i freqs_j (t - t0)}``.

    A dynamiqs time-dependent qarray whose Chebyshev coefficients ``O_p``
    (``coeffs``, shape ``(P, n, n)``) are array fields: they are inputs of the
    compiled solver, and one evaluation is a single contraction. (A
    ``dq.timecallable`` closing over them compiles them in as constants; a sum
    of ``dq.modulated`` terms evaluates hundreds of small terms per step.)
    Unbatched only. Valid on ``t - t0`` in ``[0, T]``: one Floquet block.
    """

    coeffs: jax.Array
    amps: jax.Array
    freqs: jax.Array
    T: jax.Array
    t0: jax.Array
    dims_: tuple = eqx.field(static=True)

    def __init__(self, coeffs, amps, freqs, T, dims_, t0=0.0, *, tstart=None, tend=None):
        super().__init__(tstart=tstart, tend=tend)
        self.coeffs, self.amps, self.freqs, self.T, self.t0, self.dims_ = coeffs, amps, freqs, T, t0, dims_

    @property
    def dtype(self):
        return self.coeffs.dtype

    @property
    def shape(self):
        return tuple(self.coeffs.shape[1:])

    @property
    def dims(self):
        return self.dims_

    @property
    def ndiags(self):
        return jax.eval_shape(self._operator, 0.0).ndiags

    @property
    def vectorized(self):
        return jax.eval_shape(self._operator, 0.0).vectorized

    @property
    def layout(self):
        return jax.eval_shape(self._operator, 0.0).layout

    @property
    def mT(self):
        return replace(self, coeffs=jnp.swapaxes(self.coeffs, -1, -2))

    @property
    def in_axes(self):  # unbatched: nothing to vmap over
        return replace(self, coeffs=None, amps=None, freqs=None, T=None, t0=None, tstart=None, tend=None)

    def shift(self, tshift):
        tstart, tend = self._shift_bounds(tshift)
        return replace(self, t0=self.t0 + tshift, tstart=tstart, tend=tend)

    def reshape(self, *shape):
        if tuple(shape) != self.shape:
            raise NotImplementedError("ChebyshevTimeQArray is unbatched")
        return self

    def broadcast_to(self, *shape):
        return self.reshape(*shape)

    def conj(self):
        return replace(self, coeffs=self.coeffs.conj(), amps=self.amps.conj(), freqs=-self.freqs)

    def _operator(self, t):
        import dynamiqs as dq

        s = t - self.t0
        x = jnp.clip(2 * s / self.T - 1, -1.0, 1.0)
        Tp = jnp.cos(jnp.arange(self.coeffs.shape[0]) * jnp.arccos(x)).astype(self.coeffs.dtype)
        m = jnp.sum(self.amps * jnp.exp(1j * self.freqs * s))
        return dq.asqarray(m * jnp.tensordot(Tp, self.coeffs, axes=1), dims=self.dims_)

    def __mul__(self, y):
        if jnp.ndim(y) != 0:
            raise NotImplementedError("ChebyshevTimeQArray only scales by a scalar")
        return replace(self, amps=self.amps * y)


@dataclass(frozen=True)
class TwoWellATS:
    """Builder of the full-ATS Lindbladian in the two-well subspace (see the module docstring).

    In ``solve_point_ks``: ``n_a`` is the number of two-well memory states ``M``
    (even) and ``n_b`` the buffer levels; the state's basis is two-well x Fock,
    so the pipeline's ``tail_a`` / ``tail_b`` are the weights on the last
    two-well states and the top buffer levels.

    Attributes
    ----------
    n_big : int
        Memory Fock levels of the large space (two-well basis, frame, operators).
    nb_margin : int
        Buffer levels of the large space beyond ``n_b``.
    beta_sq : complex, optional
        Centre of the two-well basis; the dark state by default.
    n_cheb : int
        Chebyshev nodes per period.
    max_cheb_tail : float
        Build refused when the last 4 Chebyshev coefficients of an expanded
        operator exceed this fraction of its largest one (raise ``n_cheb``).
    basis : str
        ``"two_well"``, or ``"fock"`` for the validation (``Q`` = the
        ``n_a x n_b`` Fock truncation, large space = that truncation).
    name : str
        Recorded as the result's ``hamiltonian``.
    """

    n_big: int = 100
    nb_margin: int = 8
    beta_sq: complex | None = None
    n_cheb: int = 96
    max_cheb_tail: float = 1e-12
    max_top_weight: float = 1e-24
    basis: str = "two_well"
    name: str = "interaction_two_well"

    @property
    def __name__(self):  # `solve_point_ks` records `hamiltonian.__name__`
        return self.name

    def __call__(self, *, n_a, n_b, alpha_sq, epsilon_p, n_periods=1, kappa_b=None):
        import dynamiqs as dq

        if n_periods != 1:
            raise ValueError("the Chebyshev expansion covers one period: n_periods must be 1")
        if self.basis not in ("two_well", "fock"):
            raise ValueError(f"basis = {self.basis!r}: 'two_well' or 'fock'")
        kappa_b = KAPPA_B if kappa_b is None else kappa_b
        params, T = _derived_params(alpha_sq, W_A, kappa_b, E_J, PHI_A, PHI_B, epsilon_p, n_periods)
        w_a, w_b, w_d = W_A, params["w_b"], params["w_d"]
        Omega = w_d / 2
        s = 2 * E_J * np.sin(epsilon_p)

        # --- large space: frame H_F and the resonant part N_0 ---------------------
        nA, nB = (n_a, n_b) if self.basis == "fock" else (self.n_big, n_b + self.nb_margin)
        a = np.kron(_ladder(nA), np.eye(nB))
        b = np.kron(np.eye(nA), _ladder(nB))
        phi = PHI_A * (a + a.T) + PHI_B * (b + b.T)
        w_phi, U_phi = np.linalg.eigh(phi)
        N = (U_phi * np.sin(w_phi)) @ U_phi.T - phi
        E = (np.arange(nA)[:, None] + 2 * np.arange(nB)[None, :]).ravel()
        N0 = N * (E[:, None] == E[None, :])
        H_F = w_a * np.diag(np.repeat(np.arange(nA), nB)) + w_b * np.diag(np.tile(np.arange(nB), nA)) - s * (N - N0)
        lam, V = np.linalg.eigh(0.5 * (H_F + H_F.T))

        # --- subspace ---------------------------------------------------------------
        if self.basis == "fock":
            Q = np.eye(nA * nB)
            beta_sq, top = np.nan, 0.0
        else:
            beta_sq = self.beta_sq
            if beta_sq is None:
                g_no = params["g"] * np.exp(-(PHI_A**2 + PHI_B**2) / 2)
                beta_sq = -params["epsilon_d"] / (2 * g_no)
            P, _ = two_well_basis(n_a, complex(beta_sq), nA)
            top = _check_top_weight(P, nA, self.max_top_weight, f"{n_a} two-well states")
            Q = np.kron(P, np.eye(nB)[:, :n_b])
        k = Q.shape[1]
        R = jnp.asarray(V.conj().T @ Q)  # the subspace in the frame's eigenbasis
        V_j, N0_j, lam_j = jnp.asarray(V), jnp.asarray(N0), jnp.asarray(lam)

        # --- projected operators at the Chebyshev nodes, accumulated into coefficients ----
        # (node by node: the samples themselves are never stored)
        P_n = self.n_cheb
        nodes = chebyshev_nodes(P_n, T)
        C = np.cos(np.pi * np.outer(np.arange(P_n), np.arange(P_n) + 0.5) / P_n) * (2.0 / P_n)  # (p, q)
        C[0] /= 2
        C = jnp.asarray(C)
        coeffs = {key: jnp.zeros((P_n, k, k), dtype=complex) for key in ("A", "B", "n0", "AdA", "BdB")}
        for q, t in enumerate(nodes):
            Qt = V_j @ (jnp.exp(-1j * lam_j * t)[:, None] * R)  # e^{-i H_F t} Q
            Qd = Qt.conj().T
            A = jnp.exp(1j * Omega * t) * (Qd @ _shift_a(Qt, nA, nB))
            B = jnp.exp(2j * Omega * t) * (Qd @ _shift_b(Qt, nA, nB))
            for key, val in (("A", A), ("B", B), ("n0", Qd @ (N0_j @ Qt)),
                             ("AdA", A.conj().T @ A), ("BdB", B.conj().T @ B)):
                coeffs[key] = coeffs[key] + C[:, q][:, None, None] * val[None]
        tails = {}
        for key, c in coeffs.items():
            norms = jnp.linalg.norm(c.reshape(P_n, -1), axis=1)
            tails[key] = float(norms[-4:].max() / max(float(norms.max()), 1e-300))
        worst = max(tails.values())
        if worst > self.max_cheb_tail:
            raise ValueError(f"n_cheb = {self.n_cheb} too small: Chebyshev tails {tails} "
                             f"(> {self.max_cheb_tail:.0e})")
        u = R.conj().T @ (jnp.exp(-1j * lam_j * T)[:, None] * R)  # Q† e^{-i H_F T} Q

        # --- the Lindbladian -----------------------------------------------------------
        # Each operator is a ChebyshevTimeQArray: its Chebyshev matrices are inputs of the
        # compiled solver and one evaluation is one contraction (see the class docstring).
        dims = (n_a, n_b)
        epsilon_d, kappa_1 = params["epsilon_d"], params["kappa_1"]
        T_j = jnp.asarray(T)

        def cheb(c, amps, freqs):
            return ChebyshevTimeQArray(c, jnp.asarray(amps, dtype=complex), jnp.asarray(freqs, dtype=float),
                                       T_j, dims, jnp.asarray(0.0))

        # drive: epsilon_d cos(w_d t) (e^{-2 i Omega t} B(t) + h.c.), cos written as two exponentials
        drive_amps, drive_freqs = [epsilon_d / 2, epsilon_d / 2], [w_d - 2 * Omega, -(w_d + 2 * Omega)]
        H = (cheb(coeffs["n0"], [-s], [0.0])
             + cheb(coeffs["B"], drive_amps, drive_freqs)
             + cheb(jnp.swapaxes(coeffs["B"], -1, -2).conj(), drive_amps, [-f for f in drive_freqs]))
        jump_ops = [cheb(np.sqrt(kappa_1) * coeffs["A"], [1.0], [0.0]),
                    cheb(np.sqrt(kappa_b) * coeffs["B"], [1.0], [0.0])]
        jump_ops_LdL = [cheb(kappa_1 * coeffs["AdA"], [1.0], [0.0]), cheb(kappa_b * coeffs["BdB"], [1.0], [0.0])]

        uu = u.conj().T @ u
        params.update(
            basis_two_well=float(self.basis == "two_well"), two_well_beta_sq_re=float(np.real(beta_sq)), two_well_beta_sq_im=float(np.imag(beta_sq)),
            n_big=nA, nb_big=nB, k=k, n_cheb=self.n_cheb, cheb_tail=worst,
            u_nonunitarity=float(jnp.linalg.norm(uu - jnp.eye(k), 2)), two_well_top_weight=top,
            integrate_resonant=True,
        )
        # numbers only: the pipeline turns every params value into a float/complex
        params = {key: v for key, v in params.items() if isinstance(v, (int, float, complex, np.number, bool))}
        return Lindbladian(H, jump_ops, T, params, jump_ops_LdL, u, None)
