"""Frequency-modulated, driven Kerr resonator: a quasi-periodic single-mode model.

Lab frame (single-sideband drive, Fock truncation ``n_max``)::

    H(t) = w_a n + K n(n-1) + eps (a^dag e^{-i theta(t)} + h.c.),
    theta(t) = w_0 t + (A / w_m) sin(w_m t),           L = sqrt(kappa) a.

With ``w_0 / w_m`` irrational the lab-frame generator has no period. The
Fock-diagonal frame ``U(t) = exp(-i theta(t) n)`` (``rho_I = U^dag rho U``)
makes it periodic with ``T = 2 pi / w_m``:

* frame ``"a"`` (follow the full phase):
  ``H_I = (Delta - A cos w_m t) n + K n(n-1) + eps (a + a^dag)``;
* frame ``"b"`` (follow the carrier ``w_0 t`` only):
  ``H_I = Delta n + K n(n-1) + eps (a^dag e^{-i (A/w_m) sin w_m t} + h.c.)``;

with ``Delta = w_a - w_0``. Both frames coincide at ``t = N T``, so their
one-period maps are identical. The jump operator is unchanged. The map handed
to the solver is the *uncorrected* ``F_I(T, 0)``: no ``output_phase``
(``docs/fm_kerr.md`` §2). Frame ``"lab"`` has no period; it exists only for the
finite-time check of the frame change.

Units: angular frequencies in rad/ns (``2 pi x GHz``), times in ns.

Two halves:

* :func:`build_fm_kerr` -- the dynamiqs :class:`~floquet_lindblad.models.base.Lindbladian`
  for the GPU solvers (imports dynamiqs lazily);
* :func:`dense_propagator` and friends -- numpy/scipy superoperators and a
  dense one-period map (4th-order commutator-free Magnus), the exact
  reference for small ``n_max``. They need neither jax nor dynamiqs, so a
  client without the GPU stack can use them.
"""

import numpy as np

TWO_PI = 2 * np.pi

# Default parameters of the showcase (docs/fm_kerr.md §3). w_m / 2 pi = pi / 30 GHz
# makes w_0 / w_m = 147 / pi irrational (w_m / 2 pi = 0.1 GHz gave exactly 49);
# kappa / 2 pi = 5 MHz rather than 50 MHz, where the model is nearly linear
# (<n> < 0.5, Liouvillian gap ~ kappa / 2, |mu| = 0.2 per period).
W_A = 5.0 * TWO_PI
K = 0.05 * TWO_PI
KAPPA = 0.005 * TWO_PI
EPS = 0.1 * TWO_PI
W_0 = 4.9 * TWO_PI
W_M = (np.pi / 30) * TWO_PI
A = 1.0 * TWO_PI

FRAMES = ("a", "b", "lab")


def fm_kerr_params(*, w_a=W_A, K=K, kappa=KAPPA, eps=EPS, w_0=W_0, w_m=W_M, A=A, n_periods=1):
    """Plain-float parameters, with the derived ``Delta``, ``T_mod`` and ``T_block``."""
    T_mod = TWO_PI / w_m
    return {
        "w_a": float(w_a),
        "K": float(K),
        "kappa": float(kappa),
        "eps": float(eps),
        "w_0": float(w_0),
        "w_m": float(w_m),
        "A": float(A),
        "Delta": float(w_a - w_0),
        "mod_index": float(A / w_m),
        "T_mod": float(T_mod),
        "n_periods": int(n_periods),
        "T_block": float(n_periods * T_mod),
    }


def theta(t, p):
    """Drive phase ``theta(t) = w_0 t + (A / w_m) sin(w_m t)`` (numpy)."""
    return p["w_0"] * t + p["mod_index"] * np.sin(p["w_m"] * t)


# ---------------------------------------------------------------------- #
# dynamiqs builder (GPU solvers)                                         #
# ---------------------------------------------------------------------- #
def build_fm_kerr(*, n_max, frame="a", n_periods=1, **phys):
    """The :class:`~floquet_lindblad.models.base.Lindbladian` of one frame.

    ``frame`` is ``"a"``, ``"b"`` (periodic, ``T_block = n_periods * T_mod``)
    or ``"lab"`` (no period; ``T_block`` is then only a block length).
    ``phys`` overrides the defaults of :func:`fm_kerr_params`. No
    ``output_phase``, no ``V``: the state lives in the Fock basis of the
    rotating frame.
    """
    import dynamiqs as dq
    import jax.numpy as jnp

    from floquet_lindblad.models.base import Lindbladian

    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")
    p = fm_kerr_params(n_periods=n_periods, **phys)
    w_a, Kerr, kappa, eps = p["w_a"], p["K"], p["kappa"], p["eps"]
    w_0, w_m, A_mod, Delta, idx = p["w_0"], p["w_m"], p["A"], p["Delta"], p["mod_index"]

    a = dq.destroy(n_max)
    n = dq.number(n_max)
    kerr = Kerr * (n @ n - n)

    if frame == "a":
        H = dq.constant(Delta * n + kerr + eps * (a + a.dag())) + dq.modulated(
            lambda t: -A_mod * jnp.cos(w_m * t), n
        )
    elif frame == "b":
        H = (
            dq.constant(Delta * n + kerr)
            + dq.modulated(lambda t: eps * jnp.exp(-1j * idx * jnp.sin(w_m * t)), a.dag())
            + dq.modulated(lambda t: eps * jnp.exp(1j * idx * jnp.sin(w_m * t)), a)
        )
    else:  # lab
        H = (
            dq.constant(w_a * n + kerr)
            + dq.modulated(lambda t: eps * jnp.exp(-1j * (w_0 * t + idx * jnp.sin(w_m * t))), a.dag())
            + dq.modulated(lambda t: eps * jnp.exp(1j * (w_0 * t + idx * jnp.sin(w_m * t))), a)
        )
    jump_ops = [jnp.sqrt(kappa) * a]
    params = dict(p, n_max=int(n_max), frame=frame)
    return Lindbladian(H, jump_ops, p["T_block"], params)


# ---------------------------------------------------------------------- #
# numpy reference: superoperators and dense one-period map               #
# ---------------------------------------------------------------------- #
# Column-major vectorization, as in the solvers: vec(X) = X.T.reshape(-1), so
# vec(A X B) = (B^T kron A) vec(X).
def _ops(n_max):
    a = np.diag(np.sqrt(np.arange(1, n_max)), 1).astype(complex)
    n = np.diag(np.arange(n_max)).astype(complex)
    return a, n, np.eye(n_max, dtype=complex)


def _comm(H, I):
    """Superoperator of ``-i [H, .]``."""
    return -1j * (np.kron(I, H) - np.kron(H.T, I))


def _diss(L, I):
    """Superoperator of ``D[L] = L . L^dag - {L^dag L, .} / 2``."""
    LdL = L.conj().T @ L
    return np.kron(L.conj(), L) - 0.5 * np.kron(I, LdL) - 0.5 * np.kron(LdL.T, I)


def superoperators(n_max, frame="a", **phys):
    """``L(t) = L_const + sum_j c_j(t) S_j`` as ``(L_const, [(c_j, S_j), ...], params)``.

    Dense ``(n_max**2, n_max**2)`` arrays; ``c_j`` are numpy functions of ``t``.
    """
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")
    p = fm_kerr_params(**phys)
    a, n, I = _ops(n_max)
    ad = a.conj().T
    kerr = p["K"] * (n @ n - n)
    D = _diss(np.sqrt(p["kappa"]) * a, I)
    w_m, idx = p["w_m"], p["mod_index"]
    if frame == "a":
        L0 = _comm(p["Delta"] * n + kerr + p["eps"] * (a + ad), I) + D
        terms = [(lambda t: -p["A"] * np.cos(w_m * t), _comm(n, I))]
    elif frame == "b":
        L0 = _comm(p["Delta"] * n + kerr, I) + D
        f = lambda t: p["eps"] * np.exp(-1j * idx * np.sin(w_m * t))  # noqa: E731
        terms = [(f, _comm(ad, I)), (lambda t: np.conj(f(t)), _comm(a, I))]
    else:
        L0 = _comm(p["w_a"] * n + kerr, I) + D
        f = lambda t: p["eps"] * np.exp(-1j * theta(t, p))  # noqa: E731
        terms = [(f, _comm(ad, I)), (lambda t: np.conj(f(t)), _comm(a, I))]
    return L0, terms, p


def static_liouvillian(n_max, **phys):
    """The ``A = 0`` generator of frame ``"a"``: ``F_I(T) = expm(L T)`` there."""
    L0, _, _ = superoperators(n_max, "a", **dict(phys, A=0.0))
    return L0


def dense_propagator(n_max, frame="a", *, t0=0.0, t1=None, steps_per_period=2000, **phys):
    """Dense propagator ``F(t1, t0)`` (superoperator), 4th-order commutator-free Magnus.

    ``t1`` defaults to ``t0 + T_mod`` (one modulation period). Each step is
    ``exp(h (a2 L(s1) + a1 L(s2))) exp(h (a1 L(s1) + a2 L(s2)))`` at the two
    Gauss points ``s1 < s2`` (Blanes & Moan 2006), so the error comes only from
    commutators of ``L`` at different times. Check convergence in
    ``steps_per_period`` (``tests/test_fm_kerr_cpu.py`` does at small ``n_max``).
    """
    from scipy.linalg import expm

    L0, terms, p = superoperators(n_max, frame, **phys)
    if t1 is None:
        t1 = t0 + p["T_mod"]
    n_steps = max(1, int(np.ceil(steps_per_period * (t1 - t0) / p["T_mod"])))
    h = (t1 - t0) / n_steps
    r3 = np.sqrt(3.0)
    c1, c2 = 0.5 - r3 / 6, 0.5 + r3 / 6
    a1, a2 = 0.25 + r3 / 6, 0.25 - r3 / 6
    F = np.eye(L0.shape[0], dtype=complex)
    for s in range(n_steps):
        t = t0 + s * h
        k1 = [c(t + c1 * h) for c, _ in terms]
        k2 = [c(t + c2 * h) for c, _ in terms]
        first = 0.5 * L0 + sum((a1 * x + a2 * y) * S for x, y, (_, S) in zip(k1, k2, terms))
        second = 0.5 * L0 + sum((a2 * x + a1 * y) * S for x, y, (_, S) in zip(k1, k2, terms))
        F = expm(h * second) @ (expm(h * first) @ F)
    return F


def spectrum(F):
    """Eigenvalues and right eigenvectors of ``F``, sorted by decreasing modulus."""
    mu, R = np.linalg.eig(F)
    order = np.argsort(-np.abs(mu))
    return mu[order], R[:, order]


def frame_phase(t, n_max, p, frame="a"):
    """Diagonal of ``U(t) = exp(-i phi(t) n)``: ``rho_lab = U rho_I U^dag``.

    ``phi = theta(t)`` for frame ``"a"``, ``w_0 t`` for frame ``"b"``.
    """
    phi = theta(t, p) if frame == "a" else p["w_0"] * t
    return np.exp(-1j * phi * np.arange(n_max))
