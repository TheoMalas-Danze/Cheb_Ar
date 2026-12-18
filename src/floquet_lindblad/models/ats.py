"""Full-ATS (Asymmetrically Threaded SQUID) model builders.

Three variants of the same driven, dissipative two-mode system (storage mode
``a``, buffer mode ``b``), differing only in the frame:

- :func:`build_ats_hamiltonian` — lab frame (``H_0`` + modulated drive at
  ``w_b`` + ``sinm`` nonlinearity).
- :func:`build_ats_hamiltonian_rotating` — rotating frame (modulated
  ``a``/``b`` operators, static drive, no ``H_0``); previously named
  ``build_ats_hamiltonian_r``.
- :func:`build_ats_hamiltonian_interaction` — interaction frame of the static
  Hamiltonian; additionally returns the precomputed ``L^dag L`` jump operators
  (for ``dq.mesolve_fast``), the per-block ``output_phase`` and the frame
  transformation ``V``, pairing with the extended ``ChebAr`` solver.
  ``parity_protected=True`` swaps the nonlinearity for
  ``cos(phi_a) sin(phi_b)`` (:func:`build_ats_parity_protected_hamiltonian_interaction`);
  :func:`build_ats_cos_sin_4ej_hamiltonian_interaction` is that nonlinearity with
  the prefactor ``4 E_J`` instead of ``2 E_J``.
- :func:`build_ats_hamiltonian_interaction_detuned` — the same, driven at
  ``w_d`` with the bare frequencies detuned by multiples of the second-order
  RWA shifts; :func:`build_ats_hamiltonian_interaction_compensated_shift` is
  its fully compensated case.

All interaction-frame builders share :func:`_interaction_frame_ops`; they
differ only in the mode and drive frequencies and in the nonlinearity.

The physical constants below are the single source of truth for the default
experimental parameters (Josephson energy, phases, frequencies); sweep scripts
should import them rather than redefine them. Historical note: the rotating
variant was extracted with a default ``epsilon_p=0.3`` while the other two use
``0.1`` — the per-variant defaults are preserved as found.

``alpha_sq`` is the cat size: |alpha|^2 = epsilon_d / (2 g). Runs before 2026-09 used
``epsilon_d = 2 alpha_sq g2``, i.e. |alpha|^2 ~ alpha_sq / 2; their result files
are told apart by ``params``: epsilon_d / (2 g) is the true cat size in both.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import jv

# Re-exported: notebooks and scripts import it from here.
from floquet_lindblad.models.base import Lindbladian, transform_vectorized_state

jax.config.update("jax_enable_x64", True)

import dynamiqs as dq

dq.set_precision("double")

# --- Default experimental parameters (single source of truth) --- #
W_A = 25.338776456203686  # storage-mode frequency
KAPPA_B = 5 / 10.4  # buffer single-photon loss rate
E_J = 37 * 2 * np.pi  # Josephson energy
PHI_A = 0.11  # zero-point phase fluctuation, storage mode
PHI_B = 0.204  # zero-point phase fluctuation, buffer mode


def _derived_params(alpha_sq, w_a, kappa_b, E_J, phi_a, phi_b, epsilon_p, n_periods):
    """Couplings, rates and timing derived from the pump — shared by all frames.

    Returns ``(params, T_block)`` where ``params`` is the bookkeeping dict
    stored alongside every sweep result.
    """
    w_b = 2 * w_a
    w_d = w_b

    # couplings derived from the pump
    g = np.sin(epsilon_p) * E_J * phi_a**2 * phi_b
    g2 = jv(1, epsilon_p) * E_J * phi_a**2 * phi_b

    kappa_2 = 4 * g**2 / kappa_b
    kappa_1 = 0.005 * kappa_2

    # alpha_sq is the cat size |alpha|^2. The drive epsilon_d cos(w_b t)(b + b^dag)
    # is epsilon_d / 2 after the RWA, and the Josephson term's two-photon
    # coupling is g (not g2), so |alpha|^2 = epsilon_d / (2 g) at leading order.
    # Until 2026-09 this read `2 * alpha_sq * g2`, i.e. |alpha|^2 ~ alpha_sq / 2.
    epsilon_d = 2 * alpha_sq * g

    T_drive = 2 * jnp.pi / w_a
    T_block = n_periods * T_drive

    params = {
        "g": g,
        "g2": g2,
        "kappa_1": kappa_1,
        "kappa_2": kappa_2,
        "kappa_b": kappa_b,
        "epsilon_d": epsilon_d,
        "w_a": w_a,
        "w_b": w_b,
        "w_d": w_d,
        "T_drive": T_drive,
    }
    return params, T_block


def _two_mode_operators(n_a, n_b):
    """Annihilation operators of the composite system, ``(a_tot, b_tot)``."""
    a = dq.destroy(n_a)
    b = dq.destroy(n_b)
    Ia = dq.eye(n_a)
    Ib = dq.eye(n_b)

    a_tot = dq.tensor(a, Ib)
    b_tot = dq.tensor(Ia, b)
    return a_tot, b_tot


def build_ats_hamiltonian(
    n_a=20,
    n_b=11,
    alpha_sq=4.25,
    w_a=W_A,
    kappa_b=KAPPA_B,
    E_J=E_J,
    phi_a=PHI_A,
    phi_b=PHI_B,
    epsilon_p=0.1,
    n_periods=1,
):
    """Build the driven full-ATS Lindbladian in the lab frame.

    Mirrors the operator/Hamiltonian cells of ``Chebyshev-Arnoldi.ipynb``.

    Returns
    -------
    Ham : dynamiqs time-dependent operator
        The lab-frame Hamiltonian.
    jump_ops : list
        Lindblad jump operators ``[sqrt(kappa_1) a, sqrt(kappa_b) b]``.
    T_block : float
        Duration of one Floquet block, ``n_periods * 2*pi / w_a``.
    params : dict
        Derived quantities (``g``, ``g2``, ``kappa_1``, ``kappa_2``,
        ``epsilon_d``, ``w_b``, ``T_drive``) for reference.
    """
    params, T_block = _derived_params(
        alpha_sq, w_a, kappa_b, E_J, phi_a, phi_b, epsilon_p, n_periods
    )
    kappa_1 = params["kappa_1"]
    epsilon_d = params["epsilon_d"]
    w_b = params["w_b"]

    a_tot, b_tot = _two_mode_operators(n_a, n_b)

    phi_a_tot = phi_a * (a_tot + dq.dag(a_tot))
    phi_b_tot = phi_b * (b_tot + dq.dag(b_tot))

    non_linear_op = dq.sinm(phi_a_tot + phi_b_tot) - phi_a_tot - phi_b_tot

    H_drive = dq.modulated(
        lambda t: epsilon_d * jnp.cos(w_b * t),
        b_tot + dq.dag(b_tot),
    )

    H_0 = w_a * dq.dag(a_tot) @ a_tot + w_b * dq.dag(b_tot) @ b_tot

    Ham = H_0 + H_drive - 2 * E_J * jnp.sin(epsilon_p) * non_linear_op

    jump_ops = [
        jnp.sqrt(kappa_1) * a_tot,
        jnp.sqrt(kappa_b) * b_tot,
    ]

    return Ham, jump_ops, T_block, params


def build_ats_hamiltonian_rotating(
    n_a=20,
    n_b=11,
    alpha_sq=4.25,
    w_a=W_A,
    kappa_b=KAPPA_B,
    E_J=E_J,
    phi_a=PHI_A,
    phi_b=PHI_B,
    epsilon_p=0.3,
    n_periods=1,
):
    """Build the driven full-ATS Lindbladian in the rotating frame.

    Previously ``build_ats_hamiltonian_r`` in the exact-diagonalization
    script; note its historical default ``epsilon_p=0.3``.

    Returns
    -------
    Ham : dynamiqs time-dependent operator
        The rotating-frame Hamiltonian ``Ham_full_r``.
    jump_ops : list
        Lindblad jump operators ``[sqrt(kappa_1) a, sqrt(kappa_b) b]``.
    T_block : float
        Duration of one Floquet block, ``n_periods * 2*pi / w_a``.
    params : dict
        Derived quantities (``g``, ``g2``, ``kappa_1``, ``kappa_2``,
        ``epsilon_d``, ``w_b``, ``T_drive``) for reference.
    """
    params, T_block = _derived_params(
        alpha_sq, w_a, kappa_b, E_J, phi_a, phi_b, epsilon_p, n_periods
    )
    kappa_1 = params["kappa_1"]
    epsilon_d = params["epsilon_d"]
    w_b = params["w_b"]

    a_tot, b_tot = _two_mode_operators(n_a, n_b)

    a_r = dq.modulated(lambda t: jnp.exp(-1j * w_a * t), a_tot)
    a_dag_r = dq.modulated(lambda t: jnp.exp(1j * w_a * t), dq.dag(a_tot))
    b_r = dq.modulated(lambda t: jnp.exp(-1j * w_b * t), b_tot)
    b_dag_r = dq.modulated(lambda t: jnp.exp(1j * w_b * t), dq.dag(b_tot))

    phi_a_tot_r = phi_a * (a_r + a_dag_r)
    phi_b_tot_r = phi_b * (b_r + b_dag_r)

    non_linear_op_r = dq.sinm(phi_a_tot_r + phi_b_tot_r) - phi_a_tot_r - phi_b_tot_r

    H_drive_r = epsilon_d * (b_tot + dq.dag(b_tot)) / 2

    Ham = -2 * E_J * jnp.sin(epsilon_p) * non_linear_op_r + H_drive_r

    jump_ops = [
        jnp.sqrt(kappa_1) * a_tot,
        jnp.sqrt(kappa_b) * b_tot,
    ]

    return Ham, jump_ops, T_block, params


def _nonlinear_op(phi_a_tot, phi_b_tot, parity_protected):
    """The Josephson nonlinearity, minus its linear part.

    ``sin(phi_a + phi_b) - phi_a - phi_b`` for the full ATS, or
    ``cos(phi_a) sin(phi_b) - phi_b`` for the parity-protected variant.
    """
    if parity_protected:
        return dq.cosm(phi_a_tot) @ dq.sinm(phi_b_tot) - phi_b_tot
    return dq.sinm(phi_a_tot + phi_b_tot) - phi_a_tot - phi_b_tot


def _rwa_shifts(g, Omega, phi_a, phi_b):
    """Second-order RWA frequency shifts ``(D_a, D_b)`` of the two modes.

    From ``notebooks/sympy_rwa_ats.ipynb``: the ``a^dag a`` and ``b^dag b``
    coefficients of ``H^(2)`` for the cubic term of the **full-ATS**
    nonlinearity ``sin(phi_a + phi_b)``, so they do not apply to the
    parity-protected one. Both are negative.
    """
    D_a = -g**2 / Omega * (100 * phi_a**4 + 135 * phi_a**2 * phi_b**2 + 46 * phi_b**4) / (15 * phi_a**2 * phi_b**2)
    D_b = -g**2 / Omega * (135 * phi_a**4 + 324 * phi_a**2 * phi_b**2 + 100 * phi_b**4) / (30 * phi_a**4)
    return D_a, D_b


def _interaction_frame_ops(
    *, n_a, n_b, w_a, w_b, w_d, epsilon_d, kappa_1, kappa_b, E_J, phi_a, phi_b,
    epsilon_p, T_block, parity_protected, integrate_resonant=False, keep_staircase=None,
):
    """Operators shared by every interaction-frame builder.

    Diagonalizes the static Hamiltonian

        H_s = w_a a^dag a + w_b b^dag b - 2 E_J sin(epsilon_p) N(phi_a, phi_b)

    (``N`` from :func:`_nonlinear_op`) and writes the drive
    ``epsilon_d cos(w_d t) (b + b^dag)`` and the jump operators
    ``[sqrt(kappa_1) a, sqrt(kappa_b) b]`` in its interaction frame.

    With ``integrate_resonant``, the frame is instead
    ``H_F = H_s + 2 E_J sin(epsilon_p) N_0``, with ``N_0`` the resonant part of
    ``N`` (its matrix elements between Fock states of equal ``n_a + 2 n_b``:
    the exchange ``a² b† + h.c.`` with its photon-number dressing; ``N`` has
    odd powers only, so ``N_0`` has no diagonal), and ``-2 E_J sin(epsilon_p) N_0``
    is integrated with the drive. The split is exact: only which part of
    ``H_s`` the integrator sees changes.

    With ``keep_staircase`` (a sequence of length ``n_a``), only the frame's
    eigenvectors whose dominant Fock label ``(n_a, n_b)`` has
    ``n_b < keep_staircase[n_a]`` are kept: the state lives in that subset of
    the eigenbasis, which the frame leaves invariant, so the time dependence
    stays an element-wise phase and the end-of-block phases stay exact. The
    operators are restricted to it (Galerkin), ``L†L`` built from the restricted
    jumps, the dims become ``(k, 1)`` and ``V`` is returned restricted to the
    kept columns (``(n_a n_b, k)``): ``V rho V†`` is still the Fock-basis state,
    and the dominant Fock state of each column labels the kept eigenvectors
    (``models.staircase``).

    Returns ``(H_I, jump_ops_I, jump_ops_LdL_I, output_phase, V)``; see
    :func:`build_ats_hamiltonian_interaction`.
    """
    a_tot, b_tot = _two_mode_operators(n_a, n_b)

    phi_a_tot = phi_a * (a_tot + dq.dag(a_tot))
    phi_b_tot = phi_b * (b_tot + dq.dag(b_tot))

    non_linear_op = _nonlinear_op(phi_a_tot, phi_b_tot, parity_protected)

    H_s = (
        w_a * dq.dag(a_tot) @ a_tot
        + w_b * dq.dag(b_tot) @ b_tot
        - 2 * E_J * jnp.sin(epsilon_p) * non_linear_op
    )

    Hs_mat = H_s.to_numpy()
    Hs_mat = 0.5 * (Hs_mat + Hs_mat.conj().T)  # symmetrize numerically
    if integrate_resonant:
        E = (np.arange(n_a)[:, None] + 2 * np.arange(n_b)[None, :]).ravel()  # n_a + 2 n_b
        N0 = non_linear_op.to_numpy() * (E[:, None] == E[None, :])
        N0 = 0.5 * (N0 + N0.conj().T)
        Hs_mat = Hs_mat + 2 * E_J * np.sin(epsilon_p) * N0  # the frame H_F
    lam, V = np.linalg.eigh(Hs_mat)  # H_s (or H_F) = V diag(lam) V^dag
    dims = (n_a, n_b)
    if keep_staircase is not None:
        if len(keep_staircase) != n_a:
            raise ValueError(f"keep_staircase has {len(keep_staircase)} entries, n_a = {n_a}")
        dominant = np.argmax(np.abs(V) ** 2, axis=0)  # dominant Fock state of each eigenvector
        keep = (dominant % n_b) < np.asarray(keep_staircase)[dominant // n_b]
        V, lam = V[:, keep], lam[keep]
        dims = (int(keep.sum()), 1)
    Vd = V.conj().T

    a_bar = jnp.array(Vd @ a_tot.to_numpy() @ V)  # fixed, built once
    b_bar = jnp.array(Vd @ b_tot.to_numpy() @ V)
    Delta = jnp.array(lam[:, None] - lam[None, :])  # fixed, built once

    def a_tilde_fn(t):
        return dq.asqarray(a_bar * jnp.exp(1j * Delta * t), dims=dims)

    def b_tilde_fn(t):
        return dq.asqarray(b_bar * jnp.exp(1j * Delta * t), dims=dims)

    a_tilde = dq.timecallable(a_tilde_fn)
    b_tilde = dq.timecallable(b_tilde_fn)

    if integrate_resonant:
        N0_bar = jnp.array(-2 * E_J * np.sin(epsilon_p) * (Vd @ N0 @ V))  # fixed, built once

        def H_drive_I_fn(t):
            bt = b_tilde_fn(t)
            resonant = dq.asqarray(N0_bar * jnp.exp(1j * Delta * t), dims=dims)
            return epsilon_d * jnp.cos(w_d * t) * (bt + dq.dag(bt)) + resonant
    else:
        def H_drive_I_fn(t):
            bt = b_tilde_fn(t)
            return epsilon_d * jnp.cos(w_d * t) * (bt + dq.dag(bt))

    H_I = dq.timecallable(H_drive_I_fn)
    jump_ops_I = [jnp.sqrt(kappa_1) * a_tilde, jnp.sqrt(kappa_b) * b_tilde]

    a_dag_a_bar = a_bar.conj().T @ a_bar
    b_dag_b_bar = b_bar.conj().T @ b_bar

    def a_dag_a_tilde_fn(t):
        return dq.asqarray(a_dag_a_bar * jnp.exp(1j * Delta * t), dims=dims)

    def b_dag_b_tilde_fn(t):
        return dq.asqarray(b_dag_b_bar * jnp.exp(1j * Delta * t), dims=dims)

    a_dag_a_tilde = dq.timecallable(a_dag_a_tilde_fn)
    b_dag_b_tilde = dq.timecallable(b_dag_b_tilde_fn)

    jump_ops_LdL_I = [kappa_1 * a_dag_a_tilde, kappa_b * b_dag_b_tilde]

    output_phase = jnp.exp(-1j * jnp.array(lam) * T_block)

    return H_I, jump_ops_I, jump_ops_LdL_I, output_phase, V


def build_ats_hamiltonian_interaction(
    n_a=25,
    n_b=11,
    alpha_sq=4.25,
    w_a=W_A,
    kappa_b=KAPPA_B,
    E_J=E_J,
    phi_a=PHI_A,
    phi_b=PHI_B,
    epsilon_p=0.1,
    n_periods=1,
    parity_protected=False,
    integrate_resonant=False,
    keep_staircase=None,
):
    """Build the driven full-ATS Lindbladian in the interaction frame.

    Resonant: ``w_b = 2 w_a``, driven at ``w_b``. ``parity_protected``
    switches the nonlinearity to ``cos(phi_a) sin(phi_b)`` (see
    :func:`_nonlinear_op`). ``integrate_resonant`` takes the resonant part of
    the nonlinearity out of the frame and integrates it with the drive, and
    ``keep_staircase`` keeps a subset of the frame's eigenvectors (see
    :func:`_interaction_frame_ops`).

    Returns
    -------
    H_I : time-dependent dynamiqs operator
        Driving part of the Hamiltonian.
    jump_ops_I : list
        Time-dependent Lindblad jump operators
        ``[sqrt(kappa_1) a, sqrt(kappa_b) b]``.
    jump_ops_LdL_I : list
        Precomputed ``L^dag L`` operators, for ``dq.mesolve_fast`` (pass as
        ``jump_ops_LdL`` to ``ChebAr``).
    output_phase : jax array
        Per-basis-state phase undoing the frame rotation after one block
        (pass as ``output_phase`` to ``ChebAr``).
    V : numpy array
        Eigenbasis of the static Hamiltonian (frame transformation).
    T_block : float
        Duration of one Floquet block, ``n_periods * 2*pi / w_a``.
    params : dict
        Derived quantities (``g``, ``g2``, ``kappa_1``, ``kappa_2``,
        ``epsilon_d``, ``w_b``, ``T_drive``) and ``parity_protected``, for
        reference.
    """
    params, T_block = _derived_params(
        alpha_sq, w_a, kappa_b, E_J, phi_a, phi_b, epsilon_p, n_periods
    )
    params["parity_protected"] = parity_protected
    params["integrate_resonant"] = integrate_resonant
    ops = _interaction_frame_ops(
        n_a=n_a, n_b=n_b, w_a=w_a, w_b=params["w_b"], w_d=params["w_d"],
        epsilon_d=params["epsilon_d"], kappa_1=params["kappa_1"], kappa_b=kappa_b,
        E_J=E_J, phi_a=phi_a, phi_b=phi_b, epsilon_p=epsilon_p, T_block=T_block,
        parity_protected=parity_protected, integrate_resonant=integrate_resonant,
        keep_staircase=keep_staircase,
    )
    params["k_kept"] = int(len(ops[3]))  # basis size the state lives in (n_a n_b unless pruned)
    return (*ops, T_block, params)


def build_ats_parity_protected_hamiltonian_interaction(**kwargs):
    """:func:`build_ats_hamiltonian_interaction` with ``parity_protected=True``."""
    return build_ats_hamiltonian_interaction(parity_protected=True, **kwargs)


def build_ats_cos_sin_4ej_hamiltonian_interaction(E_J=E_J, **kwargs):
    """The ``cos(phi_a) sin(phi_b)`` nonlinearity with twice the Josephson prefactor of the full ATS:

        H_s = w_a a^dag a + w_b b^dag b - 4 E_J sin(epsilon_p) [cos(phi_a) sin(phi_b) - phi_b]

    in place of ``- 2 E_J sin(epsilon_p) [sin(phi_a + phi_b) - phi_a - phi_b]``. This is
    :func:`build_ats_hamiltonian_interaction` with ``parity_protected=True`` at Josephson
    energy ``2 E_J``. The ``x^2 y`` coefficient of ``cos(x) sin(y)`` is that of
    ``sin(x + y)`` (both ``-1/2``), so the derived ``g = sin(epsilon_p) (2 E_J) phi_a^2 phi_b``
    is the true two-photon coupling of this model, twice the full ATS's at equal
    ``epsilon_p``. ``epsilon_d = 2 alpha_sq g``, ``kappa_2`` and ``kappa_1`` follow it, so
    ``alpha_sq`` stays ``|alpha|^2``. ``params["E_J"]`` is the ``E_J`` passed here, not the
    doubled one, and ``params["ej_prefactor"] = 4.0`` marks the model (numbers only: the
    pipelines cast every ``params`` value to a number). Other keywords
    (``integrate_resonant``, ``keep_staircase``, ...) go to the wrapped builder.
    """
    if "parity_protected" in kwargs:
        raise TypeError("cos_sin_4ej fixes parity_protected=True")
    ops = build_ats_hamiltonian_interaction(parity_protected=True, E_J=2 * E_J, **kwargs)
    ops[-1].update(E_J=E_J, ej_prefactor=4.0)
    return ops


def build_ats_cos_sin_4ej_hamiltonian_interaction_split(**kwargs):
    """:func:`build_ats_cos_sin_4ej_hamiltonian_interaction` with ``integrate_resonant=True``."""
    return build_ats_cos_sin_4ej_hamiltonian_interaction(integrate_resonant=True, **kwargs)


def build_ats_hamiltonian_interaction_split(**kwargs):
    """:func:`build_ats_hamiltonian_interaction` with ``integrate_resonant=True``:
    the frame is the static Hamiltonian minus the resonant part of the
    nonlinearity, which is integrated with the drive."""
    return build_ats_hamiltonian_interaction(integrate_resonant=True, **kwargs)


def build_ats_hamiltonian_interaction_detuned(
    n_a=25,
    n_b=11,
    alpha_sq=4.25,
    w_d=2*W_A,
    shift_a=1.0,
    shift_b=1.0,
    kappa_b=KAPPA_B,
    E_J=E_J,
    phi_a=PHI_A,
    phi_b=PHI_B,
    epsilon_p=0.1,
    n_periods=1,
    delta_b=0.0,
    integrate_resonant=False,
    keep_staircase=None,
):
    """Build the driven full-ATS Lindbladian in the interaction frame, with the
    bare frequencies detuned by multiples of the second-order RWA shifts.

    The drive frequency ``w_d`` is the input; with ``D_a``, ``D_b`` from
    :func:`_rwa_shifts`, the bare frequencies are

        w_a = w_d / 2 - shift_a * D_a
        w_b = w_d     - shift_b * D_b

    ``shift_a = shift_b = 1`` puts the *dressed* frequencies on resonance
    (:func:`build_ats_hamiltonian_interaction_compensated_shift`);
    ``shift_a = shift_b = 0`` is :func:`build_ats_hamiltonian_interaction` at
    ``w_a = w_d / 2``. The drive stays at ``w_d`` and the block at one period
    of the dressed storage mode, ``n_periods * 2*pi / (w_d/2)``, whatever the
    shifts. Full-ATS nonlinearity only: the shifts are not those of the
    parity-protected one.

    ``delta_b`` (angular, like the frequencies) moves the bare buffer further,
    ``w_b = w_d - shift_b * D_b + delta_b``: the buffer is pulled down by the
    cat's cross-Kerr, ``a_c n_a`` with ``a_c = 2 chi phi_a^2 phi_b^2``, so
    ``delta_b = a_c n`` (with ``shift_b = 1``) puts it back on resonance at
    ``n`` memory photons (``scripts/buffer_detuning_compensation.py``).
    ``integrate_resonant`` and ``keep_staircase`` are those of
    :func:`build_ats_hamiltonian_interaction`.

    Returns
    -------
    Same 7-tuple as :func:`build_ats_hamiltonian_interaction`. ``params``
    holds the *bare* ``w_a``, ``w_b``, the drive ``w_d``, ``D_a``, ``D_b``,
    ``shift_a`` and ``shift_b``.
    """
    # Everything but the mode frequencies is as on resonance, w_a = w_d / 2:
    # couplings, rates, epsilon_d, and T_drive = 2*pi / (w_d/2).
    Omega = w_d / 2
    params, T_block = _derived_params(
        alpha_sq, Omega, kappa_b, E_J, phi_a, phi_b, epsilon_p, n_periods
    )
    D_a, D_b = _rwa_shifts(params["g"], Omega, phi_a, phi_b)
    w_a = Omega - shift_a * D_a
    w_b = w_d - shift_b * D_b + delta_b
    params.update(w_a=w_a, w_b=w_b, D_a=D_a, D_b=D_b, shift_a=shift_a,
                  shift_b=shift_b, delta_b=delta_b, parity_protected=False,
                  integrate_resonant=integrate_resonant)
    ops = _interaction_frame_ops(
        n_a=n_a, n_b=n_b, w_a=w_a, w_b=w_b, w_d=w_d,
        epsilon_d=params["epsilon_d"], kappa_1=params["kappa_1"], kappa_b=kappa_b,
        E_J=E_J, phi_a=phi_a, phi_b=phi_b, epsilon_p=epsilon_p, T_block=T_block,
        parity_protected=False, integrate_resonant=integrate_resonant,
        keep_staircase=keep_staircase,
    )
    params["k_kept"] = int(len(ops[3]))  # basis size the state lives in (n_a n_b unless pruned)
    return (*ops, T_block, params)


def build_ats_hamiltonian_interaction_compensated_shift(
    n_a=25,
    n_b=11,
    alpha_sq=4.25,
    w_d=2*W_A,
    kappa_b=KAPPA_B,
    E_J=E_J,
    phi_a=PHI_A,
    phi_b=PHI_B,
    epsilon_p=0.1,
    n_periods=1,
):
    """Build the driven full-ATS Lindbladian in the interaction frame,
    taking the shift of frequencies at RWA order 2 into account.

    :func:`build_ats_hamiltonian_interaction_detuned` at
    ``shift_a = shift_b = 1``: the bare frequencies are detuned by the
    second-order RWA shifts so that the *dressed* ones are on resonance,

        w_a = w_d / 2 - D_a  ->  w_a + D_a = w_d / 2
        w_b = w_d - D_b      ->  w_b + D_b = w_d = 2 (w_a + D_a)
    """
    return build_ats_hamiltonian_interaction_detuned(
        n_a=n_a, n_b=n_b, alpha_sq=alpha_sq, w_d=w_d, shift_a=1.0, shift_b=1.0,
        kappa_b=kappa_b, E_J=E_J, phi_a=phi_a, phi_b=phi_b,
        epsilon_p=epsilon_p, n_periods=n_periods,
    )


def _fock_frame(builder):
    """Registry adapter for a builder returning ``(Ham, jump_ops, T_block, params)``."""

    @functools.wraps(builder)
    def build(**kwargs):
        H, jump_ops, T_block, params = builder(**kwargs)
        return Lindbladian(H, jump_ops, T_block, params)

    return build


def _interaction_frame(builder):
    """Registry adapter for a builder returning the interaction-frame 7-tuple."""

    @functools.wraps(builder)
    def build(**kwargs):
        H, jump_ops, jump_ops_LdL, output_phase, V, T_block, params = builder(**kwargs)
        return Lindbladian(H, jump_ops, T_block, params, jump_ops_LdL, output_phase, V)

    return build


#: Builders by name, for pipelines that take the model as a parameter
#: (``solve_point_ks(hamiltonian=...)``). Each takes the keyword signature
#: ``(n_a, n_b, alpha_sq, kappa_b, epsilon_p, n_periods, ...)`` of the builder
#: it wraps and returns a :class:`~floquet_lindblad.models.base.Lindbladian`.
HAMILTONIANS = {
    "lab": _fock_frame(build_ats_hamiltonian),
    "rotating": _fock_frame(build_ats_hamiltonian_rotating),
    "interaction": _interaction_frame(build_ats_hamiltonian_interaction),
    "interaction_split": _interaction_frame(build_ats_hamiltonian_interaction_split),
    "parity_protected": _interaction_frame(
        build_ats_parity_protected_hamiltonian_interaction
    ),
    "compensated_shift": _interaction_frame(
        build_ats_hamiltonian_interaction_compensated_shift
    ),
    "detuned": _interaction_frame(build_ats_hamiltonian_interaction_detuned),
    "cos_sin_4ej": _interaction_frame(build_ats_cos_sin_4ej_hamiltonian_interaction),
    "cos_sin_4ej_split": _interaction_frame(build_ats_cos_sin_4ej_hamiltonian_interaction_split),
}
