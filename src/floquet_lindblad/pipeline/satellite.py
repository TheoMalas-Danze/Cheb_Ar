"""Metastable satellites of the full ATS: methods B and C of ``results/steady_state_wigner/FINDING_SATELLITES.md``.

The HHB Gaussian closure finds periodic orbits of the memory that coexist with
the cat (the satellites). Two tasks test them in the full quantum model:

- **Method B** (:func:`propagate_state_ks`): start on a closure satellite, a
  single-mode Gaussian for the memory (:func:`gaussian_state`) with the buffer
  in vacuum, or the closure's full two-mode Gaussian with the memory-buffer
  correlations (:func:`gaussian_state_two_mode`), and apply the raw
  one-period map ``Phi`` for many periods. The
  reduced states of both modes come back after every period: a satellite that
  exists keeps its weight over many ``1 / kappa_2`` and then decays slowly; a
  closure artefact collapses onto the cat within a few.
- **Method C** (:func:`slow_modes_ks`): the slowest eigenpairs of the
  trace-projected ``Phi``, beyond the bit flip (:func:`converge_slow_modes`).
  A metastable satellite is an extra eigenvalue close to 1, with an
  eigenvector carrying weight at large ``n_a``.

Both run in the frame and basis of the rate pipeline (``hamiltonian`` a
``models.HAMILTONIANS`` key or a builder). At ``t = nT`` the frame, the frame
rotating at ``(w_a, w_b)`` and the lab frame coincide
(``docs/steady_state_deflation.md`` §1), so a state given in the Fock basis at
``t = 0`` enters as ``V^dag rho V``. Both tasks stop after ``max_seconds`` and
return what they have, so a deadline does not lose the run.

The return values are plain numpy / python, like the other pipelines'.
"""

import numpy as np

from floquet_lindblad.pipeline.common import error_entry


def gaussian_state(mu, sigma2, sigma2_tilde, n_cut, n_big=400):
    """Single-mode Gaussian state with the closure's moments, in the Fock basis truncated to ``n_cut``.

    ``rho = D(mu) S(r e^{i theta}) rho_th(N) S^dag D(mu)^dag`` with
    ``S(z) = exp[(z^* a^2 - z a^dag^2) / 2]``. The moments are those of the HHB
    closure: ``mu = <a>``, ``sigma2 = <da da^dag>`` (anti-normally ordered,
    so ``<da^dag da> = sigma2 - 1``) and ``sigma2_tilde = <da^2>``. With
    ``n = sigma2 - 1`` and ``m = sigma2_tilde``::

        N + 1/2 = sqrt((n + 1/2)^2 - |m|^2),  cosh 2r = (n + 1/2) / (N + 1/2),  e^{i theta} = -m / |m|

    The state is built in ``n_big`` levels, then cut to ``n_cut`` and
    renormalized. Returns ``(rho, lost)``, ``lost`` being the weight above
    ``n_cut``. Raises on moments that are not a state
    (``(sigma2 - 1) sigma2 < |sigma2_tilde|^2``).
    """
    from scipy.linalg import expm

    n = float(sigma2) - 1.0
    m = complex(sigma2_tilde)
    det = (n + 0.5) ** 2 - abs(m) ** 2
    if det < 0.25 * (1 - 1e-12):
        raise ValueError(f"unphysical moments: (sigma2 - 1) sigma2 - |sigma2_tilde|^2 = {det - 0.25:.3e} < 0")
    N_half = np.sqrt(det)
    N_th = max(N_half - 0.5, 0.0)
    r = 0.5 * np.arccosh(min(max((n + 0.5) / N_half, 1.0), np.inf))
    theta = float(np.angle(-m)) if abs(m) > 0 else 0.0
    z = r * np.exp(1j * theta)

    a = np.diag(np.sqrt(np.arange(1, n_big)), 1).astype(complex)
    ad = a.conj().T
    k = np.arange(n_big)
    p_th = np.zeros(n_big)
    if N_th == 0:
        p_th[0] = 1.0
    else:
        p_th = (N_th / (N_th + 1)) ** k / (N_th + 1)
    S = expm(0.5 * (np.conj(z) * a @ a - z * ad @ ad))
    D = expm(complex(mu) * ad - np.conj(complex(mu)) * a)
    U = D @ S
    rho = (U * p_th[None, :]) @ U.conj().T
    rho_cut = rho[:n_cut, :n_cut]
    tr = float(np.trace(rho_cut).real)
    rho_cut = 0.5 * (rho_cut + rho_cut.conj().T) / tr
    return rho_cut, 1.0 - tr


def two_mode_covariance(sigma2_a, sigma2_tilde_a, sigma2_b, sigma2_tilde_b, c, d):
    """Symmetrized quadrature covariance ``V`` (order ``q_a, p_a, q_b, p_b``) from the closure's moments.

    ``sigma2_x = <dx dx^dag>`` (anti-normally ordered), ``sigma2_tilde_x = <dx^2>``,
    ``c = <da db>``, ``d = <da db^dag>``; ``q = (x + x^dag) / sqrt 2``,
    ``p = (x - x^dag) / (i sqrt 2)``, so ``[q, p] = i`` and the vacuum has ``V = 1/2``.
    """
    s2ta, s2tb, c, d = complex(sigma2_tilde_a), complex(sigma2_tilde_b), complex(c), complex(d)
    C = np.array([  # C_ij = <{x_i, x_j}> / 2 for x = (da, da^dag, db, db^dag)
        [s2ta, sigma2_a - 0.5, c, d],
        [sigma2_a - 0.5, np.conj(s2ta), np.conj(d), np.conj(c)],
        [c, np.conj(d), s2tb, sigma2_b - 0.5],
        [d, np.conj(c), sigma2_b - 0.5, np.conj(s2tb)],
    ])
    T = np.kron(np.eye(2), np.array([[1, 1], [-1j, 1j]]) / np.sqrt(2))
    return (T @ C @ T.T).real


def _williamson(V):
    """``V = S diag(nu_1, nu_1, nu_2, nu_2) S^T`` with ``S`` symplectic (``S Omega S^T = Omega``)."""
    from scipy.linalg import schur, sqrtm

    Om = np.kron(np.eye(2), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    Vh = np.real(sqrtm(V))
    Vih = np.linalg.inv(Vh)
    T, Z = schur(Vih @ Om @ Vih, output="real")  # antisymmetric: 2x2 blocks [[0, t], [-t, 0]]
    for k in range(2):
        if T[2 * k, 2 * k + 1] < 0:  # orient each block as Omega / nu
            Z[:, [2 * k, 2 * k + 1]] = Z[:, [2 * k + 1, 2 * k]]
            T = Z.T @ Vih @ Om @ Vih @ Z
    nu = np.array([1 / T[0, 1], 1 / T[2, 3]])
    S = Vh @ Z @ np.diag(np.repeat(1 / np.sqrt(nu), 2))  # S D S^T = V and S Omega S^T = Vh K Vh = Omega
    return S, nu, Om


def gaussian_state_two_mode(mu_a, mu_b, sigma2_a, sigma2_tilde_a, sigma2_b, sigma2_tilde_b, c, d,
                            n_a, n_b, n_big_a=200, n_big_b=70, p_min=1e-12):
    """Two-mode Gaussian state with the closure's first and second moments, Fock basis ``(n_a n_b)^2``.

    The memory-buffer correlations ``c = <da db>`` and ``d = <da db^dag>`` are
    kept (:func:`gaussian_state` builds one mode). With the Williamson form
    ``V = S diag(nu_1, nu_1, nu_2, nu_2) S^T`` and the polar split ``S = P O``,
    the state is ``D U_P U_O (rho_th(nu_1 - 1/2) x rho_th(nu_2 - 1/2)) U_O^dag U_P^dag D^dag``,
    each ``U = exp(-i xi^T A xi / 2)`` with ``exp(Omega A)`` the factor; it is
    applied to every thermal Fock pair of weight above ``p_min`` in
    ``n_big_a x n_big_b`` levels (``expm_multiply``), then cut to
    ``n_a x n_b`` (memory first, as in ``dq.tensor``) and renormalized.

    Returns ``(rho, lost, info)``: ``lost`` is the weight cut away (above the
    box plus the thermal pairs dropped); ``info`` has ``nu`` and the purity.
    Raises on moments that are not a state.
    """
    import scipy.sparse as sp
    from scipy.linalg import logm, sqrtm
    from scipy.sparse.linalg import expm_multiply

    V = two_mode_covariance(sigma2_a, sigma2_tilde_a, sigma2_b, sigma2_tilde_b, c, d)
    Om = np.kron(np.eye(2), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    ev = np.linalg.eigvalsh(V + 0.5j * Om)  # >= 0 for a state (uncertainty principle)
    if ev.min() < -1e-10:
        raise ValueError(f"unphysical moments: V + i Omega / 2 has eigenvalue {ev.min():.3e} < 0")
    S, nu, Om = _williamson(V)
    if np.abs(S @ Om @ S.T - Om).max() > 1e-9 or np.abs(S @ np.diag(np.repeat(nu, 2)) @ S.T - V).max() > 1e-9:
        raise RuntimeError("Williamson decomposition failed")
    P = np.real(sqrtm(S @ S.T))
    O = np.linalg.solve(P, S)

    def generator(F):
        A = -Om @ logm(F)
        if np.abs(A.imag).max() > 1e-9 or np.abs(A - A.T).max() > 1e-8:
            raise RuntimeError("no real quadratic generator for this symplectic factor")
        return 0.5 * (A.real + A.real.T)

    ida, idb = sp.identity(n_big_a, format="csr"), sp.identity(n_big_b, format="csr")
    la = sp.diags(np.sqrt(np.arange(1, n_big_a)), 1, format="csr")
    lb = sp.diags(np.sqrt(np.arange(1, n_big_b)), 1, format="csr")
    a, b = sp.kron(la, idb, format="csr"), sp.kron(ida, lb, format="csr")
    xi = [(a + a.T) / np.sqrt(2), (a - a.T) / (1j * np.sqrt(2)), (b + b.T) / np.sqrt(2), (b - b.T) / (1j * np.sqrt(2))]

    def quad(A):
        return 0.5 * sum(A[i, j] * (xi[i] @ xi[j]) for i in range(4) for j in range(4) if A[i, j] != 0)

    H_O, H_P = quad(generator(O)), quad(generator(P))
    G_D = complex(mu_a) * a.T - np.conj(complex(mu_a)) * a + complex(mu_b) * b.T - np.conj(complex(mu_b)) * b

    N_th = nu - 0.5
    def p_th(N, k):
        return (1.0 if k == 0 else 0.0) if N <= 0 else N**k / (N + 1) ** (k + 1)
    pairs = [(k1, k2, p_th(N_th[0], k1) * p_th(N_th[1], k2))
             for k1 in range(n_big_a // 4) for k2 in range(n_big_b // 4)]
    pairs = [x for x in pairs if x[2] >= p_min]
    weights = np.array([x[2] for x in pairs])
    vecs = np.zeros((n_big_a * n_big_b, len(pairs)), dtype=complex)
    for j, (k1, k2, _) in enumerate(pairs):
        vecs[k1 * n_big_b + k2, j] = 1.0
    vecs = expm_multiply(-1j * H_O, vecs)
    vecs = expm_multiply(-1j * H_P, vecs)
    vecs = expm_multiply(G_D, vecs)

    keep = (np.arange(n_big_a)[:, None] < n_a) & (np.arange(n_big_b)[None, :] < n_b)
    sub = vecs[keep.ravel()]  # (n_a n_b, pairs), memory-major
    rho = (sub * weights[None, :]) @ sub.conj().T
    tr = float(np.trace(rho).real)
    rho = 0.5 * (rho + rho.conj().T) / tr
    return rho, 1.0 - tr, {"nu": nu, "purity": float(1 / np.prod(2 * nu)), "n_thermal_pairs": len(pairs)}


def _reduced(R, n_a, n_b, xp=np):
    """Reduced matrices ``(Tr_b R, Tr_a R)`` of a two-mode Fock-basis matrix (memory first, as in ``dq.tensor``)."""
    R4 = R.reshape(n_a, n_b, n_a, n_b)
    return xp.einsum("ibjb->ij", R4), xp.einsum("ibic->bc", R4)


def _align_phase(X):
    """``X`` times the global phase that makes it closest to Hermitian, and the remaining defect.

    For ``X = e^{i phi} H`` with ``H`` Hermitian, ``<X^dag, X> = e^{2 i phi} ||H||^2``.
    An eigenvector of a real eigenvalue is Hermitian up to such a phase; one of a
    complex pair is not, and keeps a defect of order one.
    """
    phi = 0.5 * np.angle(np.vdot(X.conj().T, X))
    H = np.exp(-1j * phi) * X
    defect = float(np.linalg.norm(H - H.conj().T) / (2 * np.linalg.norm(H)))
    return H, defect


def converge_slow_modes(solver, x0, *, m, k, n_want, res_tol, max_cycles, max_seconds=None, log=print):
    """Thick-restarted Arnoldi until the ``n_want`` slowest Ritz pairs all have ``res_rel <= res_tol``.

    The solver's own stopping rule looks at one target. Here it is called one
    cycle at a time (``max_cycles=1``, resuming its ``state``), and the
    criterion is checked on the ``n_want`` Ritz values of largest modulus. Its
    restart keeps the target plus the ``k - 1`` Ritz vectors of largest
    modulus, so with ``n_want < k`` the wanted pairs are always in the kept
    subspace, and they are read from the returned ``state``.

    Returns a dict: ``theta`` and ``res_rel`` of the wanted pairs (by
    decreasing modulus), ``vectors`` (their unit-norm Ritz vectors, as
    returned by the solver's map, i.e. with its projector), ``converged``,
    ``n_apply``, ``n_cycles``, ``stopped_early`` (``max_seconds`` reached) and
    ``history`` (per cycle: applications and the wanted ``theta`` /
    ``res_rel``).
    """
    import time

    import jax.numpy as jnp

    from floquet_lindblad.solvers.krylov_schur import COMPLEX

    if not 1 <= n_want < k:
        raise ValueError(f"need 1 <= n_want < k, got n_want={n_want}, k={k}")
    log = log or (lambda *_: None)
    t0 = time.time()
    out = solver.solve(x0, m=m, k=k, res_tol=0.0, max_cycles=1, log=log)
    history = []
    stopped_early = converged = False
    for cycle in range(max_cycles):
        theta, res = np.asarray(out["ritz"]["theta"]), np.asarray(out["ritz"]["res"])
        top = np.argsort(-np.abs(theta))[:n_want]
        rel = res[top] / np.abs(theta[top])
        history.append({"n_apply": out["n_apply"], "theta": theta[top], "res_rel": rel})
        converged = bool(np.all(rel <= res_tol))
        log(f"-- slow modes after {out['n_apply']} applications: worst res_rel {rel.max():.2e} | "
            + " ".join(f"{abs(t):.6f}" for t in theta[top]))
        if converged or cycle == max_cycles - 1:
            break
        if max_seconds is not None and time.time() - t0 > max_seconds:
            stopped_early = True
            log(f"-- stopped after {time.time() - t0:.0f} s (max_seconds = {max_seconds})")
            break
        out = solver.solve(state=out["state"], m=m, k=k, res_tol=0.0, max_cycles=1, log=log)

    # The wanted pairs from the kept subspace: the restart of the last cycle keeps them as Ritz vectors.
    state = out["state"]
    k_s = int(state["k"])
    theta_s, Z, res_s = solver.ritz_pairs(state["B"], k_s)
    order = np.argsort(-np.abs(theta_s))[:n_want]
    Qk = jnp.asarray(state["Q"])[:k_s]
    vectors = [solver.normalize(Qk.T @ jnp.asarray(Z[:, i], dtype=COMPLEX)) for i in order]
    return {
        "theta": theta_s[order],
        "res_rel": res_s[order] / np.abs(theta_s[order]),
        "vectors": vectors,
        "converged": converged,
        "stopped_early": stopped_early,
        "n_apply": int(state["n_apply"]),
        "n_cycles": len(history),
        "history": history,
    }


def _build_solver(*, alpha_sq, eps_p, n_a, n_b, kappa_b, hamiltonian, rtol, atol, ode_method):
    """The model of one point (one period per block) and its ``KrylovSchurLindblad``."""
    from floquet_lindblad.models import HAMILTONIANS
    from floquet_lindblad.solvers.krylov_schur import KrylovSchurLindblad

    if callable(hamiltonian):
        builder, name = hamiltonian, hamiltonian.__name__
    else:
        builder, name = HAMILTONIANS[hamiltonian], hamiltonian
    lind = builder(
        n_a=n_a,
        n_b=n_b,
        alpha_sq=alpha_sq,
        epsilon_p=eps_p,
        n_periods=1,
        **({} if kappa_b is None else {"kappa_b": kappa_b}),
    )
    dims = tuple(int(d) for d in lind.H.dims)
    solver = KrylovSchurLindblad(
        lind.H,
        lind.jump_ops,
        lind.T_block,
        jump_ops_LdL=lind.jump_ops_LdL,
        dims=dims,
        output_phase=lind.output_phase,
        rtol=rtol,
        atol=atol,
        ode_method=ode_method,
    )
    return lind, solver, name


def _py(v):
    """0-d jax/numpy scalar -> plain python float/complex."""
    a = np.asarray(v)
    return complex(a) if np.iscomplexobj(a) else float(a)


def propagate_state_ks(
    *,
    alpha_sq,
    eps_p,
    n_a,
    n_b,
    kappa_b=None,
    hamiltonian="interaction_split",
    rho0_a=None,
    gaussian_a=None,
    gaussian_ab=None,
    n_big=400,
    n_periods=200,
    rtol=1e-9,
    atol=1e-10,
    ode_method="Dopri8",
    log_every=10,
    max_seconds=None,
    want_final_state=False,
):
    """Method B: apply the raw one-period map to a given initial state, many periods.

    Parameters
    ----------
    alpha_sq, eps_p, n_a, n_b, kappa_b, hamiltonian
        The point and the model, as in ``solve_point_ks``.
    rho0_a : array (n_a, n_a), optional
        Initial memory state, Fock basis, at ``t = 0``.
    gaussian_a : dict, optional
        Or the closure's moments ``{"mu", "sigma2", "sigma2_tilde"}``, turned
        into ``rho0_a`` by :func:`gaussian_state` (built in ``n_big`` levels).
        The buffer starts in vacuum with either.
    gaussian_ab : dict, optional
        Or the closure's full two-mode state, buffer and correlations included:
        the keyword arguments of :func:`gaussian_state_two_mode` (``mu_a``,
        ``mu_b``, ``sigma2_a``, ``sigma2_tilde_a``, ``sigma2_b``,
        ``sigma2_tilde_b``, ``c``, ``d``; optionally ``n_big_a``, ``n_big_b``).
    n_periods : int
        Periods to propagate (``T = 2 pi / w_a`` each).
    rtol, atol, ode_method
        Integrator of each period. Weights at the ``1e-6`` level need no
        tighter than the default.
    log_every : int
        Period interval of the progress line.
    max_seconds : float, optional
        Stop propagating after this long and return the periods done
        (``stopped_early``).
    want_final_state : bool
        Also ship the last state (``M_final``, in the basis ``V``) and ``V``,
        to continue the run later. About ``16 N^2`` bytes each.

    Returns
    -------
    dict
        Plain numpy / python. Per period ``0..n_done`` (index 0 is the initial
        state): ``rho_a`` (``(n_done + 1, n_a, n_a)``), ``rho_b``,
        ``n_a_mean``, ``n_b_mean``, ``a_mean``, ``trace``, ``t_ns``; plus the
        initial state's ``lost_fock`` (weight cut from the Gaussian by the box)
        and ``lost_basis`` (weight outside a pruned basis), and the usual
        ``params``, ``settings``, ``timings_s``, ``log``.
    """
    import time

    import jax
    import jax.numpy as jnp

    from floquet_lindblad.solvers.krylov_schur import COMPLEX

    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    lind, solver, name = _build_solver(alpha_sq=alpha_sq, eps_p=eps_p, n_a=n_a, n_b=n_b, kappa_b=kappa_b,
                                       hamiltonian=hamiltonian, rtol=rtol, atol=atol, ode_method=ode_method)
    V, T_block, params = lind.V, lind.T_block, lind.params
    t_build = time.time() - t0

    # --- the initial state: memory Gaussian (or given) x buffer vacuum, into the solver's basis -------------
    lost_fock = 0.0
    if gaussian_ab is not None:
        rho0, lost_fock, _ = gaussian_state_two_mode(**gaussian_ab, n_a=n_a, n_b=n_b)
        rho0_a, _ = _reduced(rho0, n_a, n_b)
    else:
        if rho0_a is None:
            if gaussian_a is None:
                raise ValueError("give rho0_a, gaussian_a or gaussian_ab")
            rho0_a, lost_fock = gaussian_state(gaussian_a["mu"], gaussian_a["sigma2"], gaussian_a["sigma2_tilde"],
                                               n_cut=n_a, n_big=n_big)
        rho0_a = np.asarray(rho0_a)
        if rho0_a.shape != (n_a, n_a):
            raise ValueError(f"rho0_a has shape {rho0_a.shape}, need ({n_a}, {n_a})")
        rho0_b = np.zeros((n_b, n_b))
        rho0_b[0, 0] = 1.0
        rho0 = np.kron(rho0_a, rho0_b)
    Vj = None if V is None else jnp.asarray(V, dtype=COMPLEX)
    M = jnp.asarray(rho0, dtype=COMPLEX) if Vj is None else Vj.conj().T @ jnp.asarray(rho0, dtype=COMPLEX) @ Vj
    lost_basis = float(1 - jnp.trace(M).real)
    x = solver.vec(M)
    log(f"-- initial state: <n_a> {np.real(np.trace(np.diag(np.arange(n_a)) @ rho0_a)):.3f}, "
        f"weight above n_a = {n_a}: {lost_fock:.1e}, outside the basis: {lost_basis:.1e}")

    @jax.jit
    def observe(x):
        M = solver.unvec(x)
        R = M if Vj is None else Vj @ M @ Vj.conj().T
        ra, rb = _reduced(R, n_a, n_b, xp=jnp)
        return ra, rb, jnp.trace(M)

    na, nb = np.arange(n_a), np.arange(n_b)
    rho_a, rho_b, trace = [], [], []

    def record(x):
        ra, rb, tr = observe(x)
        rho_a.append(np.asarray(ra))
        rho_b.append(np.asarray(rb))
        trace.append(complex(tr))

    record(x)
    t1 = time.time()
    n_done, stopped_early = 0, False
    for n in range(1, n_periods + 1):
        x = solver.propagate_raw(x)
        record(x)
        n_done = n
        if n % log_every == 0 or n == n_periods:
            ra = rho_a[-1]
            a_mean = complex(np.sum(np.sqrt(na[1:]) * np.diagonal(ra, -1)))
            log(f"period {n:5d} | <n_a> {np.real(np.diag(ra)) @ na:8.4f} | <a> {a_mean.real:+.4f}{a_mean.imag:+.4f}j | "
                f"<n_b> {np.real(np.diag(rho_b[-1])) @ nb:.4f} | trace {trace[-1].real:.10f} | "
                f"{(time.time() - t1) / n:.1f} s/period")
        if max_seconds is not None and time.time() - t0 > max_seconds:
            stopped_early = n < n_periods
            if stopped_early:
                log(f"-- stopped after {n} periods, {time.time() - t0:.0f} s (max_seconds = {max_seconds})")
            break
    t_prop = time.time() - t1

    rho_a, rho_b = np.array(rho_a), np.array(rho_b)
    p_a = np.real(np.diagonal(rho_a, axis1=1, axis2=2))
    p_b = np.real(np.diagonal(rho_b, axis1=1, axis2=2))
    res = {
        "alpha_sq": float(alpha_sq),
        "eps_p": float(eps_p),
        "kappa_b": float(np.real(params["kappa_b"])),
        "hamiltonian": name,
        "n_a": int(n_a),
        "n_b": int(n_b),
        "N": int(solver.N),
        "gaussian_a": gaussian_a,
        "gaussian_ab": gaussian_ab,
        "lost_fock": float(lost_fock),
        "lost_basis": lost_basis,
        "n_done": int(n_done),
        "stopped_early": bool(stopped_early),
        "t_ns": np.arange(n_done + 1) * float(np.real(T_block)),
        "rho_a": rho_a,
        "rho_b": rho_b,
        "n_a_mean": p_a @ na,
        "n_b_mean": p_b @ nb,
        "a_mean": np.sum(np.sqrt(na[1:]) * np.diagonal(rho_a, -1, axis1=1, axis2=2), axis=1),
        "trace": np.array(trace),
        "log": lines,
        "params": {kk: _py(v) for kk, v in params.items()},
        "T_block": _py(T_block),
        "settings": {"n_a": n_a, "n_b": n_b, "n_periods": n_periods, "rtol": rtol, "atol": atol,
                     "ode_method": ode_method, "n_big": n_big, "max_seconds": max_seconds},
        "timings_s": {"build": t_build, "propagate": t_prop, "per_period": t_prop / max(n_done, 1),
                      "total": time.time() - t0},
        "device": str(jax.devices()[0]),
    }
    if want_final_state:
        res["M_final"] = np.asarray(solver.unvec(x))
        res["V"] = None if V is None else np.asarray(V)
    return res


def slow_modes_ks(
    *,
    alpha_sq,
    eps_p,
    n_a,
    n_b,
    kappa_b=None,
    hamiltonian="interaction_split",
    n_want=6,
    m=50,
    k=20,
    res_tol=1e-6,
    max_cycles=30,
    rtol=1e-9,
    atol=1e-10,
    ode_method="Dopri8",
    seed=0,
    x0_gaussian_ab=None,
    max_seconds=None,
):
    """Method C: the ``n_want`` slowest eigenpairs of the trace-projected one-period map.

    The trace projection removes the eigenvalue 1 (the steady state), so the
    slowest pair is the bit flip; the next ones are the phase-flip pair and,
    if they exist, the metastable satellites. ``res_tol`` is the relative
    residual every wanted pair must reach: ``1e-6`` is plenty for the shape of
    an eigenvector, and the eigenvalue is then good to about ``res_tol^2``
    for a well-separated pair. The seed is the solver's random Hermitian
    traceless vector (``seed``), or with ``x0_gaussian_ab`` (the arguments of
    :func:`gaussian_state_two_mode`) the traceless part of that physical
    state: it overlaps the bit-flip, cat and satellite modes, and lacks the
    fast high-frequency content of a random vector.

    Returns
    -------
    dict
        Plain numpy / python. Per wanted mode (by decreasing ``|theta|``):
        ``theta``, ``rate`` (``-log(theta) / T``, complex for a pair),
        ``res_rel``, ``rho_a`` / ``rho_b`` (the reduced matrices of the
        eigenvector, Fock basis, after the global phase that makes it closest
        to Hermitian; trace zero) and ``hermitian_defect`` (about 0 for a
        real eigenvalue, order one for a complex pair); plus ``converged``,
        ``stopped_early``, ``n_apply``, ``history``, ``ritz_theta`` (all Ritz
        values of the last cycle), ``params``, ``settings``, ``timings_s``,
        ``log``.
    """
    import time

    import jax

    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    lind, solver, name = _build_solver(alpha_sq=alpha_sq, eps_p=eps_p, n_a=n_a, n_b=n_b, kappa_b=kappa_b,
                                       hamiltonian=hamiltonian, rtol=rtol, atol=atol, ode_method=ode_method)
    V, T_block, params = lind.V, lind.T_block, lind.params
    t_build = time.time() - t0

    if x0_gaussian_ab is None:
        x0 = solver.make_x0(seed=seed)
    else:
        import jax.numpy as jnp

        from floquet_lindblad.solvers.krylov_schur import COMPLEX

        rho0, _, _ = gaussian_state_two_mode(**x0_gaussian_ab, n_a=n_a, n_b=n_b)
        M0 = jnp.asarray(rho0, dtype=COMPLEX)
        if V is not None:
            Vj = jnp.asarray(V, dtype=COMPLEX)
            M0 = Vj.conj().T @ M0 @ Vj
        x0 = solver.normalize(solver.project_traceless(solver.hermitize(solver.vec(M0))))
        log(f"-- seed: traceless part of the two-mode Gaussian at <a> = {complex(x0_gaussian_ab['mu_a']):.4f}")

    t1 = time.time()
    out = converge_slow_modes(solver, x0, m=m, k=k, n_want=n_want, res_tol=res_tol,
                              max_cycles=max_cycles,
                              max_seconds=None if max_seconds is None else max_seconds - (time.time() - t0),
                              log=log)
    t_solve = time.time() - t1

    Vn = None if V is None else np.asarray(V)
    modes = []
    for th, rr, v in zip(out["theta"], out["res_rel"], out["vectors"]):
        X = np.asarray(solver.unvec(v))
        H, defect = _align_phase(X)
        R = H if Vn is None else Vn @ H @ Vn.conj().T
        ra, rb = _reduced(R, n_a, n_b)
        modes.append({
            "theta": complex(th),
            "rate": complex(-np.log(complex(th)) / float(np.real(T_block))),
            "res_rel": float(rr),
            "hermitian_defect": defect,
            "trace": complex(np.trace(H)),
            "rho_a": ra,
            "rho_b": rb,
        })
        log(f"-- mode |theta| {abs(th):.8f} arg {np.angle(th):+.2e} | rate {modes[-1]['rate'].real:.4e} /ns | "
            f"res_rel {rr:.1e} | Hermitian defect {defect:.1e} | n_a weight {np.abs(np.diag(ra)) @ np.arange(n_a):.2f}")

    return {
        "alpha_sq": float(alpha_sq),
        "eps_p": float(eps_p),
        "kappa_b": float(np.real(params["kappa_b"])),
        "hamiltonian": name,
        "n_a": int(n_a),
        "n_b": int(n_b),
        "N": int(solver.N),
        "modes": modes,
        "converged": out["converged"],
        "stopped_early": out["stopped_early"],
        "n_apply": out["n_apply"],
        "n_cycles": out["n_cycles"],
        "history": out["history"],
        "log": lines,
        "params": {kk: _py(v) for kk, v in params.items()},
        "T_block": _py(T_block),
        "settings": {"n_a": n_a, "n_b": n_b, "n_want": n_want, "m": m, "k": k, "res_tol": res_tol,
                     "max_cycles": max_cycles, "rtol": rtol, "atol": atol, "ode_method": ode_method,
                     "seed": seed, "x0_gaussian_ab": x0_gaussian_ab, "max_seconds": max_seconds},
        "timings_s": {"build": t_build, "solve": t_solve, "total": time.time() - t0},
        "device": str(jax.devices()[0]),
    }


#: Keys copied onto an `error_entry` so a failed task still says where it was.
_COORD_KEYS = ("alpha_sq", "eps_p", "kappa_b", "hamiltonian", "n_a", "n_b")


def _coords(kwargs):
    coords = {k: kwargs.get(k) for k in _COORD_KEYS}
    if callable(coords["hamiltonian"]):
        coords["hamiltonian"] = coords["hamiltonian"].__name__
    return coords


def propagate_state_ks_safe(**kwargs):
    """`propagate_state_ks`, returning a failure instead of raising it (the Ray task to submit)."""
    try:
        return propagate_state_ks(**kwargs)
    except Exception as exc:  # noqa: BLE001 - one bad task must not sink the others
        return error_entry(exc, **_coords(kwargs))


def slow_modes_ks_safe(**kwargs):
    """`slow_modes_ks`, returning a failure instead of raising it (the Ray task to submit)."""
    try:
        return slow_modes_ks(**kwargs)
    except Exception as exc:  # noqa: BLE001 - one bad task must not sink the others
        return error_entry(exc, **_coords(kwargs))
