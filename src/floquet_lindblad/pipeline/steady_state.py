"""One Floquet steady state with ``KrylovSchurLindblad``, by projecting out the bit-flip eigenvector.

Implements ``docs/steady_state_deflation.md`` §4 for one sweep point. It is a
task separate from the rate: it takes the bit-flip Ritz vector ``q`` and the
rate of an earlier :func:`~floquet_lindblad.pipeline.krylov_schur.solve_point_ks`
run at the same point and in the same model (``want_x_ritz``, ``want_V``;
:func:`steady_state_kwargs` builds the call from that result), rebuilds the
model, and runs Krylov-Schur on ``P Phi P``, with ``P`` the orthogonal
projector off ``q``, from the identity. The fixed point ``y`` of that map
misses the steady state's component along ``q``; it is added back from a long
raw propagation, ``c = <q, Phi^n y> / (1 - mu^n)`` (§3).

The return value is plain numpy / python, like the rate pipeline's: the
correction ``c``, the checks of §7 (physical state, fixed point of the raw
map), Fock-basis observables and the reduced density matrices of the two
modes. The full state travels only with ``want_rho``.

``deflate=False`` runs the same solve on the raw map, without ``q``: the
reference of §7 where the bit-flip gap ``1 - mu_bf`` per period is large
enough for Krylov-Schur to separate the steady state from the bit-flip mode.
"""

import numpy as np

from floquet_lindblad.pipeline.common import error_entry

#: Settings of a `solve_point_ks` result that the steady state reuses (same model, same tier).
_SHARED_SETTINGS = (
    "m", "k", "res_tol", "res_tol_loop", "max_cycles", "max_cycles_loop",
    "rtol_loop", "atol_loop", "rtol_final", "atol_final", "ode_method",
)


def _real(v):
    """Real part of a float, a complex, or a complex serialized as ``{"real", "imag"}`` (``io``)."""
    if isinstance(v, dict):
        return float(v["real"])
    return float(complex(v).real)


def steady_state_kwargs(rate_result, hamiltonian=None, **overrides):
    """Keyword arguments of :func:`solve_steady_state_ks` from a :func:`solve_point_ks` result.

    The result must carry ``x_ritz`` and ``V`` (``want_x_ritz``, ``want_V``;
    ``V`` is ``None`` for a builder without a frame transformation). Same
    coordinates, ``kappa_b``, integrator tier and Krylov sizes as the rate run,
    so that ``q`` is an eigenvector of the map being deflated (§4). The rate
    is the main ``rate``, not ``rate_bf`` (biased by about ``1 / rq_snr``).

    ``hamiltonian``: the builder, when the rate run used a callable (its
    result only keeps the name). ``overrides`` replace any entry.
    """
    r = rate_result
    if "error" in r:
        raise ValueError(f"the rate run failed: {r['error']}")
    if "x_ritz" not in r or "V" not in r:
        raise ValueError("the rate result has no x_ritz / V: run solve_point_ks with want_x_ritz and want_V")
    if hamiltonian is None:
        from floquet_lindblad.models import HAMILTONIANS

        if r["hamiltonian"] not in HAMILTONIANS:
            raise ValueError(f"rate run used builder {r['hamiltonian']!r}, not in HAMILTONIANS: pass `hamiltonian`")
        hamiltonian = r["hamiltonian"]
    kw = dict(
        alpha_sq=r["alpha_sq"], eps_p=r["eps_p"], n_a=r["n_a"], n_b=r["n_b"], kappa_b=r["kappa_b"],
        hamiltonian=hamiltonian, q=r["x_ritz"], V_q=r["V"], rate=_real(r["rate"]),
        **{key: r["settings"][key] for key in _SHARED_SETTINGS if key in r["settings"]},
    )
    kw.update(overrides)
    return kw


def _solve_by_cycle(solver, *, deadline, max_cycles, x0=None, state=None, log=print, **kw):
    """``solver.solve`` one cycle at a time, stopping before the wall-clock ``deadline`` (a ``time.time()``).

    Resuming the returned ``state`` cycle after cycle is the same iteration as
    one multi-cycle call (``pipeline.satellite.converge_slow_modes`` relies on
    it too). The next cycle is not started when the last one, repeated, would
    end past ``deadline``. Returns the last ``solve`` output, with ``history``
    and ``n_cycles`` over all its cycles, and whether the deadline stopped it.
    """
    import time

    history, out, stopped = [], None, False
    for _ in range(max_cycles):
        t = time.time()
        out = solver.solve(x0 if out is None else None, state=state if out is None else out["state"],
                           max_cycles=1, log=log, **kw)
        history += out["history"]
        if out["converged"]:
            break
        if time.time() + (time.time() - t) > deadline:
            stopped = True
            break
    out.update(history=history, n_cycles=len(history))
    return out, stopped


def _fock_observables(M, V, n_a, n_b, k_top):
    """Fock-basis populations, reduced density matrices and moments of the state ``M``.

    ``M`` is written in the basis ``V`` (``rho_fock = V M V^dag``, ``V`` of
    shape ``(n_a n_b, N)``; ``None``: already Fock). The full Fock matrix is
    never formed: a pruned basis keeps ``N`` well below ``n_a n_b``.
    """
    W = np.eye(n_a * n_b) if V is None else np.asarray(V)
    W = W.reshape(n_a, n_b, -1)
    X = np.einsum("ibk,kl->ibl", W, M)
    p = np.einsum("ibl,ibl->ib", X, W.conj()).real  # Fock populations p(n_a, n_b)
    rho_a = np.einsum("ibl,jbl->ij", X, W.conj())
    rho_b = np.einsum("ibl,icl->bc", X, W.conj())
    p_a, p_b = p.sum(axis=1), p.sum(axis=0)
    na, nb = np.arange(n_a), np.arange(n_b)
    # <a> = sum_m sqrt(m) rho[m, m-1], <a^2> = sum_m sqrt(m (m-1)) rho[m, m-2]
    a_mean = complex(np.sum(np.sqrt(na[1:]) * np.diagonal(rho_a, -1)))
    a2_mean = complex(np.sum(np.sqrt(na[2:] * (na[2:] - 1)) * np.diagonal(rho_a, -2)))
    b_mean = complex(np.sum(np.sqrt(nb[1:]) * np.diagonal(rho_b, -1)))
    return {
        "n_a_mean": float(na @ p_a),
        "n_b_mean": float(nb @ p_b),
        "parity_a": float(((-1.0) ** na) @ p_a),
        "a_mean": a_mean,
        "a2_mean": a2_mean,
        "b_mean": b_mean,
        "fock_weight_a": p_a,
        "fock_weight_b": p_b,
        "tail_a": float(p_a[-k_top:].sum()),
        "tail_b": float(p_b[-k_top:].sum()),
        "rho_a": rho_a,
        "rho_b": rho_b,
    }


def solve_steady_state_ks(
    *,
    alpha_sq,
    eps_p,
    n_a,
    n_b,
    q=None,
    rate=None,
    V_q=None,
    kappa_b=None,
    hamiltonian="interaction",
    deflate=True,
    # Krylov-Schur, as in `solve_point_ks`
    m=50,
    k=12,
    res_tol=1e-10,
    max_cycles=35,
    rtol_loop=1e-9,
    atol_loop=1e-10,
    res_tol_loop=1e-8,
    max_cycles_loop=None,
    rtol_final=1e-11,
    atol_final=1e-12,
    max_solve_seconds=None,
    # the correction c and the checks, at the final tolerance
    n_c=50,
    fixed_point_blocks=(1, 50),
    ritz_floor_factor=10.0,
    q_span_tol=1e-6,
    k_top=3,
    ode_method="Tsit5",
    want_rho=False,
    want_V=False,
):
    """Steady state of one parameter point (``docs/steady_state_deflation.md`` §4).

    Parameters
    ----------
    alpha_sq, eps_p, n_a, n_b, kappa_b, hamiltonian
        The point and the model, exactly as in the rate run that produced
        ``q`` (``hamiltonian``: a ``models.HAMILTONIANS`` key or a builder,
        e.g. a staircase-pruned one).
    q : array
        The bit-flip Ritz vector ``x_ritz`` of that run (unit norm, Hermitian,
        traceless), written in the basis ``V_q``.
    rate : float or complex
        The rate of that run (its ``rate``), giving ``mu = exp(-rate T)``.
    V_q : array, optional
        The basis ``q`` is written in (the rate run's ``V``). ``q`` is rotated
        into this run's basis: ``eigh`` fixes the eigenvectors only up to a
        phase, so a rebuilt model may differ from the rate run's by phases.
        ``q`` must keep its norm to ``q_span_tol``, else the kept eigenvectors
        differ and the task fails.
    deflate : bool
        ``False``: no ``q`` and no correction; Krylov-Schur on the raw map.
        Only valid when ``1 - mu_bf`` per period is resolvable (the reference
        of §7).
    m, k, res_tol, max_cycles, rtol_loop, atol_loop, res_tol_loop, max_cycles_loop, rtol_final, atol_final, ode_method
        As in ``solve_point_ks``: cycles at the loop tolerance, then polishing
        at the final one, resuming the kept subspace.
    max_solve_seconds : float, optional
        Wall-clock budget of the two Krylov-Schur phases (``None``: no limit),
        checked between cycles: no cycle starts that would, at the duration of
        the last one, end past it. When it stops the solve, polishing is
        skipped and the correction and the checks run on the unconverged
        vector (``stopped_early``); they are not part of the budget.
    n_c : int
        Periods of raw propagation for ``c``: the signal ``c (1 - mu^n)``
        grows with ``n`` above the integrator error (§3, §6).
    fixed_point_blocks : tuple of int
        Block lengths of the fixed-point check of the raw map (§7). An error
        along a slow mode only shows on a long block.
    ritz_floor_factor : float
        ``below_tolerance_floor`` when ``1 - mu_bf < ritz_floor_factor * rtol_final``:
        the rate, hence ``c``, is then not resolved (§6.1).
    want_rho, want_V : bool
        Ship the state (in the basis ``V``) / the basis back. Off by default:
        the reduced density matrices ``rho_a``, ``rho_b`` always travel.

    Returns
    -------
    dict
        Plain numpy / python. ``c`` (its sign follows that of ``q``), ``c_1``
        (the same from one period, noisier), ``c_err_bound`` (a bound on the
        error of ``c`` from the longest fixed-point check: the component of
        the state along ``q`` is undetermined where it exceeds ``|c|``),
        ``mu_bf``; the deflated solve
        (``mu``, ``one_minus_mu``, ``res_rel``, ``converged``, ``stopped_early``,
        ``n_apply``, ``ritz_theta``); ``q_res_rel_1`` (how far ``q`` is from an eigenvector
        of this map, the ``g`` of §6.2); the checks (``trace``,
        ``anti_hermitian``, ``eig_min``, ``purity``, ``fixed_point``; in a
        pruned ATS basis also ``n_traps``, ``trap_weight_q`` and
        ``trap_weight_rho``, see ``models.staircase.trap_report``: a ``q``
        with weight on the traps is a truncation artefact, not the bit flip);
        and the observables of :func:`_fock_observables`.
    """
    import time

    import jax
    import jax.numpy as jnp

    from floquet_lindblad.models import HAMILTONIANS
    from floquet_lindblad.models.base import transform_vectorized_state
    from floquet_lindblad.solvers.krylov_schur import COMPLEX, KrylovSchurLindblad

    def py(v):
        """0-d jax/numpy scalar -> plain python float/complex."""
        a = np.asarray(v)
        return complex(a) if np.iscomplexobj(a) else float(a)

    lines = []

    def log(s):
        print(s)
        lines.append(s)

    t0 = time.time()

    # --- the model of the rate run, ONE drive period per block ----------------
    if callable(hamiltonian):
        builder, hamiltonian = hamiltonian, hamiltonian.__name__
    else:
        builder = HAMILTONIANS[hamiltonian]
    lind = builder(
        n_a=n_a,
        n_b=n_b,
        alpha_sq=alpha_sq,
        epsilon_p=eps_p,
        n_periods=1,
        **({} if kappa_b is None else {"kappa_b": kappa_b}),
    )
    V, T_block, params = lind.V, lind.T_block, lind.params
    dims = tuple(int(d) for d in lind.H.dims)
    kappa_b = params["kappa_b"]

    solver = KrylovSchurLindblad(
        lind.H,
        lind.jump_ops,
        T_block,
        jump_ops_LdL=lind.jump_ops_LdL,
        dims=dims,
        output_phase=lind.output_phase,
        rtol=rtol_loop,
        atol=atol_loop,
        ode_method=ode_method,
    )
    N = solver.N
    t_build = time.time() - t0

    # --- q in this run's basis, and how good an eigenvector it is here --------
    t1 = time.time()
    q_info = {}
    if deflate:
        if q is None or rate is None:
            raise ValueError("deflate=True needs q and rate, from a solve_point_ks run with want_x_ritz")
        q = np.asarray(q)
        if V_q is not None and V is not None:
            q = transform_vectorized_state(q, np.asarray(V_q), np.asarray(V))
        q = jnp.asarray(q, dtype=COMPLEX)
        if q.shape != (solver.dim,):
            raise ValueError(f"q has shape {q.shape}, this basis needs ({solver.dim},)")
        q_norm = float(jnp.linalg.norm(q))
        if abs(q_norm - 1) > q_span_tol:
            raise ValueError(f"q has norm {q_norm:.8f} in this basis: its kept eigenvectors differ "
                             "from the rate run's (staircase, pool or model)")
        q = solver.normalize(solver.project_traceless(solver.hermitize(q)))
        # the g of §6.2: residual of q on one period, trace projection, final tolerance
        chk = solver.residual_check(q, n_blocks=1, rtol=rtol_final, atol=atol_final)
        mu_bf = float(np.exp(-_real(rate) * T_block))
        q_info = {
            "q_norm_in_basis": q_norm,
            "q_res_rel_1": float(chk["res_rel"]),
            "q_mu_RQ_1": py(chk["mu_RQ"]),
            "rate_in": _real(rate),
            "mu_bf": mu_bf,
        }
        log(f"-- q: norm {q_norm:.10f} in this basis, one-period residual {q_info['q_res_rel_1']:.2e}, "
            f"1 - mu_bf = {1 - mu_bf:.3e} per period")
        solver.set_projector(q)
    else:
        solver.set_projector(None)
    t_q = time.time() - t1

    # --- deflated solve from the identity: two tolerance phases ---------------
    x0 = solver.id_vec / N  # trace one: the only eigenvector of P Phi P with a trace is the target
    same_tol = (rtol_loop, atol_loop) == (rtol_final, atol_final)
    if max_cycles_loop is None:
        max_cycles_loop = max(1, max_cycles // 2)
    t2 = time.time()
    deadline = None if max_solve_seconds is None else t2 + max_solve_seconds

    def solve(**kw):
        if deadline is None:
            return solver.solve(log=log, **kw), False
        return _solve_by_cycle(solver, deadline=deadline, log=log, **kw)

    out, stopped_early = solve(
        x0=x0,
        m=m,
        k=k,
        res_tol=res_tol if same_tol else res_tol_loop,
        max_cycles=max_cycles if same_tol else max_cycles_loop,
    )
    history = list(out["history"])
    n_cycles_loop = out["n_cycles"]
    if not same_tol and not stopped_early:
        log(f"-- switching integrator tolerance to rtol={rtol_final:g}, atol={atol_final:g}")
        solver.set_tolerance(rtol_final, atol_final)
        out, stopped_early = solve(
            state=out["state"],
            m=m,
            k=k,
            res_tol=res_tol,
            max_cycles=max(1, max_cycles - n_cycles_loop),
        )
        history += list(out["history"])
    if stopped_early:
        log(f"-- stopped by max_solve_seconds = {max_solve_seconds:.0f} after {out['n_apply']} applications, "
            f"res_rel {out['res_rel']:.1e}: correction and checks on the unconverged vector")
    t_solve = time.time() - t2

    x = out["x_ritz"]
    y = x / jnp.vdot(solver.id_vec, x)  # vdot(id_vec, vec(M)) = Tr M

    # --- §3: the component along q, from a long raw propagation ---------------
    t3 = time.time()
    if deflate:
        s_0 = jnp.vdot(q, y)  # zero up to round-off: y is projected
        Py = solver.apply_raw(y, n_blocks=1, rtol=rtol_final, atol=atol_final)
        s_1 = jnp.vdot(q, Py)
        Py = solver.apply_raw(Py, n_blocks=n_c - 1, rtol=rtol_final, atol=atol_final)
        s_n = jnp.vdot(q, Py)
        c = py((s_n - s_0) / (1 - mu_bf**n_c))
        c_1 = py((s_1 - s_0) / (1 - mu_bf))
        rho = y + c * q
        log(f"-- c = {complex(c).real:.6e} (Im {complex(c).imag:.1e}) from {n_c} periods, "
            f"{complex(c_1).real:.6e} from one")
        q_info.update(c=c, c_1=c_1, c_signal=float(abs(s_n - s_0)), c_n_blocks=int(n_c),
                      below_tolerance_floor=bool(1 - mu_bf < ritz_floor_factor * rtol_final))
    else:
        rho = y
    solver.set_projector()  # back to the default, whatever comes next on this solver

    # --- §7: physical state, fixed point of the raw map -----------------------
    M = np.asarray(solver.unvec(rho))
    Mh = 0.5 * (M + M.conj().T)
    fixed_point = {
        int(n): float(solver.fixed_point_check(rho, n_blocks=n, rtol=rtol_final, atol=atol_final)["res_rel"])
        for n in fixed_point_blocks
    }
    checks = {
        "trace": complex(np.trace(M)),
        "anti_hermitian": float(np.linalg.norm(M - Mh) / np.linalg.norm(M)),
        "eig_min": float(np.linalg.eigvalsh(Mh).min()),
        "purity": float(np.vdot(Mh, Mh).real),
        "fixed_point": fixed_point,
    }
    if deflate:
        # An error dc on c shows in the n-block fixed-point residual as dc (1 - mu^n) q, so the residual
        # bounds it. On the loose grid tier, c was resolved (bound < 0.1 |c|) only for 1 - mu^50 >~ 1e-3.
        n_fp = max(fixed_point)
        q_info["c_err_bound"] = float(fixed_point[n_fp] * np.linalg.norm(M) / abs(1 - mu_bf**n_fp))
    log("-- checks: trace {:.12f}, anti-Hermitian {:.1e}, smallest eigenvalue {:.2e}, fixed point {}".format(
        checks["trace"].real, checks["anti_hermitian"], checks["eig_min"],
        ", ".join(f"{n} blocks {r:.1e}" for n, r in fixed_point.items())))
    # A pruned basis (V with fewer columns than the pool) can trap population: its jumps drop what
    # leaves the kept span (`models.staircase.trap_report`). A vector with weight on the traps is
    # suspect: 0.56 for a spurious slowest mode on the cluster, <= 3e-8 for genuine ones.
    if V is not None and np.shape(V)[1] < np.shape(V)[0] and {"kappa_1", "kappa_b"} <= params.keys():
        from floquet_lindblad.models.staircase import pool_jumps, trap_report

        jumps = pool_jumps(n_a, n_b, float(np.real(params["kappa_1"])), float(np.real(params["kappa_b"])))
        rep = trap_report(np.asarray(V), jumps, x=[np.asarray(rho)] + ([np.asarray(q)] if deflate else []))
        checks.update(n_traps=rep["n_traps"], trap_weight_rho=rep["weight"][0],
                      trap_weight_q=rep["weight"][1] if deflate else None)
        log(f"-- traps of the pruned basis: {rep['n_traps']}, weight of rho {rep['weight'][0]:.1e}"
            + (f", of q {rep['weight'][1]:.1e}" if deflate else ""))
    t_checks = time.time() - t3

    obs = _fock_observables(Mh, V, n_a, n_b, k_top) if V is not None or dims == (n_a, n_b) else {}

    theta = np.asarray(out["ritz"]["theta"])
    res = {
        # sweep coordinates
        "alpha_sq": float(alpha_sq),
        "eps_p": float(eps_p),
        "kappa_b": float(kappa_b),
        "hamiltonian": hamiltonian,
        "n_a": int(n_a),
        "n_b": int(n_b),
        "N": int(N),
        "deflate": bool(deflate),
        # the deflated solve: its target is the eigenvalue 1
        "mu": complex(out["mu"]),
        "one_minus_mu": float(1 - complex(out["mu"]).real),
        "res_rel": float(out["res_rel"]),
        "converged": bool(out["converged"]),
        "stopped_early": bool(stopped_early),
        "ritz_theta": theta[np.argsort(-np.abs(theta))],
        "n_apply": int(out["n_apply"]),
        "n_cycles": len(history),
        "n_cycles_loop": int(n_cycles_loop),
        "res_hist": np.array([h["res_rel"] for h in history]),
        "apply_hist": np.array([h["n_apply"] for h in history]),
        **q_info,
        **checks,
        **obs,
        "k_top": int(k_top),
        "log": lines,
        "params": {kk: py(v) for kk, v in params.items()},
        "T_block": py(T_block),
        "settings": {
            "n_a": n_a, "n_b": n_b, "m": m, "k": k, "deflate": deflate,
            "res_tol": res_tol, "res_tol_loop": res_tol_loop,
            "max_cycles": max_cycles, "max_cycles_loop": max_cycles_loop,
            "rtol_loop": rtol_loop, "atol_loop": atol_loop,
            "rtol_final": rtol_final, "atol_final": atol_final, "max_solve_seconds": max_solve_seconds,
            "n_c": n_c, "fixed_point_blocks": list(fixed_point_blocks),
            "ritz_floor_factor": ritz_floor_factor, "q_span_tol": q_span_tol,
            "ode_method": ode_method,
        },
        "timings_s": {
            "build": t_build,
            "q_check": t_q,
            "solve": t_solve,
            "correction_and_checks": t_checks,
            "total": time.time() - t0,
        },
        "device": str(jax.devices()[0]),
    }
    if want_rho:
        res["rho"] = M
    if want_V:
        res["V"] = None if V is None else np.asarray(V)
    return res


#: Keys copied onto an `error_entry` so a failed point still says where it was.
_COORD_KEYS = ("alpha_sq", "eps_p", "kappa_b", "hamiltonian", "n_a", "n_b", "deflate")


def solve_steady_state_ks_safe(**kwargs):
    """`solve_steady_state_ks`, returning a failure instead of raising it (the Ray task to submit)."""
    try:
        return solve_steady_state_ks(**kwargs)
    except Exception as exc:  # noqa: BLE001 - one bad point must not sink the sweep
        coords = {k: kwargs.get(k) for k in _COORD_KEYS}
        if callable(coords["hamiltonian"]):
            coords["hamiltonian"] = coords["hamiltonian"].__name__
        return error_entry(exc, **coords)
