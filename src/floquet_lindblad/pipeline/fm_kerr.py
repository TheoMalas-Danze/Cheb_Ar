"""The frequency-modulated Kerr resonator with ``KrylovSchurLindblad`` (``docs/fm_kerr.md``).

Two tasks:

* :func:`solve_point_fm_kerr` -- the slowest non-trivial stroboscopic decay
  rate of the periodic interaction-frame map ``F_I(T, 0)``
  (:mod:`floquet_lindblad.models.fm_kerr`, frame ``"a"`` or ``"b"``);
* :func:`lab_frame_check_fm_kerr` -- the frame change itself: lab-frame and
  frame-``"a"`` trajectories of one initial state, compared through
  ``rho_lab(t) = U(t) rho_I(t) U(t)^dag``.

Differences from :func:`~floquet_lindblad.pipeline.krylov_schur.solve_point_ks`
(the ATS bit-flip pipeline), all because the target need not be real here:

* the target is the Ritz value of largest **modulus** (``target="LM"``), not
  of largest real part: the arguments of the eigenvalues are frame dependent
  and arbitrary modulo ``2 pi``;
* the Ritz vector is **not** Hermitized (the eigenvector of a complex ``mu``
  is not Hermitian; its adjoint belongs to ``mu*``);
* rates are ``Gamma = -ln|mu| / T_block``; ``arg mu`` is reported but is not
  physical. No long-block / floor logic: the gap per period is ~0.1 here,
  far above any integrator tolerance.

Single mode, Fock basis, no ``output_phase``: the map iterated is the
uncorrected ``F_I(T, 0)``.
"""

import numpy as np

from floquet_lindblad.pipeline.common import error_entry


def _py(v):
    a = np.asarray(v)
    return complex(a) if np.iscomplexobj(a) else float(a)


def solve_point_fm_kerr(
    *,
    n_max,
    frame="a",
    n_periods=1,
    phys=None,
    # Krylov-Schur
    m=30,
    k=10,
    res_tol=1e-10,
    max_cycles=30,
    target="LM",
    # loop tolerance, then polish at the final one (resuming the kept subspace).
    # Default: one tolerance throughout. The kept block of a Krylov-Schur
    # decomposition is never recomputed, so a looser loop tolerance stays in
    # the Ritz value after polishing (CPU test: 3e-8 at rtol_loop = 1e-8 with
    # rtol_final = 1e-10 or 1e-12); only the final quotients see the tight one.
    rtol_loop=1e-11,
    atol_loop=1e-12,
    res_tol_loop=1e-8,
    max_cycles_loop=None,
    rtol_final=1e-11,
    atol_final=1e-12,
    n_blocks_final=5,
    n_ritz=10,
    seed=0,
    want_x_ritz=False,
    k_top=3,
    ode_method="Tsit5",
    require_gpu=True,
    label=None,
):
    """Slowest non-trivial eigenvalue of the ``n_periods``-period map of one frame.

    Parameters
    ----------
    n_max : int
        Fock truncation.
    frame : ``"a"`` or ``"b"``
        Interaction frame (``models/fm_kerr.py``); both give the same map.
    n_periods : int
        Modulation periods per block; the eigenvalues become ``mu**n_periods``
        and ``Gamma`` is unchanged (validation check).
    phys : dict, optional
        Overrides of the physical defaults of ``fm_kerr_params`` (e.g.
        ``{"A": 0.0}`` for the static check).
    n_ritz : int
        Number of final-cycle Ritz values (largest modulus) returned with
        their residuals, to compare against the dense spectrum.

    Returns
    -------
    dict
        Plain numpy / python. ``mu`` is the target Ritz value of ``P F_I P``
        (``P`` the trace projection), ``Gamma = -ln|mu| / T_block`` the rate,
        ``mu_RQ_1`` / ``mu_RQ_n`` the Rayleigh quotients of the Ritz vector on
        one and ``n_blocks_final`` blocks at the final tolerance, and
        ``Gamma_RQ_1`` / ``Gamma_RQ_n`` the rates read off them.
    """
    import time

    import jax

    from floquet_lindblad.models.fm_kerr import build_fm_kerr
    from floquet_lindblad.solvers.krylov_schur import KrylovSchurLindblad

    if frame not in ("a", "b"):
        raise ValueError(f"frame must be 'a' or 'b' (periodic), got {frame!r}")
    phys = dict(phys or {})
    lines = []

    def log(s):
        print(s)
        lines.append(s)

    t0 = time.time()
    lind = build_fm_kerr(n_max=n_max, frame=frame, n_periods=n_periods, **phys)
    T_block = lind.T_block
    solver = KrylovSchurLindblad(
        lind.H,
        lind.jump_ops,
        T_block,
        dims=(n_max,),
        output_phase=None,  # docs/fm_kerr.md §2: iterate the uncorrected F_I
        rtol=rtol_loop,
        atol=atol_loop,
        require_gpu=require_gpu,
        ode_method=ode_method,
    )
    x0 = solver.make_x0(seed=seed)
    t_build = time.time() - t0

    same_tol = (rtol_loop, atol_loop) == (rtol_final, atol_final)
    if max_cycles_loop is None:
        max_cycles_loop = max(1, max_cycles // 2)
    t1 = time.time()
    out = solver.solve(
        x0,
        m=m,
        k=k,
        res_tol=res_tol if same_tol else res_tol_loop,
        max_cycles=max_cycles if same_tol else max_cycles_loop,
        target=target,
        hermitize_ritz=False,
        log=log,
    )
    history = list(out["history"])
    n_cycles_loop = out["n_cycles"]
    t_loop = time.time() - t1

    t2 = time.time()
    if not same_tol:
        log(f"-- switching integrator tolerance to rtol={rtol_final:g}, atol={atol_final:g}")
        solver.set_tolerance(rtol_final, atol_final)
        out = solver.solve(
            state=out["state"],
            m=m,
            k=k,
            res_tol=res_tol,
            max_cycles=max(1, max_cycles - n_cycles_loop),
            target=target,
            hermitize_ritz=False,
            log=log,
        )
        history += list(out["history"])
    t_polish = time.time() - t2

    x_ritz = out["x_ritz"]
    mu = complex(out["mu"])

    t3 = time.time()
    res_1 = solver.residual_check(x_ritz, n_blocks=1, rtol=rtol_final, atol=atol_final)
    res_n = solver.residual_check(x_ritz, n_blocks=n_blocks_final, rtol=rtol_final, atol=atol_final)
    t_final = time.time() - t3
    mu_n = complex(_py(res_n["mu_RQ"]))

    # Final-cycle Ritz values, largest modulus first (residuals relative to |theta|).
    theta = np.asarray(out["ritz"]["theta"])
    res_abs = np.asarray(out["ritz"]["res"])
    order = np.argsort(-np.abs(theta))[:n_ritz]

    # Truncation check: Fock weights of the Ritz (eigen)matrix, row norms.
    X = np.asarray(solver.unvec(x_ritz))
    w = np.einsum("ij,ij->i", X, X.conj()).real
    w = w / w.sum()

    res = {
        "label": label,
        "frame": frame,
        "n_max": int(n_max),
        "n_periods": int(n_periods),
        "phys": {kk: float(v) for kk, v in phys.items()},
        "params": {kk: (v if isinstance(v, str) else _py(v)) for kk, v in lind.params.items()},
        "T_block": float(T_block),
        "mu": mu,
        "abs_mu": abs(mu),
        "arg_mu": float(np.angle(mu)),
        "Gamma": float(-np.log(abs(mu)) / T_block),
        "res_rel": float(out["res_rel"]),
        "converged": bool(out["converged"]),
        "mu_RQ_1": complex(_py(res_1["mu_RQ"])),
        "res_rel_1": float(_py(res_1["res_rel"])),
        "Gamma_RQ_1": float(-np.log(abs(complex(_py(res_1["mu_RQ"])))) / T_block),
        "mu_RQ_n": mu_n,
        "res_rel_n": float(_py(res_n["res_rel"])),
        "n_blocks_final": int(n_blocks_final),
        "Gamma_RQ_n": float(-np.log(abs(mu_n)) / (n_blocks_final * T_block)),
        "ritz_theta": theta[order],
        "ritz_res_rel": res_abs[order] / np.abs(theta[order]),
        "m": int(m),
        "k": int(k),
        "n_apply": int(out["n_apply"]),
        "n_cycles": len(history),
        "n_cycles_loop": int(n_cycles_loop),
        "res_hist": np.array([h["res_rel"] for h in history]),
        "apply_hist": np.array([h["n_apply"] for h in history]),
        "mu_hist": np.array([h["mu"] for h in history]),
        "log": lines,
        "fock_weight": w,
        "tail": float(w[-k_top:].sum()),
        "k_top": int(k_top),
        "settings": {
            "m": m, "k": k, "res_tol": res_tol, "max_cycles": max_cycles, "target": target,
            "rtol_loop": rtol_loop, "atol_loop": atol_loop, "res_tol_loop": res_tol_loop,
            "max_cycles_loop": max_cycles_loop, "rtol_final": rtol_final, "atol_final": atol_final,
            "n_blocks_final": n_blocks_final, "seed": seed, "ode_method": ode_method,
        },
        "timings_s": {
            "build": t_build, "loop": t_loop, "polish": t_polish, "final_RQ": t_final,
            "total": time.time() - t0,
        },
        "device": str(jax.devices()[0]),
    }
    if want_x_ritz:
        res["x_ritz"] = np.asarray(x_ritz)
    return res


def lab_frame_check_fm_kerr(
    *,
    n_max,
    n_periods=3,
    n_save_per_period=8,
    beta=1.0,
    phys=None,
    rtol=1e-11,
    atol=1e-12,
    ode_method="Tsit5",
    max_steps=10_000_000,
    label=None,
):
    """Propagate one state in the lab frame and in frame ``"a"``; compare through ``U(t)``.

    The initial state is the coherent state ``|beta>`` (``U(0) = 1``, so it is
    the same in both frames). Saved every ``T_mod / n_save_per_period`` over
    ``n_periods`` modulation periods. Returns the Frobenius distances
    ``||rho_lab(t) - U(t) rho_I(t) U(t)^dag||`` (the frame change), and, for
    contrast, ``||rho_lab(t) - rho_I(t)||`` at the stroboscopic times (what is
    left of ``S(NT)`` when ``w_0 / w_m`` is not an integer). This is the only
    check that tests the frame change rather than its internal consistency.
    The lab frame oscillates at ``w_a n``, hence the large ``max_steps``
    (dynamiqs' default of 1e5 is hit at ``n_max = 20`` within three periods).
    """
    import time

    import dynamiqs as dq
    import jax

    from floquet_lindblad.models.fm_kerr import build_fm_kerr, frame_phase

    dq.set_precision("double")
    phys = dict(phys or {})
    t0 = time.time()
    lab = build_fm_kerr(n_max=n_max, frame="lab", **phys)
    fa = build_fm_kerr(n_max=n_max, frame="a", **phys)
    p = fa.params
    T = p["T_mod"]
    tsave = np.linspace(0.0, n_periods * T, n_periods * n_save_per_period + 1)
    rho0 = dq.coherent_dm(n_max, beta)
    method = getattr(dq.method, ode_method)(rtol=rtol, atol=atol, max_steps=int(max_steps))
    out = {}
    for name, lind in (("lab", lab), ("a", fa)):
        t1 = time.time()
        r = dq.mesolve(lind.H, lind.jump_ops, rho0, tsave, method=method)
        out[name] = np.asarray(r.states.to_jax())
        out[f"t_{name}"] = time.time() - t1
    rho_lab, rho_I = out["lab"], out["a"]
    dist, dist_naive = [], []
    for j, t in enumerate(tsave):
        u = frame_phase(t, n_max, p, frame="a")
        mapped = u[:, None] * rho_I[j] * u.conj()[None, :]
        dist.append(np.linalg.norm(rho_lab[j] - mapped))
        dist_naive.append(np.linalg.norm(rho_lab[j] - rho_I[j]))
    strob = np.arange(0, len(tsave), n_save_per_period)
    n_mean = np.einsum("tii,i->t", rho_lab, np.arange(n_max)).real
    return {
        "label": label,
        "n_max": int(n_max),
        "beta": float(beta),
        "phys": {kk: float(v) for kk, v in phys.items()},
        "params": {kk: (v if isinstance(v, str) else _py(v)) for kk, v in p.items()},
        "tsave": tsave,
        "dist_frame": np.array(dist),
        "dist_no_frame_strob": np.array(dist_naive)[strob],
        "n_mean_lab": n_mean,
        "tail_lab_max": float(np.max(rho_lab[:, -3:, -3:].diagonal(axis1=1, axis2=2).real.sum(axis=1))),
        "settings": {"rtol": rtol, "atol": atol, "ode_method": ode_method, "max_steps": int(max_steps),
                     "n_periods": n_periods, "n_save_per_period": n_save_per_period},
        "timings_s": {"lab": out["t_lab"], "a": out["t_a"], "total": time.time() - t0},
        "device": str(jax.devices()[0]),
    }


def solve_point_fm_kerr_safe(**kwargs):
    """`solve_point_fm_kerr`, returning a failure entry instead of raising."""
    try:
        return solve_point_fm_kerr(**kwargs)
    except Exception as exc:  # noqa: BLE001 - one bad task must not sink the run
        return error_entry(exc, **{k: kwargs.get(k) for k in ("label", "frame", "n_max", "n_periods", "phys")})


def lab_frame_check_fm_kerr_safe(**kwargs):
    """`lab_frame_check_fm_kerr`, returning a failure entry instead of raising."""
    try:
        return lab_frame_check_fm_kerr(**kwargs)
    except Exception as exc:  # noqa: BLE001
        return error_entry(exc, **{k: kwargs.get(k) for k in ("label", "n_max", "phys")})
