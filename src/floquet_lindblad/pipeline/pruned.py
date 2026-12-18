"""Rate-converged pruned point: grow the kept eigenbasis, then the pool, until the rate stops moving.

The staircase of :mod:`floquet_lindblad.models.staircase` is grown from the
weights of the right Ritz vector, which do not bound the error on the rate: a
Galerkin restriction of a non-Hermitian Liouvillian is not variational, the
eigenvalue shift involves the left eigenvector too, and at large ``g_2`` the
frame eigenvectors are mixed, so the per-label weights blur. On the cluster,
staircases that passed the weight check were still 1.5e-4 off at
``alpha_sq = 3, eps_p = 1.1`` and 15-19 % off at ``alpha_sq = 6, eps_p >= 0.9``.

:func:`converge_pruned_point` stops on the rate instead. It runs a ladder of
nested staircases ``S_0 ⊂ S_1 ⊂ ...``, each ``S_{i+1} = widen_staircase(S_i)``
(``pad`` levels on every pool row, plus what the weights ask for), until the
rate of ``S_{i+1}`` differs from that of ``S_i`` by at most ``rate_tol``
(relative). The weights still decide where the basis grows and when the pool
itself is too small (``edge_report``): then the pool grows by ``pool_step``,
the Ritz vector is carried over (``embed_basis``), and the next rate is
compared with the last one in the smaller pool. The first two runs of the
ladder are independent and are submitted together.

The pool is then tested on the rate too (``pool_check``): the weights miss its
effect, since the frame eigenvectors are computed in the pool and its
truncation distorts the kept ones (and moves which ones the staircase keeps).
At ``alpha_sq = 6, eps_p = 0.9`` the converged staircase moved by 8.4e-4 from
pool 63 x 36 to 71 x 44, with weight 1e-14 on the new rows. So once the ladder
has converged, the same staircase is rerun in the pool grown by ``pool_check``:
the point is accepted if the rate moves by at most ``rate_tol``, and otherwise
the ladder goes on in the larger pool (and its pool is checked again). With
``speculative``, that pool check of the first widened staircase is submitted
with the first two runs: a point whose start is already converged then costs
one run of wall time instead of two (its result is dropped if the ladder must
go on in the first pool, and the run cancelled with ``cancel`` if given).

A ``get`` that raises ``TimeoutError`` (a coordinator's deadline) ends the
ladder: the point is returned unaccepted, with the runs done so far. Such a
point resumes with ``prev`` (its last staircase, pool and rate): that run is
not repeated, and the ladder starts with its widening.

The solver is passed in (``submit(stair, pool, warm) -> ref``, ``get(ref) ->
result``), so the same loop runs on a cluster coordinator (``acr.submit`` /
``ray.get``) and on a CPU test with a mock. A result may carry its label weight
grid (``grid``, from ``label_weights`` on the worker) instead of ``x_ritz`` and
``V``: a coordinator holding many points then keeps a few kB per run instead of
the eigenvectors, and the next runs start cold.
"""

from floquet_lindblad.models.staircase import edge_report, embed_basis, label_weights, widen_staircase


def _embedded(res, pool, big):
    """A warm start from ``res`` written in the pool ``big``; ``None`` if ``res`` has no eigenvectors (or is ``None``)."""
    if res is None or "V" not in res:
        return None
    return dict(x_ritz=res["x_ritz"], V=embed_basis(res["V"], pool, big))


def _rate(res):
    v = res["rate_ritz"]
    return v["real"] if isinstance(v, dict) else complex(v).real


def converge_pruned_point(submit, get, stair, pool, *, eps=1e-13, pad=2, rate_tol=1e-4, max_steps=8,
                          pool_step=(8, 4), pool_check=(8, 8), speculative=False, cancel=None, warm=None,
                          prev=None, log=print):
    """Grow a pruned basis until two nested staircases, and two pools, give the same rate within ``rate_tol``.

    Parameters
    ----------
    submit, get
        ``submit(stair, pool, warm)`` starts one pruned run (``warm``: a result
        with ``x_ritz`` and ``V``, or ``None``) and returns a reference;
        ``get(ref)`` waits for its result (the pipeline's dict, with
        ``want_x_ritz`` and ``want_V``, or with ``grid`` in their place).
    stair, pool
        The first staircase of the ladder and its pool ``(n_a, n_b)``
        (with ``prev``: ignored, the ladder resumes from ``prev``).
    eps
        Weight target of ``widen_staircase`` / ``edge_report`` (where to grow).
    pad
        Levels added to every pool row from one staircase to the next.
    rate_tol
        Relative change of the Ritz rate between two successive staircases
        (or pools) under which the larger one is accepted.
    max_steps
        Runs after the first two (pool checks included).
    pool_step
        Pool growth ``(rows, levels)`` per pool edge the weights report.
    pool_check
        Pool growth of the rate test of the pool, ``None`` to skip that test
        (the point is then accepted on the staircase ladder alone).
    speculative
        Submit the pool check of the first widened staircase with the first
        two runs (cold, or from ``warm`` written in the larger pool).
    cancel
        ``cancel(ref)`` stops a submitted run whose result is no longer needed
        (a dropped speculative pool check); ``None``: the run ends on its own.
    prev
        ``dict(stair, pool, rate)`` of a run done before (an earlier, timed-out
        call): the ladder starts from it without running it again, so the
        first change is that of its widening.

    Returns
    -------
    dict
        ``result`` (the last run's result), ``stair``, ``pool``, ``accepted``,
        ``rate_change`` (relative change of the last step), ``timed_out`` and
        ``history`` (one entry per run: step kind, staircase size, pool, rate,
        periods, time, change). On a timeout, ``result`` is the last run done
        (``None`` if none), unaccepted.
    """
    history, last = [], {}
    try:
        return _ladder(submit, get, stair, tuple(pool), eps, pad, rate_tol, max_steps, pool_step, pool_check,
                       speculative, cancel, warm, prev, log, history, last)
    except TimeoutError:
        log(f"deadline: stopped after {len(history)} runs")
        return dict(result=last.get("res"), stair=last.get("stair"), pool=last.get("pool"), accepted=False,
                    rate_change=last.get("change"), timed_out=True, history=history)


def _ladder(submit, get, stair, pool, eps, pad, rate_tol, max_steps, pool_step, pool_check, speculative, cancel, warm,
            prev, log, history, last):
    def record(res, st, p, change, step):
        last.update(res=res, stair=list(st), pool=tuple(p), change=change)
        grid = res["grid"] if "grid" in res else label_weights(res["x_ritz"], res["V"], *p)
        history.append(dict(step=step, pool=tuple(p), k=int(res["params"]["k_kept"]), rate=_rate(res),
                            n_apply=res["n_apply"], total_s=res["timings_s"]["total"], change=change, stair=list(st)))
        log(f"{step:<10} pool {p[0]}x{p[1]}: k = {history[-1]['k']}, rate_ritz {history[-1]['rate']:.8e}, "
            f"{res['n_apply']} periods, {res['timings_s']['total']:.0f} s"
            + ("" if change is None else f", change {change:+.1e}"))
        return grid

    def done(res, st, p, accepted, change):
        return dict(result=res, stair=list(st), pool=tuple(p), accepted=accepted, rate_change=change,
                    timed_out=False, history=history)

    if prev is not None:
        pool = tuple(prev["pool"])
        stair = list(prev["stair"]) + [0] * (pool[0] - len(prev["stair"]))
    s0, s1 = list(stair), widen_staircase(stair, pool[1], pad)
    refs = [None if prev is not None else submit(s0, pool, warm), submit(s1, pool, warm)]
    if speculative and pool_check is not None:
        big = (pool[0] + pool_check[0], pool[1] + pool_check[1])
        sb = s1 + [0] * pool_check[0]
        refs.append(submit(sb, big, _embedded(warm, pool, big)))
    if prev is None:
        res0 = get(refs[0])
        if "error" in res0:
            return done(res0, s0, pool, False, None)
        record(res0, s0, pool, None, "start")
        rate0 = _rate(res0)
        res0 = None  # its V is no longer needed: a coordinator holds many points at once
    else:
        rate0 = prev["rate"]
    res1 = get(refs[1])
    if "error" in res1:
        return done(res1, s1, pool, False, None)
    change = _rate(res1) / rate0 - 1
    grid1 = record(res1, s1, pool, change, "widen")
    pool_ok = pool_check is None  # the current pool passed the rate test against a larger one
    if len(refs) == 3:
        edge = edge_report(s1, grid1, eps, pool[1])
        if abs(change) <= rate_tol and not (edge["n_a"] or edge["n_b"]):
            # the staircase converged at once: the pool check counts, and the ladder goes on from it
            resb = get(refs[2])
            if "error" in resb:
                return done(resb, sb, big, False, change)
            change_b = _rate(resb) / _rate(res1) - 1
            grid1 = record(resb, sb, big, change_b, "pool check")
            s1, res1, pool, change, pool_ok = sb, resb, big, change_b, abs(change_b) <= rate_tol
        else:
            log("speculative pool check dropped: the ladder goes on in the first pool")
            if cancel is not None:
                cancel(refs[2])
    for _ in range(max_steps):
        edge = edge_report(s1, grid1, eps, pool[1])
        if edge["n_a"] or edge["n_b"]:
            big = (pool[0] + pool_step[0] * edge["n_a"], pool[1] + pool_step[1] * edge["n_b"])
            warm = _embedded(res1, pool, big)
            # widened too (every row, the new ones included): the same staircase in a larger pool would give
            # nearly the same rate and pass the rate test without having tested anything
            nxt = widen_staircase(s1 + [0] * (big[0] - pool[0]), big[1], pad)
            log(f"pool {pool[0]}x{pool[1]} -> {big[0]}x{big[1]} (edge n_a {edge['n_a']}, n_b {edge['n_b']})")
            pool, step, pool_ok = big, "pool edge", pool_check is None
        elif abs(change) <= rate_tol:
            if pool_ok:
                return done(res1, s1, pool, True, change)
            # the same staircase in a larger pool: the rate moves with the pool alone
            big = (pool[0] + pool_check[0], pool[1] + pool_check[1])
            warm = _embedded(res1, pool, big)
            nxt = s1 + [0] * pool_check[0]
            log(f"staircase converged in {pool[0]}x{pool[1]}: pool check in {big[0]}x{big[1]}")
            pool, step = big, "pool check"
        else:
            nxt, warm, step = widen_staircase(s1, pool[1], pad, grid1, eps), _embedded(res1, pool, pool), "widen"
            if nxt == s1:  # every row at n_b and no row to open: only a larger pool can move the rate
                big = (pool[0], pool[1] + pool_step[1])
                warm = _embedded(res1, pool, big)
                nxt = [min(big[1], s + pad) for s in s1]
                log(f"staircase saturates the pool: {pool[0]}x{pool[1]} -> {big[0]}x{big[1]}")
                pool, step, pool_ok = big, "saturated", pool_check is None
        res = get(submit(nxt, pool, warm))
        if "error" in res:
            return done(res, nxt, pool, False, change)
        change = _rate(res) / _rate(res1) - 1
        grid1 = record(res, nxt, pool, change, step)
        if step == "pool check":
            pool_ok = abs(change) <= rate_tol
        s1, res1 = nxt, res
    return done(res1, s1, pool, False, change)


__all__ = ["converge_pruned_point"]
