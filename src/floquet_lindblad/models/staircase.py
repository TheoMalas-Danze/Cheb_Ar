"""Adaptive staircase of frame eigenvectors, for ``ats`` builders with ``keep_staircase``.

A staircase keeps, for each memory label ``n_a``, the frame eigenvectors whose
buffer label is ``n_b < stair[n_a]`` (labels: the dominant Fock state of each
eigenvector). It is grown from the slow eigenvector of the pruned run itself,
so it needs no larger reference run: per row, the weight on the top kept buffer
level (the *edge*) and the decay per level between the last two kept levels
give an estimate of the weight beyond the edge, which must stay below
``eps / n_rows`` (``n_rows``: the kept rows). Rows above the estimate get the
buffer levels the decay says they need.

The same rule runs along ``n_a``: the rows above the top kept row hold no
eigenvector (``stair = 0``), and new rows open when the weight of the top kept
row and its decay from the row below say the rows beyond hold more than
``eps / n_rows``. Every kept row below the top keeps at least ``n_b = 0``, so
that its weight is seen. The truncation ``(n_a, n_b)`` is then only the *pool*
the eigenvectors are picked from: the cost follows the number kept, and
:func:`edge_report` says when the pool itself is too small (the staircase wants
to grow past ``n_a`` or ``n_b``); :func:`embed_basis` carries a warm start
into a larger pool.

The weights are those of the right eigenvector only: whether a staircase is good
enough is decided on the rate (validated at ``alpha_sq = 6``: the 1e-13
staircase, 245 of 560 eigenvectors, matches the full basis to 3e-5).

A pruned basis can also trap population: its jumps are restricted to the kept
eigenvectors, so what ``b |psi>`` puts outside them is dropped, and a direction
whose decay targets were not kept looks long lived. :func:`trap_report` finds
such directions without propagating, and the weight of a Ritz vector on them
says whether the "slowest mode" is one (``docs/steady_state_deflation.md`` §9).
"""

import numpy as np


def initial_staircase(n_a, n_b, levels=3, rows=None):
    """``levels`` buffer levels (at least one) for the first ``rows`` memory labels (all by default), 0 above."""
    rows = n_a if rows is None else min(n_a, rows)
    return [max(1, min(n_b, levels))] * rows + [0] * (n_a - rows)


def label_weights(x_ritz, V, n_a, n_b):
    """Weight of a Ritz vector on each Fock label ``(n_a, n_b)``.

    ``x_ritz`` is the pipeline's Ritz vector (column-major vectorization of a
    ``k x k`` operator in the kept eigenbasis), ``V`` the kept eigenvectors
    ``(n_a n_b, k)`` (the result's ``V`` with ``want_V``). Each eigenvector's
    weight (squared norm of its row of the operator) goes to its dominant Fock
    label; the grid ``(n_a, n_b)`` sums to 1.
    """
    V = np.asarray(V)
    k = V.shape[1]
    rho = np.asarray(x_ritz).reshape(k, k).T
    W = (np.abs(rho) ** 2).sum(axis=1)
    W = W / W.sum()
    dominant = np.argmax(np.abs(V) ** 2, axis=0)
    grid = np.zeros((n_a, n_b))
    np.add.at(grid, (dominant // n_b, dominant % n_b), W)
    return grid


def pool_jumps(n_a, n_b, kappa_1, kappa_b):
    """The ATS jump operators ``sqrt(kappa_1) a`` and ``sqrt(kappa_b) b`` on the Fock pool, as sparse matrices."""
    from scipy import sparse

    a = sparse.kron(sparse.diags(np.sqrt(np.arange(1, n_a)), 1), sparse.identity(n_b), format="csr")
    b = sparse.kron(sparse.identity(n_a), sparse.diags(np.sqrt(np.arange(1, n_b)), 1), format="csr")
    return [np.sqrt(kappa_1) * a, np.sqrt(kappa_b) * b]


def trap_report(V, jumps, ratio_max=0.05, full_min=1.0, x=None):
    """Directions of the kept span that the pruned jumps leave almost dark but the full jumps empty fast.

    A pruned model restricts each jump to the kept eigenvectors,
    ``L_K = V^dag L V``, so the part of ``L |psi>`` that leaves the kept span
    is dropped, not lost: a state whose decay targets were not kept looks long
    lived. At ``alpha_sq = 2, eps_p = 0.7`` such a direction (about 9 buffer
    photons, 0.03 /ns pruned against 29 /ns in full) gave a spurious slowest
    mode 29 % below the bit-flip rate (``docs/steady_state_deflation.md`` §9).
    A Fock box cannot trap: ``a`` and ``b`` map it into itself.

    On the kept span, the pruned decay operator ``D_K = sum_j L_K^dag L_K``
    and the full one ``D = V^dag (sum_j L^dag L) V`` are compared through the
    pencil ``D u = lambda (D_K + delta) u``, ``delta = ratio_max * full_min``:
    ``lambda`` is the full rate over the pruned one. Diagonalizing ``D_K``
    alone would not do: it is nearly degenerate between the cat states (slow
    in both) and the traps, and a mix of the two looks like half a trap. A
    trap has pruned rate ``< ratio_max * full`` and full rate ``> full_min``
    (the units of the ``kappa``: the second condition leaves out the cat
    states). No propagation: seconds on a CPU for ``k ~ 1000``.

    Parameters
    ----------
    V : array (n_pool, k)
        The kept eigenvectors (the builder's ``V``).
    jumps : list of matrices (n_pool, n_pool), dense or sparse
        The jump operators on the pool, rates included (:func:`pool_jumps`).
    x : array or list of arrays, optional
        Vectorized operators in the basis ``V`` (a Ritz vector, a state): their
        weight on the trap directions is returned too. On the cluster, a
        spurious slowest mode had 0.56 of its weight there, genuine bit-flip
        modes and steady states at most 3e-8.

    Returns
    -------
    dict
        ``n_traps``; ``pruned`` and ``full`` (the decay rates of the traps,
        slowest pruned first); ``weight`` (share of ``x``'s squared norm on
        the traps, a list for a list, ``None`` without ``x``).
    """
    from scipy.linalg import eigh

    V = np.asarray(V)
    k = V.shape[1]
    LV = [np.asarray(L @ V) for L in jumps]
    LK = [V.conj().T @ lv for lv in LV]
    D_K = sum(lk.conj().T @ lk for lk in LK)
    D_F = sum(lv.conj().T @ lv for lv in LV)
    _, U = eigh(D_F, D_K + ratio_max * full_min * np.eye(k))
    U = U / np.linalg.norm(U, axis=0)
    pruned = np.real(np.einsum("ij,ik,kj->j", U.conj(), D_K, U))
    full = np.real(np.einsum("ij,ik,kj->j", U.conj(), D_F, U))
    traps = np.flatnonzero((pruned < ratio_max * full) & (full > full_min))
    traps = traps[np.argsort(pruned[traps])]
    weight = None
    if x is not None:
        Q, _ = np.linalg.qr(U[:, traps])  # the pencil's eigenvectors are not orthogonal

        def share(v):
            M = np.asarray(v).reshape(k, k).T
            return float(np.linalg.norm(Q.conj().T @ M) ** 2 / np.linalg.norm(M) ** 2)

        weight = [share(v) for v in x] if isinstance(x, (list, tuple)) else share(x)
    return {"n_traps": int(len(traps)), "pruned": pruned[traps], "full": full[traps], "weight": weight}


def _beyond(e, prev, target, default_step):
    """``(steps, estimate)``: how many more levels (or rows) an edge of weight ``e`` needs, 0 if none.

    With ``prev`` the weight one step before the edge and ``r = e / prev`` the
    decay (when readable, ``0 < r < 1``), the weight beyond the edge is about
    ``e r / (1 - r)``; the steps are those that bring it below ``target``.
    Without a readable decay: ``default_step`` if ``e`` itself is above the target.
    """
    if prev > 0 and 0 < e < prev:
        r = e / prev
        beyond = e * r / (1 - r)
        if beyond <= target:
            return 0, beyond
        return max(1, int(np.ceil(np.log(target * (1 - r) / (e * r)) / np.log(r)))), beyond
    return (default_step if e > target else 0), np.nan


def _top_row(stair):
    return max((i for i, s in enumerate(stair) if s > 0), default=-1)


def _target(stair, eps):
    """Per-row weight target ``eps / n_rows``, ``n_rows`` the kept rows (not the pool's: a larger pool changes nothing)."""
    return eps / max(1, _top_row(stair) + 1)


def grow_staircase(stair, grid, eps, n_b, default_step=2, max_step=2, max_row_step=4):
    """One growth step. Returns ``(new_stair, report)``.

    Levels: each kept row not yet at ``n_b`` grows by the levels
    :func:`_beyond` asks for, at most ``max_step`` per call: the decay is read
    on two levels only and is not geometric near the buffer vacuum, so a long
    extrapolation overshoots (on the ``alpha_sq = 6`` eigenvector, an unbounded
    step kept 351 eigenvectors where 245 suffice).

    Rows: the same estimate on the row weights (sums over ``n_b``) of the top
    kept row and the one below it opens at most ``max_row_step`` new rows, each
    with the (grown) height of the top row.

    ``report`` lists ``(row, old height, new height, edge weight, estimate)``
    for every row that grew or opened.
    """
    target = _target(stair, eps)
    new, report = list(stair), []
    for i, s in enumerate(stair):
        if s == 0 or s >= n_b:
            continue
        step, beyond = _beyond(grid[i, s - 1], grid[i, s - 2] if s >= 2 else 0.0, target, default_step)
        if step:
            new[i] = min(n_b, s + min(max_step, step))
            report.append((i, s, new[i], float(grid[i, s - 1]), float(beyond)))
    top = _top_row(stair)
    if 0 <= top < len(stair) - 1:
        rows = grid.sum(axis=1)
        step, beyond = _beyond(rows[top], rows[top - 1] if top >= 1 else 0.0, target, default_step)
        for i in range(top + 1, min(len(stair), top + 1 + min(max_row_step, step))):
            new[i] = max(1, new[top])
            report.append((i, 0, new[i], float(rows[top]), float(beyond)))
    return new, report


def edge_report(stair, grid, eps, n_b, default_step=2):
    """Whether the pool ``(n_a, n_b)`` is too small for the staircase.

    Returns ``dict(n_a=..., n_b=..., rows_at_cap=[...])``: ``n_a`` is true when
    the top row of the pool is kept and the row estimate asks for more rows;
    ``rows_at_cap`` lists the rows kept up to ``n_b`` whose level estimate asks
    for more levels (``n_b`` true if any). The pool's last eigenvectors are
    also the ones its truncation distorts, so a staircase that reaches the
    edge needs a larger pool, not just more of this one.
    """
    target = _target(stair, eps)
    top = _top_row(stair)
    rows = grid.sum(axis=1)
    need_a = top == len(stair) - 1 and bool(
        _beyond(rows[top], rows[top - 1] if top >= 1 else 0.0, target, default_step)[0])
    at_cap = [i for i, s in enumerate(stair)
              if s >= n_b and _beyond(grid[i, s - 1], grid[i, s - 2] if s >= 2 else 0.0, target, default_step)[0]]
    return dict(n_a=need_a, n_b=bool(at_cap), rows_at_cap=at_cap)


def trim_staircase(stair, grid, eps, n_b):
    """The smallest staircase under ``stair`` that drops less than ``eps / n_rows`` per row and passes the growth rule.

    For a staircase that passed ``grow_staircase``: each row is cut to the
    lowest height ``s' >= 1`` whose kept-but-dropped weight ``grid[i, s':s]``
    is below ``eps / n_rows``, and the top rows are dropped while their summed
    weight stays below it. The cut is then grown back (within ``stair``) until
    ``grow_staircase`` on the remaining weights asks for nothing, so that the
    estimate at the new edges does not undo the trim at the next check. Used
    along a sweep: the staircase carried to the next point is the trimmed one
    plus a padding, so that the padding does not pile up from point to point.
    """
    target = _target(stair, eps)
    out = []
    for i, s in enumerate(stair):
        tail = np.cumsum(grid[i, :s][::-1])[::-1]  # tail[j] = grid[i, j:s].sum()
        out.append(next((j for j in range(1, s) if tail[j] <= target), s))
    rows, dropped = grid.sum(axis=1), 0.0
    for i in range(_top_row(out), 0, -1):
        if dropped + rows[i] > target:
            break
        dropped += rows[i]
        out[i] = 0
    while True:
        mask = np.arange(grid.shape[1])[None, :] < np.asarray(out)[:, None]
        grown, _ = grow_staircase(out, np.where(mask, grid, 0.0), eps, n_b)
        grown = [min(g, s) for g, s in zip(grown, stair)]
        if grown == out:
            return out
        out = grown


def widen_staircase(stair, n_b, pad=2, grid=None, eps=None):
    """The next staircase of a rate-convergence ladder: ``pad`` levels on every pool row, and what the weights ask for.

    Every row of the pool (empty rows included) gains ``pad`` levels, capped at
    ``n_b``; with a weight ``grid`` (and ``eps``), the rows ``grow_staircase``
    would grow or open are grown at least that much. The result contains
    ``stair``, so two successive rates of the ladder compare nested bases.
    """
    out = [min(n_b, s + pad) for s in stair]
    if grid is not None:
        grown, _ = grow_staircase(stair, grid, eps, n_b)
        out = [max(o, g) for o, g in zip(out, grown)]
    return out


def embed_basis(V, dims_from, dims_to):
    """Kept eigenvectors ``(n_a n_b, k)`` of a pool ``dims_from`` written in a larger pool ``dims_to``.

    The Fock state ``(i, j)`` is index ``i n_b + j`` in each pool; the new
    entries are zero. With the result as ``V_prev``, a Ritz vector of the
    smaller pool warm-starts a run in the larger one
    (``base.transform_vectorized_state`` projects it on the new kept basis).
    """
    (n_a, n_b), (n_a2, n_b2) = dims_from, dims_to
    if n_a2 < n_a or n_b2 < n_b:
        raise ValueError(f"pool {dims_to} is smaller than {dims_from}")
    V = np.asarray(V)
    out = np.zeros((n_a2, n_b2, V.shape[1]), dtype=V.dtype)
    out[:n_a, :n_b] = V.reshape(n_a, n_b, -1)
    return out.reshape(n_a2 * n_b2, -1)
