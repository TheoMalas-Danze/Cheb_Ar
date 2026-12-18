"""CPU checks of the frame split and of the pruned eigenbasis (``models.ats``), off the cluster.

1. **The split is exact.** ``interaction_split`` (frame ``H_F`` = ``H_s`` without
   the resonant part ``N_0`` of the nonlinearity, ``N_0`` integrated) and
   ``interaction`` (frame ``H_s``) give the same one-period Floquet map, compared
   in Fock coordinates after a scipy integration of the full superoperator.
2. **Keeping every eigenvector changes nothing.** ``keep_staircase`` = all
   buffer levels gives the spectrum of the unpruned map.
3. **A pruned model is well formed.** Dims ``(k, 1)``, Hermitian ``H(t)``, ``V`` of
   shape ``(n_a n_b, k)`` with orthonormal columns, ``L†L`` equals ``j† j`` (so the reduced equation is a Lindbladian),
   ``k_kept`` in ``params``.
4. **Through dynamiqs.** ``dq.mesolve_fast`` propagates the pruned model over one
   period like the scipy integration.
5. **Staircase growth** (``models.staircase``). On a synthetic weight grid that
   decays by 10 per buffer level, from rows of different heights, the growth
   loop stops with the weight beyond every edge below ``eps / n_rows`` and no
   more levels than needed plus the last step; ``trim_staircase`` cuts a
   staircase padded by 3 levels back to the minimal one.
6. **Staircase rows and pool** (``models.staircase``). Rows open along ``n_a``
   from 4 rows up to the weight target; ``edge_report`` flags a pool too short
   in ``n_a`` or in ``n_b``; trimming drops padded rows; ``embed_basis`` writes
   a kept basis in a larger pool.

Run with the workspace pixi python, the patched dynamiqs beside the repo:

    PYTHONPATH=src:../dynamiqs JAX_PLATFORMS=cpu python tests/test_frame_split.py
"""

import numpy as np
from scipy.integrate import solve_ivp

from floquet_lindblad.models import HAMILTONIANS

KW = dict(n_a=6, n_b=3, alpha_sq=1.0, epsilon_p=0.1, n_periods=1)


def interaction_map(lind):
    """One-period map of the interaction-picture master equation (column-major superoperator)."""
    d = lind.output_phase.shape[0]
    I = np.eye(d)

    def superop(t):
        H = np.asarray(lind.H(t).to_jax())
        S = -1j * (np.kron(I, H) - np.kron(H.T, I))
        for J in lind.jump_ops:
            Jt = np.asarray(J(t).to_jax())
            JdJ = Jt.conj().T @ Jt
            S += np.kron(Jt.conj(), Jt) - 0.5 * np.kron(I, JdJ) - 0.5 * np.kron(JdJ.T, I)
        return S

    sol = solve_ivp(lambda t, y: (superop(t) @ y.reshape(d * d, d * d)).ravel(), (0, lind.T_block),
                    np.eye(d * d, dtype=complex).ravel(), method="DOP853", rtol=1e-11, atol=1e-13)
    E_T = sol.y[:, -1].reshape(d * d, d * d)
    ph = np.asarray(lind.output_phase)
    return np.kron(ph.conj(), ph)[:, None] * E_T  # then the end-of-block phases (column-major vec)


def lab_map(lind):
    """The Floquet map in Fock coordinates (needs V)."""
    V = np.asarray(lind.V)
    U = np.kron(V.conj(), V)  # vec(V X V†) = (V* ⊗ V) vec(X), column-major
    return U @ interaction_map(lind) @ U.conj().T


def main_split():
    M_s = lab_map(HAMILTONIANS["interaction"](**KW))
    M_f = lab_map(HAMILTONIANS["interaction_split"](**KW))
    err = np.linalg.norm(M_f - M_s) / np.linalg.norm(M_s)
    print(f"1. |Phi_split - Phi_static| / |Phi| = {err:.1e}")
    assert err < 1e-12


def main_keep_all():
    full = np.linalg.eigvals(interaction_map(HAMILTONIANS["interaction_split"](**KW)))
    lind = HAMILTONIANS["interaction_split"](keep_staircase=[KW["n_b"]] * KW["n_a"], **KW)
    kept = np.linalg.eigvals(interaction_map(lind))
    d = np.abs(full[:, None] - kept[None, :])
    err = max(d.min(axis=1).max(), d.min(axis=0).max())
    print(f"2. keeping every eigenvector: k = {lind.params['k_kept']}, spectra differ by {err:.1e}")
    assert lind.params["k_kept"] == KW["n_a"] * KW["n_b"] and err < 1e-12


def pruned():
    return HAMILTONIANS["interaction_split"](keep_staircase=[3, 3, 2, 2, 1, 1], **KW)


def main_pruned_form():
    lind = pruned()
    k = lind.params["k_kept"]
    H = np.asarray(lind.H(0.07).to_jax())
    J = np.asarray(lind.jump_ops[1](0.07).to_jax()) / np.sqrt(lind.params["kappa_b"])
    LdL = np.asarray(lind.jump_ops_LdL[1](0.07).to_jax()) / lind.params["kappa_b"]
    V = np.asarray(lind.V)
    print(f"3. pruned: k = {k} of {KW['n_a'] * KW['n_b']}, dims {tuple(lind.H.dims)}, V {V.shape}, "
          f"|V†V - 1| = {np.abs(V.conj().T @ V - np.eye(k)).max():.1e}, "
          f"|H - H†| = {np.abs(H - H.conj().T).max():.1e}, |L†L - j†j| = {np.abs(LdL - J.conj().T @ J).max():.1e}")
    assert tuple(lind.H.dims) == (k, 1) and V.shape == (KW["n_a"] * KW["n_b"], k) and 0 < k < KW["n_a"] * KW["n_b"]
    assert np.abs(V.conj().T @ V - np.eye(k)).max() < 1e-12
    assert np.abs(H - H.conj().T).max() < 1e-12 and np.abs(LdL - J.conj().T @ J).max() < 1e-12

    # rows at 0 levels (the top memory labels left out) keep no eigenvector labelled there
    from floquet_lindblad.models.staircase import label_weights

    stair = [3, 3, 2, 1, 0, 0]
    lind0 = HAMILTONIANS["interaction_split"](keep_staircase=stair, **KW)
    V0 = np.asarray(lind0.V)
    k0 = int(lind0.params["k_kept"])
    grid = label_weights(np.eye(k0).reshape(-1), V0, KW["n_a"], KW["n_b"])
    print(f"   staircase {stair}: k = {k0}, weight on the left-out rows {grid[4:].sum():.0e}")
    assert k0 == V0.shape[1] and grid[4:].sum() == 0 and np.isclose(grid.sum(), 1)


def main_pruned_dynamiqs():
    import dynamiqs as dq
    import jax.numpy as jnp

    lind = pruned()
    k = lind.params["k_kept"]
    rng = np.random.default_rng(5)
    X = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
    rho0 = X @ X.conj().T
    rho0 /= np.trace(rho0)
    E_T = interaction_map(lind)
    ph = np.asarray(lind.output_phase)
    ref = (E_T @ rho0.T.ravel()).reshape(k, k).T
    r0 = dq.asqarray(jnp.asarray(rho0), dims=(k, 1))
    out = dq.mesolve_fast(lind.H, lind.jump_ops, lind.jump_ops_LdL, r0, jnp.array([0.0, lind.T_block]),
                          method=dq.method.Tsit5(rtol=1e-11, atol=1e-13), assume_hermitian=False)
    rho_T = np.asarray(out.states[-1].to_jax())
    rho_T = ph[:, None] * rho_T * ph.conj()[None, :]
    err = np.abs(rho_T - ref).max() / np.abs(ref).max()
    print(f"4. pruned model through dq.mesolve_fast vs scipy: {err:.1e}")
    assert err < 1e-9


def main_staircase(n_a=12, n_b=16, eps=1e-13):
    from floquet_lindblad.models.staircase import grow_staircase, initial_staircase, trim_staircase

    heights = np.linspace(1e-1, 1e-6, n_a)  # weight at n_b = 0 per row
    full = heights[:, None] * 10.0 ** -np.arange(n_b)[None, :]
    full /= full.sum()
    target = eps / n_a
    stair = initial_staircase(n_a, n_b, 3)
    for it in range(20):
        mask = np.arange(n_b)[None, :] < np.asarray(stair)[:, None]
        grid = np.where(mask, full, 0.0)
        grid /= grid.sum()
        new, _ = grow_staircase(stair, grid, eps, n_b)
        if new == stair:
            break
        stair = new
    beyond = [full[i, s:].sum() for i, s in enumerate(stair)]
    needed = [next(j for j in range(n_b + 1) if full[i, j:].sum() <= target) for i in range(n_a)]
    print(f"5. staircase growth: {it} iterations, kept {sum(stair)} (minimum {sum(needed)}), "
          f"max weight beyond an edge {max(beyond):.1e} (target {target:.1e})")
    assert max(beyond) <= 2 * target and all(s <= nd + 2 for s, nd in zip(stair, needed))

    # trimming an overgrown staircase gives back the minimal one (up to the renormalization of the kept weight)
    padded = [min(n_b, nd + 3) for nd in needed]
    trimmed = trim_staircase(padded, _masked(full, padded), eps, n_b)
    print(f"   trim of needed + 3 ({sum(padded)}): {sum(trimmed)} (minimum {sum(needed)})")
    assert all(nd - 1 <= t <= nd + 1 for t, nd in zip(trimmed, needed)) and all(t >= 1 for t in trimmed)


def _masked(full, stair):
    """The weight grid a run on ``stair`` sees: ``full`` on the kept labels, renormalized."""
    mask = np.arange(full.shape[1])[None, :] < np.asarray(stair)[:, None]
    grid = np.where(mask, full, 0.0)
    return grid / grid.sum()


def _grow_to_convergence(full, stair, eps, n_b):
    from floquet_lindblad.models.staircase import grow_staircase

    for it in range(40):
        new, _ = grow_staircase(stair, _masked(full, stair), eps, n_b)
        if new == stair:
            return stair, it
        stair = new
    raise AssertionError("staircase growth did not converge")


def main_staircase_rows(n_a=30, n_b=16, eps=1e-13):
    """Rows open along ``n_a``; the pool edges are flagged; trim drops rows; the basis embeds in a larger pool."""
    from floquet_lindblad.models.staircase import edge_report, embed_basis, initial_staircase, trim_staircase

    rows = 10.0 ** (-0.6 * np.arange(n_a))  # row weights decaying by 4 per memory label
    full = rows[:, None] * 10.0 ** -np.arange(n_b)[None, :]
    full /= full.sum()
    target = eps / n_a
    stair, it = _grow_to_convergence(full, initial_staircase(n_a, n_b, 3, rows=4), eps, n_b)
    top = max(i for i, s in enumerate(stair) if s > 0)
    beyond_rows = full[top + 1:].sum()
    beyond_levels = max(full[i, s:].sum() for i, s in enumerate(stair) if s > 0)
    print(f"6. rows open: {it} iterations, {top + 1} of {n_a} rows, kept {sum(stair)}, weight beyond the top row "
          f"{beyond_rows:.1e}, beyond an edge {beyond_levels:.1e} (target {target:.1e})")
    assert beyond_rows <= 2 * target and beyond_levels <= 2 * target
    assert edge_report(stair, _masked(full, stair), eps, n_b) == dict(n_a=False, n_b=False, rows_at_cap=[])

    padded = [min(n_b, s + 3) for s in stair[:top + 1]] + [3] * 3 + [0] * (n_a - top - 4)
    trimmed = trim_staircase(padded, _masked(full, padded), eps, n_b)
    t_top = max(i for i, s in enumerate(trimmed) if s > 0)
    lost = full[t_top + 1:].sum() + max(full[i, s:].sum() for i, s in enumerate(trimmed) if s > 0)
    print(f"   trim of + 3 levels + 3 rows ({sum(padded)}): {sum(trimmed)} (grown {sum(stair)}: growth overshoots, "
          f"opened rows take the top row's height), dropped {lost:.1e}")
    assert all(t <= p for t, p in zip(trimmed, padded)) and lost <= 3 * target
    assert _grow_to_convergence(full, trimmed, eps, n_b)[1] == 0  # stable under the growth rule

    small_a, _ = _grow_to_convergence(full[:12], initial_staircase(12, n_b, 3, rows=4), eps * 12 / n_a, n_b)
    small_b, _ = _grow_to_convergence(full[:, :4], initial_staircase(n_a, 4, 3, rows=4), eps, 4)
    rep_a = edge_report(small_a, _masked(full[:12], small_a), eps * 12 / n_a, n_b)
    rep_b = edge_report(small_b, _masked(full[:, :4], small_b), eps, 4)
    print(f"   pool 12 x {n_b}: {rep_a}; pool {n_a} x 4: n_b flagged {rep_b['n_b']} ({len(rep_b['rows_at_cap'])} rows)")
    assert rep_a["n_a"] and not rep_a["n_b"] and rep_b["n_b"] and not rep_b["n_a"]

    rng = np.random.default_rng(0)
    V = np.linalg.qr(rng.normal(size=(12, 5)) + 1j * rng.normal(size=(12, 5)))[0]
    W = embed_basis(V, (3, 4), (5, 6))
    assert W.shape == (30, 5) and np.allclose(W.conj().T @ W, np.eye(5))
    assert all(np.allclose(W[i * 6 + j], V[i * 4 + j]) for i in range(3) for j in range(4))
    print("   embed_basis (3, 4) -> (5, 6): entries and orthonormality kept")


def main():
    main_staircase()
    main_staircase_rows()
    main_split()
    main_keep_all()
    main_pruned_form()
    main_pruned_dynamiqs()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
