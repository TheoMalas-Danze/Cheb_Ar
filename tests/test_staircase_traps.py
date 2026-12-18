"""CPU checks of ``models.staircase.trap_report``: pruned bases that trap population.

1. **Fock subsets**, where the answer is known by hand. A kept set closed under
   ``a`` and ``b`` (every row keeps ``n_b < m``, every column keeps the rows
   below) has no trap. Keeping ``|1, 3>`` without ``|1, 2>`` and ``|0, 3>``
   makes it one: both its decays leave the kept set. The count and the weight
   of an operator on the trap do not depend on the basis of the kept span.
2. **The pruned ATS bases of** ``docs/steady_state_deflation.md`` §9 at
   ``alpha_sq = 2, eps_p = 0.7``: the front staircase, widened once and twice.
   All three have traps; only in the widened one does the slowest mode sit on
   one (its weight there needs the cluster's Ritz vector, see §9).

    PYTHONPATH=src:../dynamiqs JAX_PLATFORMS=cpu python tests/test_staircase_traps.py
"""

import numpy as np

from floquet_lindblad.models.staircase import pool_jumps, trap_report, widen_staircase

KAPPA_1, KAPPA_B = 1e-3, 3.0


def fock_columns(n_a, n_b, labels):
    """Columns of the identity on the pool for the kept Fock labels."""
    V = np.zeros((n_a * n_b, len(labels)))
    for j, (i, m) in enumerate(labels):
        V[i * n_b + m, j] = 1.0
    return V


def vec(M):
    return M.T.reshape(-1)


def main_fock():
    n_a, n_b = 4, 4
    jumps = pool_jumps(n_a, n_b, KAPPA_1, KAPPA_B)

    closed = [(i, m) for i in range(n_a) for m in range(2)]
    rep = trap_report(fock_columns(n_a, n_b, closed), jumps)
    print(f"closed set ({len(closed)} states): {rep['n_traps']} trap(s)")
    assert rep["n_traps"] == 0, rep

    leaky = closed + [(1, 3)]
    V = fock_columns(n_a, n_b, leaky)
    k = len(leaky)
    M = np.zeros((k, k))
    M[-1, -1], M[0, 0] = 1.0, -1.0  # population moved from |0, 0> to |1, 3>
    rep = trap_report(V, jumps, x=vec(M))
    full = 3 * KAPPA_B + KAPPA_1  # b|1,3> = sqrt(3)|1,2>, a|1,3> = |0,3>
    print(f"|1, 3> without |1, 2>, |0, 3>: {rep['n_traps']} trap(s), pruned {rep['pruned']}, full {rep['full']} "
          f"(expected {full}), weight of the transfer {rep['weight']:.3f}")
    assert rep["n_traps"] == 1, rep
    assert abs(rep["pruned"][0]) < 1e-12 and abs(rep["full"][0] - full) < 1e-12, rep
    assert abs(rep["weight"] - 0.5) < 1e-12, rep

    # the same kept span in another basis: same trap, same weight
    rng = np.random.default_rng(0)
    W, _ = np.linalg.qr(rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k)))
    rep_w = trap_report(V @ W, jumps, x=vec(W.conj().T @ M @ W))
    assert rep_w["n_traps"] == 1 and abs(rep_w["full"][0] - full) < 1e-10, rep_w
    assert abs(rep_w["weight"] - 0.5) < 1e-10, rep_w
    print("rotated kept basis: same trap and weight")


def main_ats():
    from floquet_lindblad.models import HAMILTONIANS

    S = [10, 9, 9, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 5, 7, 7, 5, 5, 5, 5] + [2] * 15 + [0] * 8
    n_a, n_b = 43, 24
    SW = widen_staircase(S, n_b, 2)
    counts, reps = {}, {}
    for label, stair in (("front", S), ("widened", SW), ("widened twice", widen_staircase(SW, n_b, 2))):
        lind = HAMILTONIANS["interaction_split"](keep_staircase=stair, n_a=n_a, n_b=n_b, alpha_sq=2.0,
                                                epsilon_p=0.7, n_periods=1, kappa_b=3.102368448801735)
        p = lind.params
        rep = trap_report(lind.V, pool_jumps(n_a, n_b, p["kappa_1"], p["kappa_b"]))
        counts[label], reps[label] = rep["n_traps"], rep
        print(f"(2, 0.7) {label:14s} k = {lind.V.shape[1]}: {rep['n_traps']} trap(s), slowest pruned "
              f"{rep['pruned'][:3]} /ns, full {rep['full'][:3]} /ns")
    # Every staircase has some traps; what matters is the weight of the computed mode on them (on the
    # cluster: 0.56 for the spurious mode of the widened staircase, <= 3e-8 for the bit-flip modes and
    # steady states). Here: the counts, and the trap that spurious mode sat on (0.03 /ns pruned, 29 in full).
    assert counts == {"front": 10, "widened": 8, "widened twice": 7}, counts
    w = reps["widened"]
    assert w["pruned"][0] < 0.05 and w["full"][0] > 25, (w["pruned"][0], w["full"][0])


def main():
    main_fock()
    main_ats()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
