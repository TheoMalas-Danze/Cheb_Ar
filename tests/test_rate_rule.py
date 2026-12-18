"""CPU check of the rate-based stopping rule (``pipeline.pruned.converge_pruned_point``), with a mock solver.

The mock's rate is ``r_true * (1 + C * w_missing)``: ``w_missing`` is the true
weight of the slow mode outside the kept labels (in or beyond the pool), and
``C = 1e9`` makes weights the old rule drops (1e-13 per row) move the rate by
1e-4, as on the cluster at large ``g_2``. The weights decay by 10 per buffer
level and by 2 per memory row, over more rows than the first pool holds.

1. **Accepted on the rate**: the accepted rate is within ``2 rate_tol`` of
   ``r_true``, though the first staircase is far off.
2. **Nested ladder**: each staircase contains the previous one (or is its
   embedding in a larger pool).
3. **The pool grows** when the slow mode reaches its edge (``n_a`` here), and
   the warm start is written in the new pool.
4. **The pool check catches what the weights miss**: with a pool distortion
   of the rate, ``D 2^-((n_a + n_b - 48) / 8)``, invisible in the weights (as
   at ``alpha_sq = 6, eps_p = 0.9`` on the cluster), the point is accepted only
   in a pool where it is below ``rate_tol``; with ``pool_check=None`` it is
   accepted earlier, off by more.
5. **Speculative first stage**: from a converged start, the pool check runs
   with the first two runs and the point is accepted on those three; from a
   bad start the speculative run is dropped and the ladder still converges.
6. **Deadline**: a ``get`` that raises ``TimeoutError`` returns the point
   unaccepted, with the runs done so far.
7. **Resume** (``prev``): from the last run of the timed-out point of check 6,
   that run is not repeated (the first run is its widening) and the point is
   accepted, as in check 1.

Run with the workspace pixi python, the patched dynamiqs beside the repo:

    PYTHONPATH=src:../dynamiqs JAX_PLATFORMS=cpu python tests/test_rate_rule.py
"""

import numpy as np

from floquet_lindblad.pipeline.pruned import converge_pruned_point

R_TRUE, C, RATE_TOL = 1e-6, 1e9, 1e-4
NA_TRUE, NB_TRUE = 40, 30  # extent of the true weights
DISTORTION = 0.0  # D: relative rate error of the pool's truncation of the eigenvectors in pool (24, 24)


def true_weights():
    w = 10.0 ** (-0.3 * np.arange(NA_TRUE))[:, None] * 10.0 ** -np.arange(NB_TRUE)[None, :]
    return w / w.sum()


def mock_submit(stair, pool, warm):
    n_a, n_b = pool
    assert len(stair) == n_a and all(0 <= s <= n_b for s in stair)
    if warm is not None:
        assert warm["V"].shape[0] == n_a * n_b, "warm start not written in this pool"
    w = true_weights()
    kept = np.zeros_like(w, dtype=bool)
    for i, s in enumerate(stair[:NA_TRUE]):
        kept[i, :min(s, NB_TRUE)] = True
    labels = [i * n_b + j for i in range(n_a) for j in range(stair[i])]
    V = np.zeros((n_a * n_b, len(labels)))
    V[labels, np.arange(len(labels))] = 1.0
    wk = np.array([w[l // n_b, l % n_b] if l // n_b < NA_TRUE and l % n_b < NB_TRUE else 0.0 for l in labels])
    wk = np.maximum(wk, 1e-300)
    rate = R_TRUE * (1 + C * w[~kept].sum()) * (1 + DISTORTION * 2.0 ** (-(n_a + n_b - 48) / 8))
    return dict(rate_ritz=rate, params=dict(k_kept=float(len(labels))), n_apply=100, timings_s=dict(total=1.0),
                x_ritz=np.diag(np.sqrt(wk / wk.sum())).T.reshape(-1), V=V)


def run(pool_check=(8, 8), start=None, pool=(24, 24), speculative=False, get=lambda r: r, cancel=None, prev=None):
    start = [3] * 12 + [0] * 12 if start is None else start
    return converge_pruned_point(mock_submit, get, start, pool, eps=1e-13, pad=2, rate_tol=RATE_TOL, max_steps=14,
                                 pool_check=pool_check, speculative=speculative, cancel=cancel, prev=prev,
                                 log=lambda m: print("   " + m))


def main():
    global DISTORTION
    pool = (24, 24)
    out = run()
    h = out["history"]
    err = out["result"]["rate_ritz"] / R_TRUE - 1
    first = h[0]["rate"] / R_TRUE - 1
    print(f"1. accepted {out['accepted']} after {len(h)} runs: rate error {err:+.1e} (first staircase {first:+.1e}), "
          f"last change {out['rate_change']:+.1e}, pool {out['pool']}")
    assert out["accepted"] and abs(err) <= 2 * RATE_TOL and abs(first) > 1e-3
    for a, b in zip(h, h[1:]):
        sa = a["stair"] + [0] * (len(b["stair"]) - len(a["stair"]))
        assert all(x <= y for x, y in zip(sa, b["stair"])), "ladder not nested"
    print("2. the ladder is nested")
    assert out["pool"][0] > pool[0]
    print(f"3. the pool grew in n_a: {pool} -> {out['pool']}")
    DISTORTION = 3e-3
    print("4. with a pool distortion")
    out = run()
    err = out["result"]["rate_ritz"] / R_TRUE - 1
    left = DISTORTION * 2.0 ** (-(sum(out["pool"]) - 48) / 8)
    checks = [h for h in out["history"] if h["step"] == "pool check"]
    print(f"   accepted {out['accepted']} in pool {out['pool']} after {len(checks)} pool checks: rate error {err:+.1e} "
          f"(distortion left {left:.1e})")
    assert out["accepted"] and len(checks) >= 2 and abs(err) <= 2 * RATE_TOL
    print("   without the pool check:")
    out = run(pool_check=None)
    err_off = out["result"]["rate_ritz"] / R_TRUE - 1
    print(f"   accepted {out['accepted']} in pool {out['pool']}: rate error {err_off:+.1e}")
    assert out["accepted"] and abs(err_off) > 2 * RATE_TOL

    DISTORTION = 0.0
    print("5. speculative first stage, from the converged staircase of check 1")
    conv = run()
    out = run(start=conv["stair"], pool=conv["pool"], speculative=True)
    steps = [h["step"] for h in out["history"]]
    print(f"   accepted {out['accepted']} after {steps}")
    assert out["accepted"] and steps == ["start", "widen", "pool check"]
    print("   from a bad start:")
    cancelled = []
    out = run(speculative=True, cancel=cancelled.append)
    err = out["result"]["rate_ritz"] / R_TRUE - 1
    print(f"   accepted {out['accepted']} after {len(out['history'])} runs, rate error {err:+.1e}, "
          f"{len(cancelled)} run cancelled")
    assert out["accepted"] and abs(err) <= 2 * RATE_TOL and len(cancelled) == 1

    print("6. deadline after 4 results")
    calls = []

    def get(r):
        calls.append(1)
        if len(calls) > 4:
            raise TimeoutError
        return r

    out = run(get=get)
    print(f"   accepted {out['accepted']}, timed out {out['timed_out']}, {len(out['history'])} runs, "
          f"last rate {out['result']['rate_ritz']:.3e}")
    assert not out["accepted"] and out["timed_out"] and len(out["history"]) == 4
    assert out["result"]["rate_ritz"] == out["history"][-1]["rate"]

    print("7. resume from the last run of check 6")
    h = out["history"][-1]
    res = run(prev=dict(stair=h["stair"], pool=h["pool"], rate=h["rate"]))
    first = res["history"][0]
    err = res["result"]["rate_ritz"] / R_TRUE - 1
    print(f"   accepted {res['accepted']} after {len(res['history'])} runs (first: {first['step']}, "
          f"{sum(first['stair'])} labels vs {sum(h['stair'])} before), rate error {err:+.1e}")
    assert res["accepted"] and first["step"] == "widen" and sum(first["stair"]) > sum(h["stair"])
    assert abs(err) <= 2 * RATE_TOL
    print("\nall checks passed")


if __name__ == "__main__":
    main()
