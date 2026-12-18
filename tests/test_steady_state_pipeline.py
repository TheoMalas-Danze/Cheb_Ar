"""CPU checks of the host-side parts of ``pipeline/steady_state.py``.

The steady-state solve itself needs the GPU propagator; its algebra is checked
on a dense model in ``tests/test_krylov_schur_cpu.py`` (``main_steady_state``).
Here: the Fock observables in the three bases a run can be written in, the
hand-over from a rate result to the steady-state call, and the time-capped
solve (``max_solve_seconds``) on the dense model of ``test_krylov_schur_cpu.py``.

    PYTHONPATH=src:../dynamiqs JAX_PLATFORMS=cpu python tests/test_steady_state_pipeline.py
"""

import numpy as np
from scipy.special import factorial

from floquet_lindblad.pipeline.steady_state import _fock_observables, _solve_by_cycle, steady_state_kwargs

N_A, N_B = 30, 4
ALPHA = 1.3 - 0.7j


def cat_mixture():
    """``p |alpha><alpha| + (1-p) |-alpha><-alpha|`` with the buffer in |1>, in the Fock basis."""
    n = np.arange(N_A)
    coh = np.exp(-abs(ALPHA) ** 2 / 2) * ALPHA**n / np.sqrt(factorial(n))
    p = 0.7
    rho_a = p * np.outer(coh, coh.conj()) + (1 - p) * np.outer((-1) ** n * coh, ((-1) ** n * coh).conj())
    rho_b = np.zeros((N_B, N_B))
    rho_b[1, 1] = 1.0
    return np.kron(rho_a, rho_b), p


def check(obs, p, label):
    imbalance = 2 * p - 1
    assert abs(obs["n_a_mean"] - abs(ALPHA) ** 2) < 1e-10, (label, obs["n_a_mean"])
    assert abs(obs["n_b_mean"] - 1) < 1e-12, (label, obs["n_b_mean"])
    assert abs(obs["a_mean"] - imbalance * ALPHA) < 1e-10, (label, obs["a_mean"])  # <a> sees the imbalance
    assert abs(obs["a2_mean"] - ALPHA**2) < 1e-10, (label, obs["a2_mean"])  # <a^2> does not
    assert abs(obs["b_mean"]) < 1e-12, (label, obs["b_mean"])
    assert abs(obs["fock_weight_a"].sum() - 1) < 1e-12 and abs(obs["fock_weight_b"].sum() - 1) < 1e-12, label
    assert obs["rho_a"].shape == (N_A, N_A) and obs["rho_b"].shape == (N_B, N_B), label
    print(f"{label:>12}: <n_a> {obs['n_a_mean']:.6f}, <a> {obs['a_mean']:.6f}, <a^2> {obs['a2_mean']:.6f}, "
          f"parity {obs['parity_a']:+.2e}, tail_a {obs['tail_a']:.1e}")


def main():
    rho, p = cat_mixture()
    rng = np.random.default_rng(0)

    # 1. Fock basis (a builder without frame transformation)
    check(_fock_observables(rho, None, N_A, N_B, 3), p, "Fock")

    # 2. a full unitary basis (interaction frame): M = V^dag rho V
    X = rng.normal(size=(N_A * N_B,) * 2) + 1j * rng.normal(size=(N_A * N_B,) * 2)
    V, _ = np.linalg.qr(X)
    check(_fock_observables(V.conj().T @ rho @ V, V, N_A, N_B, 3), p, "unitary")

    # 3. a rectangular basis that contains the state's support (a pruned staircase)
    w, U = np.linalg.eigh(rho)
    support = U[:, w > 1e-14]
    extra = np.linalg.qr(rng.normal(size=(N_A * N_B, 5)) + 0j)[0]
    Vr, _ = np.linalg.qr(np.hstack([support, extra - support @ (support.conj().T @ extra)]))
    check(_fock_observables(Vr.conj().T @ rho @ Vr, Vr, N_A, N_B, 3), p, "rectangular")

    # 4. hand-over from a rate result
    rate_result = {
        "alpha_sq": 3.0, "eps_p": 0.5, "n_a": 43, "n_b": 24, "kappa_b": 2.3, "hamiltonian": "interaction",
        "x_ritz": np.zeros(4), "V": None, "rate": {"real": 1.6e-3, "imag": 1e-15},
        "settings": {"m": 50, "k": 12, "rtol_final": 1e-12, "n_blocks_final": 50, "ode_method": "Dopri8"},
    }
    kw = steady_state_kwargs(rate_result, n_c=100)
    assert kw["rate"] == 1.6e-3 and kw["hamiltonian"] == "interaction" and kw["n_c"] == 100
    assert kw["rtol_final"] == 1e-12 and kw["ode_method"] == "Dopri8" and "n_blocks_final" not in kw
    assert kw["V_q"] is None and kw["q"] is rate_result["x_ritz"]
    for bad, msg in (({"error": "boom"}, "failed"), ({"x_ritz": None}, None)):
        r = dict(rate_result, **bad) if msg else {k: v for k, v in rate_result.items() if k != "V"}
        try:
            steady_state_kwargs(r)
        except ValueError:
            pass
        else:
            raise AssertionError(f"steady_state_kwargs accepted {bad}")
    try:
        steady_state_kwargs(dict(rate_result, hamiltonian="interaction_split_pruned"))
    except ValueError:
        pass
    else:
        raise AssertionError("a callable builder's name must not be looked up silently")
    print("hand-over: ok")

    # 5. the time-capped solve: cycle by cycle is the same iteration as one call
    from test_krylov_schur_cpu import SEED, build_lindblad_propagator, lindblad_solver

    solver = lindblad_solver(build_lindblad_propagator())
    x0 = solver.make_x0(seed=SEED)
    kw = dict(m=10, k=4, res_tol=1e-12, max_cycles=40)
    ref = solver.solve(x0, log=None, **kw)
    by_cycle, stopped = _solve_by_cycle(solver, deadline=float("inf"), x0=x0, log=None, **kw)
    assert ref["converged"] and by_cycle["converged"] and not stopped
    assert by_cycle["n_apply"] == ref["n_apply"] and by_cycle["n_cycles"] == ref["n_cycles"] == len(by_cycle["history"])
    assert abs(by_cycle["mu"] - ref["mu"]) < 1e-13, abs(by_cycle["mu"] - ref["mu"])
    assert np.linalg.norm(np.asarray(by_cycle["x_ritz"] - ref["x_ritz"])) < 1e-10
    assert ref["n_cycles"] > 2
    half, _ = _solve_by_cycle(solver, deadline=float("inf"), x0=x0, log=None, **dict(kw, max_cycles=2))
    assert not half["converged"]
    rest, _ = _solve_by_cycle(solver, deadline=float("inf"), state=half["state"], log=None, **kw)
    assert rest["n_apply"] == ref["n_apply"] and abs(rest["mu"] - ref["mu"]) < 1e-13  # the resume, as in polishing
    late, stopped = _solve_by_cycle(solver, deadline=0.0, x0=x0, log=None, **kw)
    assert stopped and late["n_cycles"] == 1 and not late["converged"]
    print(f"time-capped solve: same iteration cycle by cycle ({ref['n_cycles']} cycles, {ref['n_apply']} applications), "
          "stops after one cycle past the deadline: ok")
    print("\nall checks passed")


if __name__ == "__main__":
    main()
