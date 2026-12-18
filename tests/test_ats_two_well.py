"""CPU checks of the full-ATS two-well builder (``models.ats_two_well``), off the cluster.

1. **Fock limit.** With ``basis="fock"`` (subspace = the plain Fock truncation),
   the one-period Floquet map equals ``interaction_split``'s, compared in Fock
   coordinates after a scipy integration of the full superoperator (6 x 3).
   This checks the frame, the projection, the Chebyshev expansion and the
   matrix end-of-period map together.
2. **Expansion vs direct.** On a two-well subspace (M = 18, n_b = 10,
   ``alpha_sq`` = 4), the expanded ``H(t)`` and jumps equal ``Q(t)† O Q(t)``,
   ``Q(t) = e^{-i H_F t} Q``, built independently, at random times; ``L†L``
   equals ``j† j``.
3. **Through dynamiqs.** ``dq.mesolve`` and the pipeline's ``dq.mesolve_fast``
   (with the precomputed ``L†L``) propagate a state over one period like the
   scipy integration: the operators (``ChebyshevTimeQArray``) are accepted and
   evaluated correctly by the solvers.

Needs the patched dynamiqs checkout (``/workspace/dynamiqs`` beside the repo).
Run with the workspace pixi python (about a minute):

    PYTHONPATH=src:../dynamiqs JAX_PLATFORMS=cpu python tests/test_ats_two_well.py
"""

import numpy as np
from scipy.integrate import solve_ivp

from floquet_lindblad.models import HAMILTONIANS
from floquet_lindblad.models.ats import E_J, KAPPA_B, PHI_A, PHI_B, W_A, _derived_params
from floquet_lindblad.models.ats_two_well import TwoWellATS
from floquet_lindblad.models.polynomial import _ladder
from floquet_lindblad.models.two_well import two_well_basis


def interaction_map(H, jumps, T, d):
    """One-period map of the interaction-picture master equation (column-major superoperator)."""
    I = np.eye(d)

    def superop(t):
        Ht = np.asarray(H(t).to_jax())
        S = -1j * (np.kron(I, Ht) - np.kron(Ht.T, I))
        for J in jumps:
            Jt = np.asarray(J(t).to_jax())
            JdJ = Jt.conj().T @ Jt
            S += np.kron(Jt.conj(), Jt) - 0.5 * np.kron(I, JdJ) - 0.5 * np.kron(JdJ.T, I)
        return S

    sol = solve_ivp(lambda t, y: (superop(t) @ y.reshape(d * d, d * d)).ravel(), (0, T),
                    np.eye(d * d, dtype=complex).ravel(), method="DOP853", rtol=1e-11, atol=1e-13)
    return sol.y[:, -1].reshape(d * d, d * d)


def to_fock(E_T, before, after, d):
    M = np.zeros((d * d, d * d), complex)
    for k in range(d * d):
        X = np.zeros(d * d, complex)
        X[k] = 1
        X = X.reshape(d, d).T
        Y = (E_T @ before(X).T.ravel()).reshape(d, d).T
        M[:, k] = after(Y).T.ravel()
    return M


def main_fock_limit(n_a=6, n_b=3):
    kw = dict(n_a=n_a, n_b=n_b, alpha_sq=1.0, epsilon_p=0.1, n_periods=1)
    d = n_a * n_b
    L1 = HAMILTONIANS["interaction_split"](**kw)
    V, ph = np.asarray(L1.V), np.asarray(L1.output_phase)
    M1 = to_fock(interaction_map(L1.H, L1.jump_ops, L1.T_block, d), lambda X: V.conj().T @ X @ V,
                 lambda Y: V @ (ph[:, None] * Y * ph.conj()[None, :]) @ V.conj().T, d)
    L2 = TwoWellATS(basis="fock")(**kw)
    u = np.asarray(L2.output_phase)
    M2 = to_fock(interaction_map(L2.H, L2.jump_ops, L2.T_block, d), lambda X: X, lambda Y: u @ Y @ u.conj().T, d)
    err = np.linalg.norm(M2 - M1) / np.linalg.norm(M1)
    print(f"1. Fock limit ({n_a} x {n_b}): |Phi_two_well(fock) - Phi_split| / |Phi| = {err:.1e}, "
          f"cheb tail {L2.params['cheb_tail']:.1e}")
    assert err < 1e-12


def main_expansion(M=18, n_b=10, alpha_sq=4.0, n_big=70, margin=6):
    L = TwoWellATS(n_big=n_big, nb_margin=margin)(n_a=M, n_b=n_b, alpha_sq=alpha_sq, epsilon_p=0.1)
    p, T = _derived_params(alpha_sq, W_A, KAPPA_B, E_J, PHI_A, PHI_B, 0.1, 1)
    nA, nB = n_big, n_b + margin
    a = np.kron(_ladder(nA), np.eye(nB))
    b = np.kron(np.eye(nA), _ladder(nB))
    phi = PHI_A * (a + a.T) + PHI_B * (b + b.T)
    w, U = np.linalg.eigh(phi)
    N = (U * np.sin(w)) @ U.T - phi
    E = (np.arange(nA)[:, None] + 2 * np.arange(nB)[None, :]).ravel()
    N0 = N * (E[:, None] == E[None, :])
    s = 2 * E_J * np.sin(0.1)
    lam, V = np.linalg.eigh(W_A * a.T @ a + p["w_b"] * b.T @ b - s * (N - N0))
    P, _ = two_well_basis(M, complex(L.params["two_well_beta_sq_re"]), nA)
    Q = np.kron(P, np.eye(nB)[:, :n_b])
    Om = p["w_d"] / 2
    errs = []
    for t in np.random.default_rng(3).uniform(0, T, 4):
        Qt = V @ (np.exp(-1j * lam * t)[:, None] * (V.conj().T @ Q))
        H_dir = Qt.conj().T @ (p["epsilon_d"] * np.cos(p["w_d"] * t) * (b + b.T) - s * N0) @ Qt
        A_dir, B_dir = Qt.conj().T @ a @ Qt, Qt.conj().T @ b @ Qt
        j1 = np.asarray(L.jump_ops[0](t).to_jax()) / np.sqrt(p["kappa_1"])
        j2 = np.asarray(L.jump_ops[1](t).to_jax()) / np.sqrt(KAPPA_B)
        LdL = np.asarray(L.jump_ops_LdL[1](t).to_jax()) / KAPPA_B
        errs.append(max(np.abs(np.asarray(L.H(t).to_jax()) - H_dir).max() / np.abs(H_dir).max(),
                        np.abs(np.exp(-1j * Om * t) * j1 - A_dir).max() / np.abs(A_dir).max(),
                        np.abs(np.exp(-2j * Om * t) * j2 - B_dir).max() / np.abs(B_dir).max(),
                        np.abs(LdL - j2.conj().T @ j2).max() / np.abs(LdL).max()))
    print(f"2. expansion vs direct (M = {M}, n_b = {n_b}): max relative error {max(errs):.1e}, "
          f"cheb tail {L.params['cheb_tail']:.1e}, |u†u - 1| = {L.params['u_nonunitarity']:.1e}")
    assert max(errs) < 1e-11


def main_dynamiqs(n_a=6, n_b=3):
    import dynamiqs as dq
    import jax.numpy as jnp

    d = n_a * n_b
    L = TwoWellATS(basis="fock")(n_a=n_a, n_b=n_b, alpha_sq=1.0, epsilon_p=0.1)
    rng = np.random.default_rng(5)
    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho0 = X @ X.conj().T
    rho0 /= np.trace(rho0)
    E_T = interaction_map(L.H, L.jump_ops, L.T_block, d)
    ref = (E_T @ rho0.T.ravel()).reshape(d, d).T
    tsave = jnp.array([0.0, L.T_block])
    method = dq.method.Tsit5(rtol=1e-11, atol=1e-13)
    r0 = dq.asqarray(jnp.asarray(rho0), dims=(n_a, n_b))
    out = np.asarray(dq.mesolve(L.H, L.jump_ops, r0, tsave, method=method).states[-1].to_jax())
    out_fast = np.asarray(dq.mesolve_fast(L.H, L.jump_ops, L.jump_ops_LdL, r0, tsave, method=method,
                                          assume_hermitian=False).states[-1].to_jax())
    e1 = np.abs(out - ref).max() / np.abs(ref).max()
    e2 = np.abs(out_fast - ref).max() / np.abs(ref).max()
    print(f"3. dynamiqs one period vs scipy: mesolve {e1:.1e}, mesolve_fast {e2:.1e}")
    assert e1 < 1e-9 and e2 < 1e-9


def main():
    main_fock_limit()
    main_expansion()
    main_dynamiqs()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
