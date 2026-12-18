"""CPU checks of the ``cos_sin_4ej`` model (``models.ats``), off the cluster.

The model replaces the full-ATS nonlinearity ``-2 E_J sin(eps_p) [sin(phi_a + phi_b) - phi_a - phi_b]``
by ``-4 E_J sin(eps_p) [cos(phi_a) sin(phi_b) - phi_b]``.

1. **The Hamiltonian is the one asked for.** The one-period Floquet map of ``cos_sin_4ej`` (and of
   ``cos_sin_4ej_split``), in Fock coordinates, equals a scipy integration of the lab-frame Lindbladian
   written here by hand: ``w_a a†a + w_b b†b + eps_d cos(w_d t)(b + b†) - 4 E_J sin(eps_p)[cos(phi_a) sin(phi_b) - phi_b]``,
   jumps ``sqrt(kappa_1) a``, ``sqrt(kappa_b) b``. The derived rates are recomputed here from the true
   two-photon coupling ``g = 2 sin(eps_p) E_J phi_a^2 phi_b`` (``eps_d = 2 alpha_sq g``,
   ``kappa_1 = 0.005 * 4 g^2 / kappa_b``), so ``alpha_sq`` is ``|alpha|^2`` of this model.
2. **Bookkeeping.** ``params`` records ``E_J`` (not doubled), ``ej_prefactor = 4``, ``parity_protected``,
   and holds numbers only (the pipelines cast every value; a string failed the first cluster run);
   ``parity_protected`` cannot be overridden.
3. **A pruned split model is well formed** (dims ``(k, 1)``, ``V`` orthonormal), and keeping every
   eigenvector gives the spectrum of the unpruned map.

Run with the workspace pixi python, the patched dynamiqs beside the repo:

    PYTHONPATH=src:../dynamiqs JAX_PLATFORMS=cpu python tests/test_ats_cos_sin_cpu.py
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import cosm, sinm

from floquet_lindblad.models import HAMILTONIANS
from floquet_lindblad.models.ats import E_J, KAPPA_B, PHI_A, PHI_B, W_A

KW = dict(n_a=6, n_b=3, alpha_sq=1.5, epsilon_p=0.3, kappa_b=0.9, n_periods=1)


def interaction_map(lind):
    """One-period map of the interaction-picture master equation, end-of-block phases applied (column-major)."""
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
    return np.kron(ph.conj(), ph)[:, None] * E_T


def lab_map(lind):
    """The Floquet map in Fock coordinates (needs V)."""
    V = np.asarray(lind.V)
    U = np.kron(V.conj(), V)  # vec(V X V†) = (V* ⊗ V) vec(X), column-major
    return U @ interaction_map(lind) @ U.conj().T


def reference_map(n_a, n_b, alpha_sq, epsilon_p, kappa_b, n_periods):
    """The lab-frame Lindbladian of the cos·sin 4 E_J model, written from scratch, integrated over one period."""
    a1 = np.diag(np.sqrt(np.arange(1, n_a)), 1)
    b1 = np.diag(np.sqrt(np.arange(1, n_b)), 1)
    a, b = np.kron(a1, np.eye(n_b)), np.kron(np.eye(n_a), b1)
    phi_a = PHI_A * (np.kron(a1 + a1.T, np.eye(n_b)))
    phi_b = PHI_B * (np.kron(np.eye(n_a), b1 + b1.T))
    # cos(phi_a) and sin(phi_b) act on different modes: compute each on its own mode, then tensor
    cos_a = np.kron(cosm(PHI_A * (a1 + a1.T)), np.eye(n_b))
    sin_b = np.kron(np.eye(n_a), sinm(PHI_B * (b1 + b1.T)))
    assert np.allclose(cosm(phi_a), cos_a) and np.allclose(sinm(phi_b), sin_b)

    g = 2 * np.sin(epsilon_p) * E_J * PHI_A**2 * PHI_B
    eps_d = 2 * alpha_sq * g
    kappa_1 = 0.005 * 4 * g**2 / kappa_b
    w_a, w_b = W_A, 2 * W_A
    H0 = w_a * a.T @ a + w_b * b.T @ b - 4 * E_J * np.sin(epsilon_p) * (cos_a @ sin_b - phi_b)
    Hd = b + b.T
    jumps = [np.sqrt(kappa_1) * a, np.sqrt(kappa_b) * b]
    d = n_a * n_b
    I = np.eye(d)
    D = sum(np.kron(J.conj(), J) - 0.5 * np.kron(I, J.T @ J) - 0.5 * np.kron((J.T @ J).T, I) for J in jumps)

    def superop(t):
        H = H0 + eps_d * np.cos(w_b * t) * Hd
        return -1j * (np.kron(I, H) - np.kron(H.T, I)) + D

    T = n_periods * 2 * np.pi / w_a
    sol = solve_ivp(lambda t, y: (superop(t) @ y.reshape(d * d, d * d)).ravel(), (0, T),
                    np.eye(d * d, dtype=complex).ravel(), method="DOP853", rtol=1e-11, atol=1e-13)
    return sol.y[:, -1].reshape(d * d, d * d), dict(g=g, epsilon_d=eps_d, kappa_1=kappa_1)


def main_hamiltonian():
    M_ref, ref = reference_map(**KW)
    for name in ("cos_sin_4ej", "cos_sin_4ej_split"):
        lind = HAMILTONIANS[name](**KW)
        for k, v in ref.items():
            assert np.isclose(lind.params[k], v, rtol=1e-12), (name, k, lind.params[k], v)
        err = np.linalg.norm(lab_map(lind) - M_ref) / np.linalg.norm(M_ref)
        print(f"1. {name}: |Phi - Phi_hand| / |Phi| = {err:.1e}; g = {lind.params['g']:.6f} "
              f"(full ATS at this eps_p: {ref['g'] / 2:.6f})")
        assert err < 1e-9


def main_params():
    p = HAMILTONIANS["cos_sin_4ej"](**KW).params
    print(f"2. params: E_J = {p['E_J']:.4f}, ej_prefactor {p['ej_prefactor']}, "
          f"parity_protected {p['parity_protected']}, kappa_b {p['kappa_b']}")
    assert p["E_J"] == E_J and p["ej_prefactor"] == 4.0 and p["parity_protected"]
    # the pipelines return {k: py(v)}, py = float or complex of np.asarray(v): every value must be numeric
    for k, v in p.items():
        a = np.asarray(v)
        complex(a) if np.iscomplexobj(a) else float(a)
    assert p["kappa_b"] == KW["kappa_b"] != KAPPA_B
    try:
        HAMILTONIANS["cos_sin_4ej"](parity_protected=False, **KW)
    except TypeError:
        pass
    else:
        raise AssertionError("parity_protected override accepted")


def main_pruned():
    full = np.linalg.eigvals(interaction_map(HAMILTONIANS["cos_sin_4ej_split"](**KW)))
    lind = HAMILTONIANS["cos_sin_4ej_split"](keep_staircase=[KW["n_b"]] * KW["n_a"], **KW)
    kept = np.linalg.eigvals(interaction_map(lind))
    d = np.abs(full[:, None] - kept[None, :])
    err = max(d.min(axis=1).max(), d.min(axis=0).max())
    pr = HAMILTONIANS["cos_sin_4ej_split"](keep_staircase=[3, 3, 2, 2, 1, 1], **KW)
    k = pr.params["k_kept"]
    V = np.asarray(pr.V)
    print(f"3. keep-all spectrum differs by {err:.1e}; pruned k = {k}, dims {tuple(pr.H.dims)}, "
          f"|V†V - 1| = {np.abs(V.conj().T @ V - np.eye(k)).max():.1e}")
    assert err < 1e-12 and tuple(pr.H.dims) == (k, 1) and 0 < k < KW["n_a"] * KW["n_b"]
    assert np.abs(V.conj().T @ V - np.eye(k)).max() < 1e-12


def main():
    main_params()
    main_hamiltonian()
    main_pruned()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
