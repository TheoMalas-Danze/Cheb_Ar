"""Bit-flip rate of the memory-only Lindbladian of docs/adiabatic_elimination_lindbladian.md.

Model (eliminated buffer):
    drho/dt = -i[H_c, rho] + kappa_b D[c S] rho + kappa_1 D[a] rho
    S = g a^2 + eps_d / 2,  c = (Delta_b + i kappa_b / 2)^-1,
    Delta_b = d0 + K_b n_b,  d0 = a_coef n,  a_coef = 2 chi phi_a^2 phi_b^2,  K_b = 2 chi phi_b^4,
    H_c = -chi phi_a^4 n^2 + chi phi_a^2 phi_b^2 {n, n_b} + 3 chi phi_b^4 n_b^2.
Optional second-order shifts (ats._rwa_shifts, Omega = w_a), H_eff + D_a n_a + D_b n_b:
    d0 -> d0 - D_b in the cubic, and H_c -> H_c + D_a n - D_b n_b.
Ordering "SFS" (default): n_b = S^dag F(Delta_b)^-1 S, solved self-consistently, so L^dag L = kappa_b n_b.
Ordering "sym": n_b = F^-1/2 S^dag S F^-1/2 (another Hermitian, positive choice; measures the ambiguity).

Two-mode reference (the md's starting point):
    H_eff = g (a^2 b^dag + h.c.) + eps_d/2 (b + b^dag) - chi M^2,  M = phi_a^2 n_a + phi_b^2 n_b,
    jumps sqrt(kappa_b) b, sqrt(kappa_1) a.

Parameters: the ats_rate_vs_alpha_all grid (models/ats.py constants), chi = (2 E_J sin eps_p)^2
(phi_a^2 / w_a + phi_b^2 / w_b), w_b = 2 w_a. Rate = -Re(lambda) of the slowest mode of the block
rho_{even, odd} (memory parity), which holds the bit-flip mode.
"""

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _ats_constants(*names):
    """Module constants of models/ats.py (single source of truth), read without importing jax/dynamiqs."""
    import ast
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "floquet_lindblad" / "models" / "ats.py"
    found = {}
    for node in ast.parse(src.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in names:
            found[node.targets[0].id] = eval(compile(ast.Expression(node.value), "ats.py", "eval"), {"np": np})
    return tuple(found[n] for n in names)


W_A, KAPPA_B_REF, E_J, PHI_A, PHI_B = _ats_constants("W_A", "KAPPA_B", "E_J", "PHI_A", "PHI_B")


def _ats_function(name):
    """A pure-arithmetic function of models/ats.py, compiled from its source without importing jax/dynamiqs."""
    import ast
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "floquet_lindblad" / "models" / "ats.py"
    tree = ast.parse(src.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "ats.py", "exec"), ns)
    return ns[name]


_rwa_shifts = _ats_function("_rwa_shifts")  # (D_a, D_b), second-order RWA of the cubic, Omega = w_a
EPS_P_REF = 0.1  # kappa_b = sin(eps_p) / sin(0.1) KAPPA_B: kappa_b / g of the ats_rate_vs_alpha_all grid


def params(alpha_sq, eps_p, chi_scale=1.0, kappa_1_on=True, D_a_on=False, D_b_on=False):
    g = np.sin(eps_p) * E_J * PHI_A**2 * PHI_B
    kappa_b = np.sin(eps_p) / np.sin(EPS_P_REF) * KAPPA_B_REF
    kappa_2 = 4 * g**2 / kappa_b
    G = 2 * E_J * np.sin(eps_p)
    chi = chi_scale * G**2 * (PHI_A**2 / W_A + PHI_B**2 / (2 * W_A))
    D_a, D_b = _rwa_shifts(g, W_A, PHI_A, PHI_B)
    return dict(g=g, kappa_b=kappa_b, D_a=D_a if D_a_on else 0.0, D_b=D_b if D_b_on else 0.0, kappa_2=kappa_2, kappa_1=0.005 * kappa_2 if kappa_1_on else 0.0,
                eps_d=2 * alpha_sq * g, chi=chi, a_coef=2 * chi * PHI_A**2 * PHI_B**2, K_b=2 * chi * PHI_B**4)


def destroy(n):
    return np.diag(np.sqrt(np.arange(1, n)), 1).astype(complex)


def herm_fn(A, f):
    w, V = np.linalg.eigh((A + A.conj().T) / 2)
    return (V * f(w)) @ V.conj().T


def eliminated_ops(p, N, pad=30, ordering="SFS", tol=1e-13, max_iter=2000):
    """(H_c, L_b, a) on N Fock states, built on N + pad and truncated."""
    M = N + pad
    a = destroy(M)
    n = a.conj().T @ a
    S = p["g"] * a @ a + p["eps_d"] / 2 * np.eye(M)
    sS = S.conj().T @ S
    kb, ac, Kb, Db = p["kappa_b"], p["a_coef"], p["K_b"], p["D_b"]
    # optional: the memory-buffer cross-Kerr scaled by cross_scale (1 - f for a bare buffer shift f a_coef n_a b^dag b,
    # which cancels a fraction f of it), in Delta_b and in the {n, n_b} term of H_c alike
    xs = p.get("cross_scale", 1.0)
    ac = xs * ac
    # D_b b^dag b shifts the buffer detuning: Delta_b = d0 - D_b + K_b n_b (d0 -> d0 - D_b in the cubic)
    d0 = ac * n - Db * np.eye(M)
    if p["chi"] == 0:
        Delta = d0
        nb = sS / (Db**2 + kb**2 / 4)
    else:
        def nb_of(D):
            if ordering == "SFS":
                return S.conj().T @ herm_fn(D, lambda w: 1 / (w**2 + kb**2 / 4)) @ S
            Fh = herm_fn(D, lambda w: (w**2 + kb**2 / 4) ** -0.5)
            return Fh @ sS @ Fh

        Delta = d0  # n_b = 0 start; plain mixing 0.5 (fixed point of a decreasing map)
        for w in (0.5, 0.25, 0.1):
            D = Delta
            for _ in range(max_iter):
                new = d0 + Kb * nb_of(D)
                res = np.linalg.norm(new - D) / max(np.linalg.norm(new), 1e-300)
                if res < tol or not np.isfinite(res):
                    break
                D = (1 - w) * D + w * new
            if res < tol:
                Delta = new
                break
        else:
            raise RuntimeError(f"Delta_b fixed point not converged: res {res:.2e}")
        nb = nb_of(Delta)
    c = herm_fn(Delta, lambda w: 1 / (w + 1j * kb / 2))
    L = np.sqrt(kb) * c @ S
    chi = p["chi"]
    H = (-chi * PHI_A**4 * n @ n + xs * chi * PHI_A**2 * PHI_B**2 * (n @ nb + nb @ n)
         + 3 * chi * PHI_B**4 * nb @ nb)
    # second-order shifts: D_a n_a exactly (the memory frequency does not enter the buffer equation); D_b enters
    # through Delta_b above and adds -D_b n_b (h'(n) = D_a - D_b / rho^2, whose D_b part cancels against d0'^2 / 2 K_b)
    H = H + p["D_a"] * n - Db * nb
    H = (H + H.conj().T) / 2
    return H[:N, :N], L[:N, :N], a[:N, :N]


def odd_liouvillian(H, jumps):
    """Dense Liouvillian on the parity-odd coherences, rho_{eo} (+) rho_{oe} (m + n odd).

    H and the S-jump keep the memory parity; sqrt(kappa_1) a flips it, so a rho a^dag maps rho_{eo} to
    rho_{oe}: both blocks are needed. Row-major vec: A rho B -> A (x) B^T. Order: [vec rho_eo, vec rho_oe].
    """
    N = H.shape[0]
    e, o = np.arange(0, N, 2), np.arange(1, N, 2)
    ne, no = len(e), len(o)

    def blk(A, r, c):
        return A[np.ix_(r, c)]

    def sandwich(A, B):
        """A rho B as a 2 x 2 block superoperator on (rho_eo, rho_oe)."""
        S = np.zeros((2 * ne * no, 2 * ne * no), complex)
        k = ne * no
        S[:k, :k] = np.kron(blk(A, e, e), blk(B, o, o).T)  # eo <- eo
        S[:k, k:] = np.kron(blk(A, e, o), blk(B, e, o).T)  # eo <- oe
        S[k:, :k] = np.kron(blk(A, o, e), blk(B, o, e).T)  # oe <- eo
        S[k:, k:] = np.kron(blk(A, o, o), blk(B, e, e).T)  # oe <- oe
        return S

    I = np.eye(N)
    Lv = -1j * sandwich(H, I) + 1j * sandwich(I, H)
    for L in jumps:
        LdL = L.conj().T @ L
        Lv += sandwich(L, L.conj().T) - 0.5 * sandwich(LdL, I) - 0.5 * sandwich(I, LdL)
    return Lv


def slowest(Lv, k=3):
    """The k eigenvalues of smallest |lambda|, via the LU of the block (accurate for tiny rates)."""
    lu = sla.lu_factor(Lv)
    op = spla.LinearOperator(Lv.shape, matvec=lambda x: sla.lu_solve(lu, x), dtype=complex)
    mu = spla.eigs(op, k=k, which="LM", return_eigenvectors=False, tol=1e-14)
    lam = np.sort_complex(1 / mu)
    return lam[np.argsort(np.abs(lam))]


def rate_eliminated(alpha_sq, eps_p, N=60, ordering="SFS", **kw):
    p = params(alpha_sq, eps_p, **kw)
    H, L, a = eliminated_ops(p, N, ordering=ordering)
    jumps = [L] + ([np.sqrt(p["kappa_1"]) * a] if p["kappa_1"] > 0 else [])
    lam = slowest(odd_liouvillian(H, jumps))
    return -lam[0].real, lam, p


def rate_two_mode(alpha_sq, eps_p, Na=50, Nb=12, k=3, **kw):
    """Two-mode H_eff, block rho_{a-even, a-odd}, sparse shift-invert at 0."""
    p = params(alpha_sq, eps_p, **kw)
    a1, b1 = sp.diags(np.sqrt(np.arange(1, Na)), 1), sp.diags(np.sqrt(np.arange(1, Nb)), 1)
    Ia, Ib = sp.identity(Na), sp.identity(Nb)
    a, b = sp.kron(a1, Ib).tocsr(), sp.kron(Ia, b1).tocsr()
    na, nb = a.T @ a, b.T @ b
    Mop = PHI_A**2 * na + PHI_B**2 * nb
    H = (p["g"] * (a @ a @ b.T + a.T @ a.T @ b) + p["eps_d"] / 2 * (b + b.T) - p["chi"] * Mop @ Mop).astype(complex)
    jumps = [np.sqrt(p["kappa_b"]) * b] + ([np.sqrt(p["kappa_1"]) * a] if p["kappa_1"] > 0 else [])
    na_diag = np.repeat(np.arange(Na), Nb)
    rows, cols = np.where(na_diag % 2 == 0)[0], np.where(na_diag % 2 == 1)[0]

    def sub(A, idx):
        return A[idx][:, idx].tocsr()

    Ir, Ic = sp.identity(len(rows)), sp.identity(len(cols))
    Lv = -1j * sp.kron(sub(H, rows), Ic) + 1j * sp.kron(Ir, sub(H, cols).T)
    for L in jumps:
        L = L.astype(complex)
        LdL = (L.conj().T @ L).tocsr()
        Lv = Lv + sp.kron(sub(L, rows), sub(L, cols).conj()) - 0.5 * sp.kron(sub(LdL, rows), Ic) \
            - 0.5 * sp.kron(Ir, sub(LdL, cols).T)
    Lv = Lv.tocsc()
    lu = spla.splu(Lv)
    op = spla.LinearOperator(Lv.shape, matvec=lu.solve, dtype=complex)
    mu = spla.eigs(op, k=k, which="LM", return_eigenvectors=False, tol=1e-13)
    lam = 1 / mu
    lam = lam[np.argsort(np.abs(lam))]
    return -lam[0].real, lam, p
