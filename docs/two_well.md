# Two-well memory basis (`models/two_well.py`)

A truncation of the memory mode that follows the cat instead of the Fock
ladder, so that larger `alpha_sq` does not cost more memory levels.

## The basis

The lowest `M` eigenvectors of the auxiliary Kerr Hamiltonian

    K = (a†² - β*²)(a² - β²)

(Dubovitskii, [arXiv:2407.17299](https://arxiv.org/abs/2407.17299), where its
eigenstates diagonalize the leakage of `κ₂ D[a² - α²]`). The zero doublet spans
the cats `|±β⟩`, the next doublets are the excitations of the two wells,
ordered by `K` (≈ `4|β|² l` for the `l`-th), and the barrier states sit
higher. `two_well_basis(M, beta_sq, n_big)` diagonalizes `K` in `n_big` Fock
levels, `M/2` states per parity sector (definite parity; whole doublets kept),
and returns them even and odd alternating (even first), each parity by
increasing `K`, with the largest component of each state real positive. Both
conventions matter when a state vector computed on the cluster (a Ritz vector)
is read locally: the zero doublet's two `K` differ only by rounding (±1e-14),
so a plain sort by `K` put the odd cat first on one machine and the even cat
first on another, and `eigh`'s phases depend on the LAPACK build.

## The model

`polynomial_matrix(terms, n_a, n_b, memory_basis=P)` builds each memory
monomial `a†^m a^n` in the `n_big` Fock space and projects it, `P† a†^m a^n P`.
Projecting monomials, not products of the projected `a`, is what makes
`n_states = n_big` an exact change of basis (`tests/test_two_well.py`, check 2),
and the result is still a Lindbladian (Galerkin truncation of `H` and of each
jump). The inter-well matrix elements that carry the bit-flip, of order
`e^{-2|β|²}`, are computed directly.

`TwoWellPolynomialLindbladian.from_polynomial(model, beta_sq=..., n_big=140)`
wraps any `PolynomialLindbladian`. In `solve_point_ks` its `n_a` is `M` (even);
`n_b` is unchanged. There is no frame transformation (`V is None`), so the
pipeline's `tail_a` is the weight on the last 3 basis states, the truncation
check of this basis. Stored with each result: `two_well_beta_sq_re/_im`,
`two_well_n_big`, `two_well_mu_last` / `two_well_mu_next` (`K` of the last kept
and first dropped doublet) and `two_well_top_weight` (the build refuses
`n_big` when a basis state has weight > 1e-24 on the top 10 Fock levels).

## Choosing `β²`

`β²` only centres the basis: the dynamics is the model's. For
`H = epsilon_d/2 (b + b†) + g (a² b† + h.c.)` the dark state has
`a² = -epsilon_d / (2 g)`; `sympy_simple` uses the normal-ordered `g` but the
plain `epsilon_d`, so this is `≈ -1.027 alpha_sq`, not `-alpha_sq`.
`RWA/notebooks/sweep_alpha_RWA_two_well.ipynb` compares both centres against
the Fock-basis rates of `sweep_alpha_RWA_sympy_simple.ipynb`.

## Cost

The pipeline applies dense operators on the GPU, so the cost per step goes as
`(M n_b)³`, against `(n_a n_b)³` in Fock; sparsity plays no part (the
projected memory operators are dense). A sparse direct solve (shift-invert)
is the wrong tool for this basis: the LU fill is close to dense.

## Joint memory-buffer basis (`JointPolynomialLindbladian`)

A product truncation `M x n_b` spends most of its states on pairs (high memory
excitation, high buffer level) that the dynamics never populates: the buffer is
excited only together with the lowest memory doublets. On the `alpha_sq = 7`
Ritz vector of `sympy_simple` (`results/sweep_alpha_RWA_two_well_xritz.pkl`),
holding it to a dropped weight of 1e-11 takes 140 states in the best rectangle
but 49 in the joint basis below.

**The basis.** The lowest `k` eigenvectors of `G† G`, `G = H - (i/2) Σ L_k† L_k`
the model's no-jump generator, memory and buffer together. Its zero modes are
the dark states (exactly cat ⊗ vacuum for the ideal model), its low states the
slowest-leaking joint excitations. It is diagonalized inside a product space
`S0` = two-well(`n_mem`) × Fock(`n_buf`), with `G` applied term by term in a
larger Fock space (`n_big` × `n_buf + nb_margin`; no big matrix is formed), per
memory parity (`G` must conserve it: the build refuses otherwise), `k/2` states
per parity, even and odd alternating, largest component real positive.
Operators are projected monomial by monomial (`Q† V† (a†^m a^n ⊗ b†^p b^q) V Q`),
so the result is a Lindbladian. In `solve_point_ks`: `n_a = k`, `n_b = 1`
(`tail_a` = weight on the 3 highest joint states; `tail_b` is 1).

**Choosing `S0`.** `S0` should be a product truncation that is converged on its
own: the joint basis compresses it. `G† G` also ranks low a few states far from
the cat (high memory occupation where the exchange `g (a² b† + h.c.)`
interferes destructively, `G ψ ≈ 0`); they sit at the edge of `S0` whatever its
size, cost basis states, and do not bias the projection. An oversized `S0` adds
more of them (49 states at 1e-11 in 26 × 19, 73 in 50 × 25, on the same Ritz
vector). `joint_edge_weight` / `joint_n_edge_states` record them. A memory
confinement `confine · K_mem` added to `G† G` makes things worse (75 states at
`confine = g²`): it also pushes up the high-`K` memory states of the bit-flip
path. The build refuses a cut between two `G† G` eigenvalues closer than
`min_cut_gap` (which one is kept would depend on rounding).

**Checks** (`tests/test_two_well.py` 5–8): term-by-term `G` equals the dense
operator; states orthonormal, parity-definite, reproducible, zero modes = dark
states; keeping all of `S0` reproduces the product Liouvillian spectrum (1e-14).
Off the test file: at `alpha_sq = 2` (dense local shift-invert), the joint rate
converges to the product one as 2e-4, 6e-6, 4e-7, 1e-8 for `k` = 16, 24, 32,
48 (`S0` = 12 × 6), and the product rate matches the cluster Fock one to 6e-8.
`RWA/notebooks/sweep_alpha_RWA_joint.ipynb` checks it on the rate at `alpha_sq`
4–7.

**Result on the rate** (`RWA/notebooks/sweep_alpha_RWA_joint.ipynb`, 2026-10-28,
`sympy_simple`, `S0` = 26 × 19, band-4 tolerances), rate / `S0` product rate − 1:

| `alpha_sq` | k = 40 | 50 | 60 | 80 | pipeline resolution |
|---|---|---|---|---|---|
| 4 | +3.3e-3 | +1.3e-3 | +2.5e-4 | +5.3e-6 | ~6e-6 |
| 6 | +0.19 | +3.8e-2 | +5.7e-3 | +1.3e-4 | ~4e-4 |
| 7 | +6.6 | +0.19 | +0.51 | +1.3e-2 | ~3e-3 |

(`S0` = 34 × 22 at `alpha_sq = 7`: +0.54, +1.8e-2 at k = 60, 80.) Converged at
k = 80 for `alpha_sq` ≤ 6, not at 7, and not monotonic there. **`tail_a` is not
a convergence check in this basis**: 1e-11 at `alpha_sq = 7`, k = 40, with the
rate 7.6 times off; the weight analysis above (49 states) failed the same way.
The rate depends on the left eigenvector too (close to the `Jz` invariant,
spread over the barrier states of the bit-flip path), which a weight criterion
on the right eigenvector does not see, and `G† G` ranks those states late. The
product two-well basis keeps them by construction and its `tail_a` tracked the
error. Each task took ~20 s whatever k (overhead-dominated at these sizes):
4–5x faster than the `S0` product, not the `(d ratio)³`. Use the product
two-well basis for rates; a joint ordering would need to keep the bit-flip-path
states explicitly and be validated on the rate.
