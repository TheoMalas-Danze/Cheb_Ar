# Floquet steady state by projecting out the bit-flip eigenvector

How to compute the steady state $\rho_{\mathrm{ss}}$ of the one-period map
$\Phi$ when the bit-flip eigenvector is already known, by working in the
subspace orthogonal to that eigenvector. This is a method note. The solver
support of §5 is implemented and checked on a dense 12-state model in
`tests/test_krylov_schur_cpu.py`. The procedure of §4 is
`floquet_lindblad.pipeline.solve_steady_state_ks`, a task run after the rate
run (`docs/sweeps.md`).

Notation follows `docs/krylov_schur.md` and `docs/pruned_eigenbasis.tex`.
$\Phi$ is the one-period map, frame rotation included (`output_phase`), and
$\langle A, B \rangle = \operatorname{Tr}(A^\dagger B)$ is the Hilbert–Schmidt
inner product. That is `jnp.vdot` on vectorised operators.

## 1. The problem

The steady state is the fixed point of the map:

$$
\Phi(\rho_{\mathrm{ss}}) = \rho_{\mathrm{ss}}, \qquad \operatorname{Tr} \rho_{\mathrm{ss}} = 1 .
$$

Below 1, the slowest eigenvalue is the bit-flip one,
$\mu_{\mathrm{bf}} = e^{-\Gamma T}$. The next modes, mainly the phase-flip pair,
come after it.

The steady state is the stroboscopic state at $t = nT$, in the Schrödinger
picture, written in the basis the map acts on (the kept eigenvectors of $H_F$).
At $t = nT$ the free rotation $e^{-i(\omega_a a^\dagger a + \omega_b b^\dagger b) T}$
is the identity, because $\omega_b = 2\omega_a$. So the lab frame and the
frame rotating at $(\omega_a, \omega_b)$ coincide there. $V_{\mathcal K}\,
\rho_{\mathrm{ss}} V_{\mathcal K}^\dagger$ gives it in the Fock basis of the pool.

**Why a direct computation is slow.** Iterate $\Phi$ from any trace-one state.
The error along the bit-flip mode decays as $\mu_{\mathrm{bf}}^n$, so reaching an
accuracy $\varepsilon$ takes

$$
n \approx \frac{\ln(1/\varepsilon)}{\Gamma T}
$$

periods. With $T = 0.248$ ns and $\varepsilon = 10^{-8}$:

| $\Gamma$ (1/ns) | $\Gamma T$ | periods |
|---|---|---|
| $10^{-3}$ | $2.5 \times 10^{-4}$ | $7 \times 10^{4}$ |
| $10^{-6}$ | $2.5 \times 10^{-7}$ | $7 \times 10^{7}$ |
| $10^{-8}$ | $2.5 \times 10^{-9}$ | $7 \times 10^{9}$ |

A Krylov method on $\Phi$ has the same problem in another form. The eigenvalues
$1$ and $\mu_{\mathrm{bf}}$ form a cluster of width $\Gamma T$, and the method has
to resolve that cluster.

**The mirror of the rate computation.** The rate solver has the opposite
problem: the steady state sits next to its target. It removes the steady state
by working on traceless operators (`project_traceless`). This is exact, because
the left eigenvector for eigenvalue 1 is known in closed form: it is the
identity, since $\Phi$ preserves the trace. Here the mode to remove is the bit
flip. Its left eigenvector is not known, but its right eigenvector is. It is
`x_ritz`, returned by every accepted rate run, which the solver returns
Hermitian, traceless and with unit norm.

## 2. The projection

Let $q$ be the normalised bit-flip eigenvector: $\Phi(q) = \mu q$ with
$\mu = \mu_{\mathrm{bf}}$, $\|q\| = 1$, $q = q^\dagger$, $\operatorname{Tr} q = 0$.
The orthogonal projector onto its complement is

$$
P(X) = X - \langle q, X \rangle\, q = X - \operatorname{Tr}(q X)\, q .
$$

Take an orthonormal basis $[\,q, Q_\perp\,]$. Since $q$ is an eigenvector, the
map is block upper triangular in that basis (a Schur step):

$$
\Phi = \begin{pmatrix} \mu & h^\dagger \\ 0 & \Phi_\perp \end{pmatrix},
\qquad
h^\dagger y = \langle q, \Phi(y) \rangle ,
\qquad
\Phi_\perp = P \Phi P \big|_{q^\perp} .
$$

Two properties follow.

1. **Spectrum.** Since $\det(\Phi - \lambda) = (\mu - \lambda)\det(\Phi_\perp - \lambda)$,
   the spectrum of $\Phi_\perp$ is that of $\Phi$ with one copy of $\mu_{\mathrm{bf}}$
   removed. In $q^\perp$, the eigenvalue 1 is separated from the next mode by
   $1 - |\mu_{\mathrm{next}}|$ rather than by $\Gamma T$. In the converged cells
   the next mode is 20 to 100 times faster than the bit flip.
2. **Trace.** Because $\operatorname{Tr} q = 0$, $P$ preserves the trace. For
   $v \in q^\perp$, $\operatorname{Tr}(P\Phi P v) = \operatorname{Tr}(\Phi v) = \operatorname{Tr} v$.
   So the trace is still a left eigenvector of $\Phi_\perp$ for eigenvalue 1, and
   every other eigenvector of $\Phi_\perp$ is traceless. The eigenvector for 1 is
   the only one with a trace, and a seed with nonzero trace is sure to contain it.

$q^\perp$ is **not** invariant under $\Phi$. For $y \in q^\perp$, the image
$\Phi(y)$ has a component $h^\dagger y$ along $q$. This is why the iteration is
on $P\Phi P$ and not on $\Phi$. It is also why the fixed point $y$ of
$\Phi_\perp$ is not yet $\rho_{\mathrm{ss}}$. The traceless subspace of the rate
solver does not have this problem: it is the kernel of a left eigenvector, so
$\Phi$ maps it to itself.

## 3. From the projected fixed point to $\rho_{\mathrm{ss}}$

Let $y \in q^\perp$ solve $\Phi_\perp y = y$, normalised to
$\operatorname{Tr} y = 1$. Write $\rho_{\mathrm{ss}} = y + c\, q$. Then
$\Phi(y) = y + (h^\dagger y)\, q$, and the fixed-point condition
$\Phi(\rho_{\mathrm{ss}}) = \rho_{\mathrm{ss}}$ gives

$$
c = \frac{\langle q, \Phi(y) \rangle}{1 - \mu} .
$$

The trace is already right, since $\operatorname{Tr} q = 0$.

The division by $1 - \mu \approx \Gamma T$ is the sensitive step. The numerator
is of order $c\,\Gamma T$ and has to be read above the integrator error. As for
the rate, a long block helps. Applying $\Phi$ $n$ times to $y$ gives
$\Phi^n(y) = y + c\,(1 - \mu^n)\, q$, so

$$
c = \frac{\langle q, \Phi^n(y) \rangle}{1 - \mu^n} .
$$

Here $\Phi^n$ is the raw map, with no projection in between. With the
$n = 50$ block that the rate's Rayleigh quotient already uses, the signal is
50 times larger. For $\mu$, take the value from the rate run, for example
$\mu = e^{-\Gamma T}$ with $\Gamma$ = `rate_bf`.

**What $c$ means.** The bit-flip eigenvector is close to the difference of the
two well populations, $q \propto |\alpha\rangle\langle\alpha| - |{-\alpha}\rangle\langle{-\alpha}|$
dressed by the buffer. So $c$ measures the population imbalance between the two
wells in the steady state.

**When $c = 0$ exactly.** Let $\Pi = (-1)^{a^\dagger a}$ and suppose the
Lindbladian commutes with the parity superoperator $\rho \mapsto \Pi \rho \Pi$.
Then $\rho_{\mathrm{ss}}$ is parity-even, $q$ is parity-odd, and
$\langle q, \rho_{\mathrm{ss}} \rangle = 0$, so $y = \rho_{\mathrm{ss}}$ with no
correction. This holds for the RWA models (see the parity split in
`RWA/notebooks/test_RWA_0.ipynb`) and for the `parity_protected` ATS
nonlinearity $\cos\varphi_a \sin\varphi_b$.

The default full ATS uses $\sin(\varphi_a + \varphi_b)$. Its expansion contains
terms odd in $\varphi_a$, for example $\varphi_a \varphi_b^2$, which break this
parity. Nothing forces $c = 0$ there, so $c$ has to be computed.

## 4. Procedure

**Inputs.** Start from an accepted rate run that kept `x_ritz` and `V`. The
worker-side `grid` mode keeps only the label weights, so it cannot be used.
Use the same model as that run: same $(\alpha^2, \epsilon_p)$, frame,
staircase, pool and integrator tier. $q$ is an eigenvector of that particular
reduced map. In another basis it is only approximately an eigenvector, so the
bit-flip mode would not be fully removed.

The kept basis $V_{\mathcal K}$ has orthonormal columns. So the inner product
of two operators is the same in the kept basis as in the pool's Fock basis, and
$P$ can be applied directly to the $k \times k$ vectors.

**Steps.**

1. Set $q$ = `x_ritz` (unit norm, Hermitian, traceless) and define
   `project_bf(v) = v - jnp.vdot(q, v) * q`.
2. Run Krylov–Schur with `project_bf` in place of `project_traceless`. The
   projection is applied in four places:
   - on the propagator input;
   - after the Gram–Schmidt step in `expand`;
   - on the seed;
   - on the returned Ritz vector.

   The decomposition is then that of $P\Phi P$. Use `target="LR"`: eigenvalue 1
   has the largest real part. Keep `hermitize_ritz=True`, since the eigenvalue
   is real.
3. Seed with $P(\rho_0)$, where $\rho_0$ has a nonzero trace. Either the
   identity over $k$, or a better guess: the even mixture of $|\pm\alpha\rangle$
   with the buffer in vacuum, written in the kept basis
   ($V_{\mathcal K}^\dagger \rho_0 V_{\mathcal K}$).
4. Normalise the result: $y$ = `x_ritz / trace(x_ritz)`.
5. Compute $c = \langle q, \Phi^n(y) \rangle / (1 - \mu^n)$ with the raw map,
   at the tightest tier of the rate run, with $n = 50$.
6. Form $\rho_{\mathrm{ss}} = y + c\, q$. In Fock it is $V_{\mathcal K}\, \rho_{\mathrm{ss}}\, V_{\mathcal K}^\dagger$.

**Expected cost.** About one rate run in the same basis, because the operator
and the integrator are the same. After the projection, the gap that sets the
convergence is $1 - |\mu_{\mathrm{next}}|$. That is no smaller than the gap the
rate run had to resolve, between $\mu_{\mathrm{bf}}$ and $\mu_{\mathrm{next}}$.
This is an estimate, not a measurement.

## 5. What the solver needs

*Done:* `set_projector`, `propagate_raw`, `apply_raw` and `fixed_point_check`
in `KrylovSchurLindblad` (`docs/krylov_schur.md` §4). The projector is
rank-one and passed to the jitted expansion as data,
$P(v) = v - \langle l, v\rangle / \langle l, r\rangle\, r$, which covers the
trace projection ($l = r = \mathbb 1$), `project_bf` ($l = r = q$) and the
spectral projector of §8 ($l = \ell$, $r = q$) without recompiling the
propagator. What follows is the original requirement.

`KrylovSchurLindblad` hard-wires `project_traceless`. It is built in
`_build_helpers` and captured by `_make_propagator`, `_build_expand`,
`make_x0`, `solve` and `ritz_vector`. Two changes are needed.

- **A projector argument**, so that `project_bf` can replace it in the four
  places of step 2. An alternative is `from_operator(apply=lambda v: P(Phi(P(v))))`,
  which needs a raw $\Phi$ first (next item).
- **A raw propagator**, with no trace projection, for step 5 and for the checks
  of §7. The current `propagate` projects its input onto traceless operators.
  On a trace-one state that removes the trace, so `residual_check` cannot be
  used on $\rho_{\mathrm{ss}}$ as it is.

## 6. Accuracy

Three sources of error.

1. **The division in $c$.** The error on $c$ is the integrator error on
   $\langle q, \Phi^n(y) \rangle$ divided by $1 - \mu^n$. This is the same
   ratio that limits the rate itself. A tier that resolves $\Gamma$ also
   resolves $c$, and cells flagged `below_tolerance_floor` are flagged for
   $c$ too.
2. **$q$ is not an exact eigenvector.** Its true residual
   $g = P\Phi(q)$ is what the rate run reports as `res_rel_1`, at the tight
   tolerance. In the fine scan around $\epsilon_p = 1.1$ it is
   $2 \times 10^{-9}$ to $5 \times 10^{-8}$. With $g \neq 0$, the lower-left
   block of §2 is $g$ instead of 0. Solving $\Phi_\perp y = y$ then drops a
   term $c\, g$, and the error on $y$ is to first order
   $\delta y \approx c\, (1 - \Phi_\perp)^{-1} g$. It is proportional to $c$,
   so it vanishes in the parity-symmetric models. It can be amplified by the
   inverse gap $1/(1 - |\mu_{\mathrm{next}}|)$, or by more if $\Phi_\perp$ is
   strongly non-normal.
3. **The basis.** The staircase was accepted on the bit-flip rate, not on
   $\rho_{\mathrm{ss}}$. Both live on the two wells, so the same basis should
   hold the steady state. This is an assumption to test: compute
   $\rho_{\mathrm{ss}}$ in the next widened staircase and compare observables
   (§7).

## 7. Checks

- **Physical state.** Anti-Hermitian part at round-off, trace 1, smallest
  eigenvalue $\geq -$ tolerance.
- **Fixed point of the raw map.** Compute
  $\|\Phi^n(\rho_{\mathrm{ss}}) - \rho_{\mathrm{ss}}\| / \|\rho_{\mathrm{ss}}\|$
  for $n = 1$ and $n = 50$. An error $\delta c$ shows up as
  $\delta c\,(1 - \mu^n)\, q$, which only the long block makes visible.
- **Basis.** $\langle a^\dagger a \rangle$, $\langle b^\dagger b \rangle$ and $c$
  should agree between the accepted staircase and the next widened one, to
  within the rate tolerance of the cell.
- **Reference.** On a truncation small enough to build $\Phi$ densely, as in
  the 12-state model of `tests/test_krylov_schur_cpu.py`, compare with the
  null vector of $\Phi - 1$, and with plain iteration over many periods.

## 8. Alternative: the left eigenvector

The exact counterpart of the traceless projection is the spectral projector

$$
\Pi(X) = X - \frac{\langle \ell, X \rangle}{\langle \ell, q \rangle}\, q ,
$$

with $\ell$ the left bit-flip eigenvector, $\Phi^\dagger(\ell) = \bar\mu\, \ell$.
By biorthogonality, $\rho_{\mathrm{ss}}$ lies in $\ker \langle \ell, \cdot \rangle$.
That subspace is invariant under $\Phi$, so iterating $\Phi \Pi$ gives
$\rho_{\mathrm{ss}}$ directly, with no back-substitution and no division by
$1 - \mu$. For eigenvalue 1 this is exactly what `project_traceless` does, with
$\ell = 1$.

The cost is $\ell$ itself. It is the slowest non-trivial eigenvector of the
adjoint map $\Phi^\dagger$, which is the Heisenberg-picture evolution propagated
backward over one period. That means a second solve, and propagation code the
repo does not have. $\ell$ is roughly the $J_z$-like "which well" observable
(`docs/two_well.md`).

The orthogonal projection of §2 uses only what the rate run already returns,
at the price of the correction $c$ of §3.

| | Bit-flip rate (current) | Steady state (this note) |
|---|---|---|
| mode removed | steady state, $\mu = 1$ | bit flip, $\mu = e^{-\Gamma T}$ |
| vector used | left eigenvector $\mathbb 1$, exact | right eigenvector `x_ritz`, numerical |
| projector | oblique (spectral), `project_traceless` | orthogonal (Schur), `project_bf` |
| subspace invariant under $\Phi$ | yes | no: iterate $P\Phi P$ |
| correction afterwards | none | $c = \langle q, \Phi^n y \rangle / (1 - \mu^n)$, zero if parity-symmetric |

## 9. First cluster validation (2026-11-03)

`notebooks/solvers/steady_state_deflation.ipynb`, `results/steady_state_deflation.pkl`. The
pruned `interaction_split` basis and Dopri8 tier (`rtol_final = 1e-12`) of the small-cat front,
pool 43 x 24. Each cell is a rate task, then a steady-state task from its `x_ritz`.

| cell | rate (front) | `1 - mu_bf` | `c` | periods, deflated / rate | vs raw-map reference (Fock `rho`) |
|---|---|---|---|---|---|
| (2, 0.7), k = 196 | 1.1757895e-2 (same) | 2.9e-3 | -5.2e-2 | 162 / 199 | 1.7e-9 |
| (3, 0.5), k = 212 | 1.6268416e-3 (same) | 4.0e-4 | -4.2e-5 | 161 / 200 | 3.6e-9 |
| (3, 0.5) `parity_protected`, k = 168 | 4.597e-4 | 1.1e-4 | 1.7e-11 | 201 / 238 | — |
| (2, 0.7) widened staircase, k = 282 | 8.349e-3 | 2.1e-3 | +0.43 | 238 / 310 | — |

* The rates reproduce the front to every printed digit after the solver refactor of §5.
* `q` keeps unit norm in the rebuilt basis to 1e-10, and its one-period residual equals the
  rate run's `res_rel_1` (2.7e-10 to 1.3e-9).
* The deflated steady state matches the raw-map reference to a few 1e-9 in the Fock basis. The
  fixed-point residuals of the raw map (6e-10 to 1.5e-9 on one period, 2e-9 to 7e-9 on 50) are the
  same for both, so they are the integrator's floor, not the method's.
* `parity_protected`: `c` = 1.7e-11, at the noise of its signal (1e-13), and `<a>` = 2e-16, as §3
  predicts. The full ATS at the same cell has `<a>` = 0.075.
* `c` from one period agrees with the 50-period value to 5e-8 at (2, 0.7) and to 2e-3 at (3, 0.5),
  where the signal is 1e4 times smaller.
* Cost: the deflated solve takes about one rate run (161 to 238 periods, 35 to 60 s per task).

**Basis check.** In the next widened staircase, `rho_ss` moves by 1.3e-7 (Fock), `<n_a>` by 6e-8
and `<a>` by 1e-7, so the steady state is converged in the accepted staircase. `c` is not
comparable between the two runs: the rate run in the widened basis locked onto another mode, so
`q` is a different vector. The steady state does not depend on which exact eigenvector is
deflated.

**That other mode is a truncation trap.** The widened staircase gives a rate of 8.349e-3, against
1.1757895e-2 in the front's staircase, while the front's mode is still there in the widened basis
(the next Ritz value of the deflated solve, 2.911e-3 per period). Three rate runs at the same tier
settle which is right: Fock 30 x 15 gives 1.1757895e-2 (-1.4e-8 from the front), Fock 40 x 20 the
same (-9.5e-9), and the staircase widened twice the same (-1.2e-8, k = 368). A Fock box is closed
under `a` and `b` (they only lower photon numbers), so it cannot trap. The pruned basis can: its
jumps are restricted to the kept eigenvectors, so the part of `b |psi>` that leaves the kept set is
dropped, and a superposition whose decay targets were not kept looks long-lived. The 8.35e-3 mode
sits mostly (0.46 + 0.32 of its weight) on two such directions of the widened basis, with about 9
to 10 buffer photons. The restricted jumps empty them at 0.03 and 0.15 /ns; the full jumps would
empty them at about 30 /ns. Such directions are found by comparing, on the kept span, the
restricted decay operator `sum_j kappa_j L_K^dag L_K` (with `L_K = V^dag L V`) with the full one
`V^dag (sum_j kappa_j L^dag L) V`. The front staircase has 3 directions below 0.05 /ns that would
decay faster than 1 /ns in full, the widened one 1, the twice-widened one 5. They become the
slowest mode only when the dynamics feeds them faster than the bit flip. This check costs seconds on
a CPU and needs no propagation, so it could run before every pruned run. It may also be behind the
"basis noise" between successive staircases at large `alpha_sq` (not checked).

## 10. The Ritz-vector grid (2026-11-03)

`notebooks/sweeps/steady_state_grid.ipynb`, `results/steady_state_grid.pkl`. The 20 cells of
`ritz_vectors_grid.ipynb` (`alpha_sq` 4 to 10, `eps_p` 0.1 to 1.1) less its four slowest, with its
staircases, pools and loose tier (Dopri8, `rtol_final = 1e-10`). That run kept only memory
operators, so each cell ran a rate task (`want_x_ritz`) and then the steady state. 32 GPU tasks,
23 min wall clock, at most 16 GPUs. A second pass ran the four slow cells (8 tasks, 60 min deadline,
4 GPUs): (4, 1.1), (6, 0.9) and (10, 0.5) finished; (10, 0.7) had its rate (1.5435e-6, accepted
1.5438e-6) but its steady state was cancelled by the deadline after about 38 min, during its final
fixed-point check. Its entry is `{"error": "deadline"}`, so re-executing the notebook resubmits that
cell (a rate run and a steady state, about 60 min on one GPU).

* Second pass: (4, 1.1) and (6, 0.9) converged in 130 and 100 periods with `c` resolved
  (+1.77e-3 +- 9e-7 and -1.77e-3 +- 9e-6); (10, 0.5) in 128 periods, `c` = 0.14 +- 0.13, not
  resolved. Trap weights at most 6e-15, fixed-point residuals at most 6e-8. The counts and ranges
  in the next bullets are those of the first 16 cells.

* All 16 deflated solves converged, in 98 to 509 periods (0.7 to 1x the rate run).
* **Traps.** Every basis has some (0 to 39), but the weight of `q` and of `rho_ss` on them is at
  most 2e-10 in every cell. No cell's bit-flip mode or steady state is a truncation artefact.
* The states are Hermitian, of trace one and positive to 4e-9. The fixed-point residuals of the
  raw map (1.5e-9 to 1.9e-8 on one period, 9e-9 to 5e-8 on 50) are the integrator floor of this tier.
* **`c` is resolved only where the bit flip is fast enough.** The error on `c` is bounded by the
  50-period fixed-point residual over `1 - mu^50` (`c_err_bound`, now returned by the pipeline). It
  is below `0.1 |c|` at (4, 0.5), (4, 0.7), (4, 0.9), (6, 0.7) and (6, 1.1) (and, in the second
  pass, (4, 1.1) and (6, 0.9)), i.e. where
  `1 - mu^50 >~ 1e-3`; marginal at (6, 0.5); larger than `|c|` everywhere else, up to 0.9 at
  (10, 0.3). There the state's component along the bit-flip mode (the well imbalance) is
  undetermined at this tier; `y` is not affected. At (8, 0.1), (10, 0.1) and (10, 0.3) the rate itself
  is below the loose tier's floor (negative or off by x2.6).
* What would resolve `c` at slow cells: a tighter tier (the noise scales with `rtol_final`), a
  longer `n_c` (the signal grows like `n`, up to `1 - mu^n ~ 1`), or the left eigenvector of §8,
  which needs no division by `1 - mu`.
* Observables: `<a^2>` sits near `-alpha_sq` (the cat on the imaginary axis), `<n_a>` above it by
  0.2 to 3 as `eps_p` grows; `|<a>|` grows with `eps_p` at every `alpha_sq` (0.02 to 0.17 at 4,
  0.03 to 0.26 at 8, 0.41 at (6, 1.1)) as the full ATS breaks the `a -> -a` symmetry. Caveat: `<a>`
  depends on `c`: the bit-flip mode carries the well imbalance, `q ~ (|alpha><alpha| -
  |-alpha><-alpha|) / sqrt(2)`, so `c` moves `<a>` by about `sqrt(2) |alpha| c`. Where `c` is not
  resolved and not small, `<a>` is not determined either: 0.16 of the 0.20 at (10, 0.3)
  (`c` = 0.035 +- 0.9) and 0.63 of the 0.72 at (10, 0.5) (`c` = 0.14 +- 0.13). At alpha_sq <= 8,
  `|c|` is at most 4.4e-3 and moves `|<a>|` by at most 0.02, so the trend holds there. The parity
  `<(-1)^n_a>` is below 6e-3.
* Wigner functions (`notebooks/sweeps/steady_state_wigner.ipynb`, local CPU, from the saved `rho_a`,
  `rho_b`), on a signed log scale `sign(W) log10(|W| / 1e-8)`, `1e-8` being the state's accuracy. The
  memory is two lobes at `+-i|alpha|`, tilted and skewed as `eps_p` grows ((6, 1.1) is strongly
  deformed). Between the lobes there are negative fringes: down to -2e-4 at alpha_sq = 4, deepening
  with `eps_p` (-2e-7 at 0.1, -2e-4 at 0.9 and 1.1) and fading with alpha_sq (-1e-5 at (6, 0.7),
  -5e-6 at (6, 0.9), -4e-7 at (8, 0.7), -9e-8 at (10, 0.5)). So the memory state is not a plain mixture of the two wells; it keeps
  a small coherence between them. `W(0) = (2/pi) <(-1)^n_a>` agrees with the pipeline's `parity_a` in
  every cell. The buffer is a single positive, slightly deformed lobe near the origin, with no
  negativity above the floor.
