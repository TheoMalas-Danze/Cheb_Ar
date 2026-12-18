# High-order RWA with Caviar

Documentation for `src/floquet_lindblad/models/ats_caviar.py`: the full-ATS
model of `models/ats.py` (detuned interaction-frame variant) handed to
[Caviar](https://gitlab.int.alice-bob.com/alice-bob/qpu/caviar), which returns
its static effective (rotating-wave) Hamiltonian at a chosen order. The goal
is to go beyond the second-order sympy RWA (`notebooks/sympy_rwa_ats.ipynb`),
whose `D_a = 0` prediction overestimates the bit-flip gain of the full model.

Caviar runs on CPU. The module is **not** imported by `floquet_lindblad.models`,
so cluster workers do not need it: compute coefficients client-side and ship
the numbers. Caviar lives on the internal GitLab package index (the workspace
`pixi.toml` pins it there).

## API

- `build_caviar_hamiltonian(*, alpha_sq, w_d=2*W_A, shift_a=0, shift_b=0, ...,
  epsilon_p=0.1, nonlinearity="full")` → `(caviar.Hamiltonian, params)`.
  Same parameters as `build_ats_hamiltonian_interaction_detuned`.
- `effective_hamiltonian(*, expansion, rwa_order, time_limit=None,
  maximum_product_size=1e9, **model_kwargs)` → `(terms, params)`.
  `terms[(m, n, p, q)]` is the coefficient (rad/ns, complex) of
  `a†^m a^n b†^p b^q`; Hermitian pairs are both present.
- `compensating_shift_a(*, expansion, rwa_order, steps=3, **model_kwargs)` — the
  `shift_a` (units of the second-order `D_a`) at which the effective `a†a`
  coefficient vanishes: 0.9537 at `eps_p = 0.1`, against 1 for the sympy model.
  `steps` RWA runs (fixed-slope Newton); 2 leave ~3e-6 rad/ns of `a†a` at
  `eps_p = 1.3`.
- `dressed_operators(...)` → `(terms, dressed, params)`: also the dressed
  annihilation operators `e^{-iS} a e^{iS}`, `e^{-iS} b e^{iS}`, split by
  harmonic `h` of `w_d / 2` (`dressed["b"][-2]` holds `b` itself).
- `effective_lindbladian(*, expansion, rwa_order, dissipators="dressed",
  dressing_order=None, min_rate=1e-8, name=..., **model_kwargs)` → a
  `PolynomialLindbladian` (below), ready for `solve_point_ks(hamiltonian=...)`.
- `NAMED_TERMS` — the exponents of the sympy notebook's terms by name;
  `term_label(key)` — a readable label.

## Dissipators

The full model applies flat `D[sqrt(kappa_1) a]`, `D[sqrt(kappa_b) b]` to the
bare operators. In the RWA frame they act on the dressed operators, which have
components at several harmonics; harmonics differ by `w_a >> kappa_b`, so in
the secular approximation each harmonic `h` is its own jump operator
`sqrt(kappa) L_h` (`dissipators="dressed"`). `dissipators="bare"` keeps the
sympy notebooks' `sqrt(kappa_1) a`, `sqrt(kappa_b) b`.

- Caviar's generators `S^(n)` are Hermitian and dimensionless, and an operator
  is dressed as `e^{-iS} O e^{iS}`. Caviar does not document this; the test
  fixes it against `caviar.rwa_with_rotating_operators`, which only returns
  dressed `a + a†`, `b + b†` (so `b` alone cannot be read from it).
- `dressing_order` defaults to `rwa_order - 1`: a dissipator term is
  `kappa_b / w_a ~ 2e-2` smaller than the Hamiltonian term of the same order.
- Components are dropped when only a constant (`D[c] = 0`) or when their
  largest term sized on the cat, `kappa |c|² alpha_sq^(m+n)`, is below
  `min_rate`. Any jump flips the cat only by tunnelling (`~ e^{-2 alpha_sq}`), and
  each one costs a GPU matrix product per step; at expansion 7 / order 5 about
  ten jumps are kept.
- What acts on the cat while the buffer is empty is the part of each
  component **without a buffer annihilator** (`q = 0`): pure-`a` terms, but
  also terms that create a buffer photon. Largest such term per channel,
  `kappa |c|²` (independent of `alpha_sq` except where fed by the drive):
  `b@+1` `a b†` 3.6e-6, `b@+0` `a†a` 2.3e-6, `b@+3` `a†b†` 1.3e-6, `b@+4`
  `b†²` 7.7e-7, `b@+2` `a†²` 1.5e-7; the loss-like `b@-1` `a` (1.8e-8) and
  `b@-3` `a` (≤ 1e-8) are negligible against `kappa_1 = 1.4e-4`.
- These weak channels carry the full-ATS bit-flip floor at the `D_a`-compensated
  point, because they are far less suppressed with cat size than `kappa_1`.
  Shares at `alpha_sq` 3 → 6 (`RWA/notebooks/caviar_channel_shares.ipynb`):
  `b@+0` 0.40 → 0.30, `b@+1` 0.18 → 0.24, `b@+2` 0.07 → 0.08, the rest
  (`b@+3`, `b@+4`, `b@-4`, `a@+0` together) 0.30 → 0.37, core 0.05 → 0.01;
  `b@-1`, `b@-3` 0. The shares add up to 1 within 0.3 %.
- "Rest" split (`RWA/notebooks/sweep_alpha_RWA_caviar_minimal.ipynb`): `b@+3`
  0.24 → 0.30, `b@+4` 0.06 → 0.075; `a@+0` and `b@-4` are negligible.
- **Minimal model.** Same notebook:
  `H = eps_d/2 (b + b†) + g (a² b† + h.c.)`, with Caviar's renormalized `g`
  and drive, plus `sqrt(kappa_1) a`, `sqrt(kappa_b) b` and single-monomial
  channels `sqrt(gamma) L` with `gamma = kappa_b |c|²`. Against the full ATS at
  `shift_a*`, over `alpha_sq` 2 → 6:
  - `a†a`, `a b†` only: 0.73 → 0.64;
  - all five (`+ a†b†`, `b†²`, `a†²`): 1.03 → 1.31.

  Adding Kerr, `chi`, `K_b`, `eps_2`, `D_b` changes the five-channel model by
  ≤ 6 %. Its growing excess matches the one from removing the high-order
  Hamiltonian terms from the full Caviar model (`caviar_opt_sympy_terms`,
  1.02 → 1.30).
- With these dissipators, the model matches the full ATS's `rate_ritz` to
  0.2 % at `alpha_sq` 2-6 and `shift_a` 0, 1 and the compensated point
  (`RWA/notebooks/sweep_alpha_RWA_caviar*.ipynb`). The full model's
  `rate_bf` from those sweeps is biased by its short final block; see
  `docs/krylov_schur.md` §5.

## `models/polynomial.py`

Caviar-free, so it runs on workers. `polynomial_matrix(terms, n_a, n_b)` builds
`sum c a†^m a^n b†^p b^q` from the truncated ladder matrices (the RWA notebooks'
convention); `PolynomialLindbladian(terms, jumps, params, T_block, name)` is a
frozen, picklable builder with the pipeline's keyword signature, returning a
time-independent `Lindbladian` in the Fock basis (`V = None`). It checks the
pipeline's `alpha_sq`, `epsilon_p`, `kappa_b` against its own `params`.
`T_block` is one drive period, `2 pi / (w_d / 2)`, as in the RWA notebooks.

## Sweep notebook

`RWA/notebooks/sweep_alpha_RWA_caviar.ipynb`: the Caviar model at `eps_p = 0.1`,
`alpha_sq = 2..6`, through `solve_point_ks_safe` on the full model's
truncations, compared with the detuned full-model sweeps
(`results/sweep_w_a_detuned_alpha*.json`). Models are built client-side and
cached in `results/caviar_models_eps_p0.1.pkl`.

## Mapping onto Caviar

| Model | Caviar |
|---|---|
| frame `a` at `w_d/2`, `b` at `w_d` | `add_mode(a, f)`, `add_mode(b, 2 f)`, `f = round(w_d/2 · 1e9/2π)` Hz |
| `-E' sin(X)`, `E' = 2 E_J sin(eps_p)` | `Junction(E', offset=-π/2, drop_low_order=False)` |
| `+E' X` (the `- X` of `_nonlinear_op`) | explicit `a†`, `b†` monomials + h.c. |
| `eps_d cos(w_d t)(b + b†)` | `b†` at `∓w_d`, both halves, + h.c. |
| bare detunings `-shift_a D_a`, `-shift_b D_b` | static `a†a`, `b†b` monomials |
| cutoff | `Order(expansion, rwa_order)` — every resonance is exact, nothing is near-resonant |

`nonlinearity="cubic"` replaces the junction by the **plain** cubic
`E' X³ / 6` (a `TaylorPotential`): that is the sympy notebook's model, and at
RWA order 2 it reproduces all its coefficients to 2e-11 (the Hz rounding of
`w_d/2`). The sympy derivation used plain, not normal-ordered, `X³`: the
normal-ordered one gives the same Kerr, `chi`, `eps_2` and `g` but a third of
`D_a`.

Conventions worth knowing:

- Caviar's junction `expansion` counts **normal-ordered** operators of the
  resummed cosine, so `g` carries `exp(-(phi_a² + phi_b²)/2)` (≈ 0.974) from
  expansion 3 on.
- Caviar units are Hz with integer mode frequencies; the module converts.
- The default `time_limit` of `caviar.rwa` is 1 s; here it defaults to none.
- Spurious even junction terms at ~1e-16 rad/ns come from `cos(-π/2) ≠ 0` in
  floating point.

## Tests

`tests/test_ats_caviar.py` (CPU, under a minute): sympy reproduction, junction
mapping at order 1, detuning convention, Hermiticity, the dressing convention
against Caviar's own dressed operators, and `polynomial_matrix` against the
RWA notebooks' Hamiltonian.

    PYTHONPATH=src JAX_PLATFORMS=cpu python tests/test_ats_caviar.py
