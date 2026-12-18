# ATS model builders

Documentation for `src/floquet_lindblad/models/ats.py`: the driven, dissipative
full-ATS (Asymmetrically Threaded SQUID) system — storage mode `a` (dim
`n_a`) coupled to a lossy buffer mode `b` (dim `n_b`) — in three frames.
The module is the **single source of truth** for the default experimental
parameters; scripts and notebooks must import them, never redefine them.
Importing the module enables `jax_enable_x64` and
`dq.set_precision("double")`.

## 1. Default experimental constants

| Constant | Value | Meaning |
|---|---|---|
| `W_A` | `25.338776456203686` | storage-mode frequency `w_a` (`w_b = 2*w_a`) |
| `KAPPA_B` | `5 / 10.4` | buffer single-photon loss rate |
| `E_J` | `37 * 2*pi` | Josephson energy |
| `PHI_A` | `0.11` | zero-point phase fluctuation, storage mode |
| `PHI_B` | `0.204` | zero-point phase fluctuation, buffer mode |

These encode real experimental parameters — don't change them (or the derived
formulas below) without flagging it.

## 2. Derived quantities (`_derived_params`)

Shared by all three builders; returned as the `params` bookkeeping dict stored
alongside every sweep result:

- `g = sin(epsilon_p) * E_J * phi_a**2 * phi_b` (two-photon coupling: the
  `a†² b` coefficient of the Josephson term's cubic order)
- `g2 = J_1(epsilon_p) * E_J * phi_a**2 * phi_b` (`scipy.special.jv`; kept
  for reference only, it enters no Hamiltonian)
- `kappa_2 = 4*g**2 / kappa_b` (engineered two-photon dissipation)
- `kappa_1 = 0.005 * kappa_2` (single-photon loss)
- `epsilon_d = 2 * alpha_sq * g` (drive amplitude fixing the cat size)

**`alpha_sq` is the cat size `|alpha|^2`.** The drive `epsilon_d cos(w_b t)
(b + b†)` is `epsilon_d / 2` after the RWA, and adiabatic elimination of the
buffer gives `|alpha|^2 = (epsilon_d / 2) / g = alpha_sq` — at leading order:
the full `sinm`, Kerr and Stark shifts renormalise it by a few percent, and the
measured `<a†a>` of the Ritz state is the ground truth. With `kappa_b ∝
sin(eps_p)` (the `eps_p` sweeps), `epsilon_d / kappa_b` is then exactly
constant along the sweep.

Until 2026-09 this read `epsilon_d = 2 * alpha_sq * g2`, which gives `|alpha|^2
= alpha_sq * J_1(eps_p) / sin(eps_p)`, i.e. `alpha_sq / 2` (0.500 at `eps_p =
0.1`, 0.528 at 1.1). Every `alpha_sq` value in the repo was halved with the
fix, so runs keep their physical point; older result files and the reports
in `reports/` use the old numbers. In any result file, `params["epsilon_d"] /
(2 * params["g"])` is the true cat size, whichever convention wrote it.
- `T_drive = 2*pi / w_a`, `T_block = n_periods * T_drive` (Floquet block)

## 3. The three frame variants

All three return the jump operators `[sqrt(kappa_1) a, sqrt(kappa_b) b]`
(time-dependent in the interaction frame) and `(T_block, params)`. The
non-linear Josephson term is `dq.sinm(phi_a_tot + phi_b_tot) - phi_a_tot -
phi_b_tot`, weighted by `-2 * E_J * sin(epsilon_p)`.

| Builder | Frame | Hamiltonian | Notes |
|---|---|---|---|
| `build_ats_hamiltonian` | lab | `H_0 = w_a a†a + w_b b†b`, drive `epsilon_d cos(w_b t) (b + b†)`, non-linear term | returns `(Ham, jump_ops, T_block, params)` |
| `build_ats_hamiltonian_rotating` | rotating | modulated `a`/`b` at `w_a`/`w_b` inside the non-linear term, static drive `epsilon_d (b + b†) / 2`, no `H_0` | previously `build_ats_hamiltonian_r`; used by `exact_diagonalization.py` |
| `build_ats_hamiltonian_interaction` | interaction frame of the *static* Hamiltonian | drive only (see below) | pairs with `ChebAr`'s `jump_ops_LdL` + `output_phase`; used by both sweep scripts |

Default-argument quirks, preserved as found in the pre-merge code:
`epsilon_p` defaults to `0.3` in the rotating variant but `0.1` in the other
two; `n_a` defaults to `25` in the interaction variant but `20` in the other
two. Sweep scripts pass these explicitly, so the defaults only matter for
interactive use.

### Interaction-frame construction

The static Hamiltonian `H_s = H_0 - 2 E_J sin(epsilon_p) * non_linear_op` is
numerically symmetrized and diagonalized once (`numpy.linalg.eigh`), giving
`H_s = V diag(lam) V†`. Everything downstream lives in that eigenbasis:

- `a_bar = V† a V` (and `b_bar`) are built once; the time dependence is a
  pure phase, `a_tilde(t) = a_bar * exp(1j * Delta * t)` with
  `Delta = lam[:, None] - lam[None, :]`, wrapped in `dq.timecallable`.
- `H_I(t) = epsilon_d * cos(w_b t) * (b_tilde(t) + b_tilde(t)†)` — the drive
  is the only Hamiltonian left.
- `jump_ops_LdL_I = [kappa_1 * (a†a)~(t), kappa_b * (b†b)~(t)]` are the
  precomputed `L†L` operators; passing them as `jump_ops_LdL` to `ChebAr`
  switches the propagator to `dq.mesolve_fast` (pinned dynamiqs fork).
- `output_phase = exp(-1j * lam * T_block)` undoes the frame rotation after
  each block (pass as `output_phase` to `ChebAr`).
- `V` is returned so states can be moved between eigenbases (below).

Returns `(H_I, jump_ops_I, jump_ops_LdL_I, output_phase, V, T_block, params)`.

### Interaction-frame variants

The construction above is one private function, `_interaction_frame_ops`;
the interaction-frame builders differ only in the frequencies and the
nonlinearity they pass to it (`params["parity_protected"]` records which):

| Builder | Bare `w_a` / `w_b` | Drive | Nonlinearity | Registry key |
|---|---|---|---|---|
| `build_ats_hamiltonian_interaction` | `w_a` / `2 w_a` | `w_b` | `sin(phi_a + phi_b)` (`parity_protected=False`) | `interaction` |
| `build_ats_parity_protected_hamiltonian_interaction` | `w_a` / `2 w_a` | `w_b` | `cos(phi_a) sin(phi_b)` | `parity_protected` |
| `build_ats_cos_sin_4ej_hamiltonian_interaction` (`_split`: `integrate_resonant=True`) | `w_a` / `2 w_a` | `w_b` | `cos(phi_a) sin(phi_b)` with prefactor `4 E_J` instead of `2 E_J` | `cos_sin_4ej`, `cos_sin_4ej_split` |
| `build_ats_hamiltonian_interaction_detuned` | `w_d/2 - shift_a D_a` / `w_d - shift_b D_b + delta_b` | `w_d` | `sin(phi_a + phi_b)` | `detuned` |
| `build_ats_hamiltonian_interaction_compensated_shift` | `w_d/2 - D_a` / `w_d - D_b` (detuned at `1, 1`) | `w_d` | `sin(phi_a + phi_b)` | `compensated_shift` |

`cos_sin_4ej` is the parity-protected builder at Josephson energy `2 E_J`: since `cos(x) sin(y)` and
`sin(x + y)` share the `x^2 y` coefficient, its derived `g = 2 sin(eps_p) E_J phi_a^2 phi_b` is the true
two-photon coupling, and `epsilon_d`, `kappa_2`, `kappa_1` follow it (`alpha_sq` stays `|alpha|^2`);
`params["E_J"]` keeps the undoubled value, `params["ej_prefactor"] = 4.0` (numbers only in `params`: the
pipelines cast every value). CPU check against a
hand-written lab-frame Lindbladian: `tests/test_ats_cos_sin_cpu.py`. Sweep: `notebooks/sweeps/front_cos_sin_4ej.ipynb`.

`D_a`, `D_b` (`_rwa_shifts`) are the second-order RWA shifts of the
`sin(phi_a + phi_b)` nonlinearity (`notebooks/sympy_rwa_ats.ipynb`), so the
detuned builders do not take `parity_protected`. The detuned block is
`2*pi / (w_d/2)` whatever the shifts; at `shift_a = shift_b = 0` the detuned
builder is the plain one at `w_a = w_d / 2`. `delta_b` (default 0) detunes
the bare buffer further, e.g. to put it back on resonance with the drive at a
given cat size against the cat's cross-Kerr pull `a_c n`; with
`integrate_resonant` and `keep_staircase` (passed through) and
`shift_a = shift_b = delta_b = 0` it is `interaction_split`
(`notebooks/sweeps/buffer_detuning_ats.ipynb`).

## 4. `transform_vectorized_state(x_vec, V_from, V_to)`

Re-expresses a column-major (`order="F"`) vectorized operator written in
eigenbasis `V_from` into eigenbasis `V_to`, via the lab frame:
`rho_to = V_to† (V_from rho V_from†) V_to`. Used to warm-start a sweep point
from the previous point's Ritz vector when the static Hamiltonian — hence its
eigenbasis — changes along the sweep (an `eps_p` sweep). For an `alpha_sq`
sweep the basis is unchanged (`alpha_sq` only enters the drive), so the sweep
script reuses vectors as-is.
