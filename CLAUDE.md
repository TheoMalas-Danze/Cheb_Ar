# CLAUDE.md

Guidance for Claude Code when working in this repository. Keep this file
short — deep dives belong in `docs/`.

## What this repo is

Simulation code for a driven, dissipative full-ATS (Asymmetrically Threaded
SQUID) system: two coupled bosonic modes, Floquet driving, Lindblad
dissipation. The main physics question is the **bit-flip rate** of the
system, extracted as the leading eigenvalue of the one-period propagator of
the master equation. The **main solver is the thick-restarted Arnoldi
`KrylovSchurLindblad`** (`docs/krylov_schur.md`), run per point through
`floquet_lindblad.pipeline.solve_point_ks`. The Chebyshev-filtered `ChebAr`
and the plain `ArnoldiLindblad` are kept as secondary methods and
cross-checks. `alpha_sq` is the cat size `|alpha|^2` (fixed 2026-09; older
results and reports use twice that, see `docs/models_ats.md` §2).

This repo is a merge of an older codebase and a newer one; some duplication,
inconsistent conventions, and dead code are expected until cleanup is done.

## Hard constraints

- **The code requires a GPU.** It's built on `jax` (double precision,
  `jax_enable_x64`) and `dynamiqs`'s `mesolve`, and several entry points
  explicitly `raise RuntimeError` if no JAX GPU device is visible
  (`require_gpu=True` is the default in `ChebAr`). **Do not try to run,
  execute, or "verify" this code locally** — there is no CPU fallback that
  finishes in reasonable time. Static review (reading, refactoring, tracing
  imports) is the only mode available outside the cluster.
- Because nothing can be executed here, **prefer small, isolated, easily
  diffable commits** over large rewrites, so correctness can be checked by
  inspection and, eventually, by the user re-running on the cluster.
- Do not remove or "simplify" numerical tolerances, filtering margins, or the
  physical constants in the Hamiltonian builders without flagging it — these
  encode real experimental parameters (Josephson energies, phases, drive
  strengths), not arbitrary defaults.

## Repo layout

```
src/floquet_lindblad/
  solvers/      # model-agnostic numerics: cheb_ar.py (ChebAr), arnoldi_no_cheb.py
                #   (ArnoldiLindblad), krylov_schur.py (KrylovSchurLindblad)
  models/       # physical model builders: ats.py (3 frame variants + constants),
                #   ats_caviar.py (high-order RWA via Caviar, CPU, not imported by models/),
                #   polynomial.py (static Lindbladian from coefficients, for RWA models),
                #   two_well.py (memory in the two-well basis of (a†²-β*²)(a²-β²), and the joint
                #   memory-buffer basis of G†G, docs/two_well.md)
  pipeline/     # one sweep point end to end, per solver (imported by cluster workers):
                #   krylov_schur.py (main), cheb_ar.py
  io.py         # JSON (de)serialization helpers for sweep results
scripts/        # sweep/entry-point scripts (CLI-driven, no hardcoded paths)
  cluster/      # job submission + cluster probes/smoke tests (smoke_gpu, probe_*, smoke_sweeps)
notebooks/      # GPU notebooks, run on the cluster (not imported by src/ or scripts/)
  sweeps/       #   parameter sweeps (Krylov-Schur); legacy_cheb_ar/ holds the ChebAr ones
  benchmarks/   #   solver/filter comparisons, written up in reports/
  solvers/      #   single-point runs of each solver
tests/          # tests runnable off the cluster (test_krylov_schur_cpu.py, test_ats_caviar.py)
docs/           # reference docs per module/subsystem
reports/        # benchmark write-ups
results/        # untracked: local simulation outputs
Archive/        # untracked: pre-merge code kept locally, just in case
```

Installable package: `pip install -e .` (that's what requirements.txt does).

## Known issues to watch for while cleaning up

- **Hardcoded absolute paths** (e.g. `sys.path.insert(0, "/home/...")`,
  cluster output paths) were removed in the merge cleanup — flag any new
  ones you find; use CLI arguments instead.
- **Physics constants** have their single source of truth in
  `src/floquet_lindblad/models/ats.py` (module constants + builder defaults) —
  don't introduce copies in scripts or notebooks.
- **Docstrings can lag the actual module layout** 
- GPU-guard `RuntimeError`s (`require_gpu=True`, explicit `jax.devices()`
  checks) are intentional safety checks, not leftover debug code — keep them
  unless the user asks to relax them.

## Conventions

- Double precision throughout (`jax_enable_x64`); don't introduce
  `float32`/`complex64` paths without an explicit reason.
- Solvers are kept model-agnostic (operate on `(Ham, jump_ops)` +
  dimensions); model-specific physics stays in `models/`, not in solver code.
- JIT boundaries matter for performance on GPU — don't casually wrap/unwrap
  `@jax.jit` functions during refactors without checking what's static vs
  traced (`static_argnames` usage in this codebase is deliberate).

## Where to look for more detail

- `docs/krylov_schur.md` — the main solver, `KrylovSchurLindblad` (iterates
  on the one-period propagator, restarts keeping the slow cluster, stops on
  the residual); its CPU test `tests/test_krylov_schur_cpu.py` is the one
  piece of solver numerics that can be run off the cluster.
- `docs/sweeps.md` — the per-solver pipelines, the sweep scripts
  (`--solver`) and the sweep notebooks.
- `docs/cheb_ar.md` — the secondary `ChebAr` solver (algorithm, method
  table).
- `docs/arnoldi_no_cheb.md` — the unfiltered `ArnoldiLindblad` solver, the
  reference check on `ChebAr`'s filtered result.
- `docs/models_ats.md` — the three frame variants of the ATS builder in
  `src/floquet_lindblad/models/ats.py` and the default experimental constants
  (single source of truth).
- `docs/ats_caviar.md` — the Caviar high-order RWA of the ATS model
  (`models/ats_caviar.py`), its mapping and conventions.
- `docs/fm_kerr.md` — single-mode FM-driven Kerr resonator: Krylov-Schur on a
  quasi-periodic Lindbladian via a frame that makes it periodic (`models/fm_kerr.py`,
  `pipeline/fm_kerr.py`, CPU test `tests/test_fm_kerr_cpu.py`).
- `docs/io.md` — the JSON (de)serialization helpers in `src/floquet_lindblad/io.py`
  and their round-trip caveats.
