# Krylov–Schur on a quasi-periodic Lindbladian: the FM-driven Kerr resonator

Code: `src/floquet_lindblad/models/fm_kerr.py` (model, dense reference), `src/floquet_lindblad/pipeline/fm_kerr.py` (GPU tasks), `tests/test_fm_kerr_cpu.py` (CPU checks), `notebooks/solvers/fm_kerr_quasi_periodic.ipynb` (showcase run).
It adapts a guide first written for `ChebAr` to `KrylovSchurLindblad`.

## 1. Model

Single mode, Fock truncation $n_\text{max}$, single-sideband FM drive:

$$
\hat H(t)=\omega_a\hat n+K\hat n(\hat n-1)+\varepsilon\big(\hat a^\dagger e^{-i\theta(t)}+\text{H.c.}\big),\qquad
\theta(t)=\omega_0t+\frac{A}{\omega_m}\sin\omega_mt,\qquad \hat L=\sqrt\kappa\,\hat a .
$$

With $\omega_0/\omega_m$ irrational the lab-frame generator has the frequencies $\omega_0+k\omega_m$ and no period.

## 2. Frame and map

$\hat U(t)=e^{-i\phi(t)\hat n}$, $\rho_I=\hat U^\dagger\rho\hat U$, $\Delta=\omega_a-\omega_0$, period $T=2\pi/\omega_m$:

| frame | $\phi(t)$ | $\hat H_I(t)$ |
|---|---|---|
| `"a"` | $\theta(t)$ | $(\Delta-A\cos\omega_mt)\hat n+K\hat n(\hat n-1)+\varepsilon(\hat a+\hat a^\dagger)$ |
| `"b"` | $\omega_0t$ | $\Delta\hat n+K\hat n(\hat n-1)+\varepsilon(\hat a^\dagger e^{-i\frac{A}{\omega_m}\sin\omega_mt}+\text{H.c.})$ |

The jump operator is unchanged, and the two frames coincide at $t=NT$, so their one-period maps are identical.
$\mathcal F_\text{lab}(NT,0)=\mathcal S(NT)\circ\mathcal F_I(T,0)^N$ with $\mathcal S(NT)=e^{-i\omega_0NT\hat n}\cdot e^{+i\omega_0NT\hat n}$ unitary, so the solver iterates the **uncorrected** $\mathcal F_I(T,0)$: `output_phase=None`.
This is the reverse of the ATS dressing frames, where the per-block phase is mandatory.
$|\mu_j|$ are physical, $\Gamma_j=-\ln|\mu_j|/T$; $\arg\mu_j$ and the eigenmatrices are frame dependent.

The frame is unitary and Fock diagonal, so $\mathcal F_I$ is CPTP, the trace projection and the Hermitized seed carry over, and it commutes with the truncation.

## 3. Parameters of the showcase

All $/2\pi$: $\omega_a=5$ GHz, $K=50$ MHz, $\varepsilon=100$ MHz, $\omega_0=4.9$ GHz, $A=1$ GHz, $\omega_m=\pi/30$ GHz $\approx104.7$ MHz ($T\approx9.55$ ns), $\kappa=5$ MHz.
Two values were changed from the first proposal, after a dense check:

- $\omega_m/2\pi=0.1$ GHz gave $\omega_0/\omega_m=49$: commensurate, the lab frame was already periodic and $\mathcal S(NT)=1$. Now $\omega_0/\omega_m=147/\pi$.
- $\kappa/2\pi=50$ MHz ($\kappa T=\pi$) left the resonator nearly linear: the instantaneous detuning $\Delta(t)\in[-0.9,1.1]$ GHz crosses resonance in about $\kappa/(A\omega_m)\approx0.08$ ns, $\langle n\rangle\le0.5$, gap $0.52\kappa$, $|\mu_1|=0.2$ per period.
  At 5 MHz ($\omega_m/2\pi=0.1$ GHz): $\langle n\rangle\approx3$, gap $0.38\kappa$, $|\mu_1|=0.886$ (real), next a complex pair at $|\mu|=0.63$; converged in $n_\text{max}$ at 20 (identical at 26).

With both changes ($n_\text{max}=20$, converged: $|\mu|$ moves by $10^{-11}$ at 24): the slowest mode is a **complex pair**, $\mu=-0.066\pm0.550i$, $|\mu|=0.553$, $\Gamma=1.97\kappa$; next a pair at $|\mu|=0.544$ ($\arg\mu=\pm0.045$); stroboscopic $\langle n\rangle=4.2$.
The change of $\omega_m$ is not innocent: at $\omega_m/2\pi=0.1$ GHz, $\Delta=\omega_m$ and $2K=\omega_m$, so every Kerr transition $\Delta+2Kn=(n+1)\omega_m$ sits on a drive sideband. The slow real mode found there ($0.38\kappa$) plausibly comes from that resonant comb (not checked).
Keeping it with an irrational $\omega_0/\omega_m$ means shifting $\omega_a$ and $\omega_0$ together, e.g. both by $0.1(\sqrt2-1)$ GHz ($\omega_0/\omega_m=48+\sqrt2$): the frame-(a) map is then unchanged.

## 4. What changes in the solver

Nothing in `KrylovSchurLindblad`. The pipeline differs from `solve_point_ks`:

- `target="LM"` (largest modulus) instead of `"LR"`. The slowest mode can be a complex pair, and its argument is arbitrary. Example: at $A=0$, $n_\text{max}=7$, the slowest mode is $\mu=-0.70\pm0.47i$ while `"LR"` returns the faster real $0.766$ (`tests/test_fm_kerr_cpu.py`).
- `hermitize_ritz=False`: the eigenvector of a complex $\mu$ is not Hermitian (its adjoint belongs to $\mu^*$).
- Rates from $|\mu|$; no long-block or floor logic, since the per-period gap (~0.1) is far above the integrator tolerance.
- The thick restart already keeps conjugate pairs together, and there is no Chebyshev ellipse, so the `ChebAr` issues (real-axis ellipse, `argmax(real)` in the filter set-up) do not arise.
- One integrator tolerance by default. The kept block of a Krylov–Schur decomposition is never recomputed, so the loop tolerance stays in the Ritz value after polishing at a tighter one. CPU test: an error of $3\times10^{-8}$ at `rtol_loop = 1e-8`, unchanged with `rtol_final` = `1e-10` or `1e-12`, while the one-block Rayleigh quotient at the final tolerance is accurate to $10^{-10}$.
  The same effect applies in principle to the two-phase `solve_point_ks`; it has not been quantified there.

## 5. Validation

| check | where | expected |
|---|---|---|
| dense $\mathcal F_I(T)$ (4th-order commutator-free Magnus) | client, `fk.dense_propagator` | Ritz value and vector; Magnus agrees with scipy `DOP853` to $4\times10^{-10}$ at $n_\text{max}=20$ |
| frame (b) vs (a) | GPU | same $\mu$ and eigenvector |
| block $2T$ | GPU | $\mu^2$, same $\Gamma$ |
| $n_\text{max}+20\,\%$ | GPU + dense | same $\Gamma$ |
| $A=0$ | GPU vs `static_liouvillian` | $e^{\lambda T}$ |
| lab frame | GPU, `lab_frame_check_fm_kerr` | $\rho_\text{lab}(t)=U\rho_IU^\dagger$ at all saved $t$; without $U$, $O(1)$ at $t=NT$ |

## 6. Limitations

- Only the moduli are physical; phases and eigenmatrices must be mapped back with $\mathcal S$.
- The construction needs the drive to enter as a single phase $e^{-i\theta(t)}$ on $\hat a^\dagger$. A real drive $\varepsilon\cos\theta(t)(\hat a+\hat a^\dagger)$ brings back $e^{-2i\theta(t)}$, at frequencies $2\omega_0+k\omega_m$, and quasi-periodicity with it.
- $n_\text{max}^2=400$: dense diagonalization is cheaper here. This is a demonstration of the method and its checks.
