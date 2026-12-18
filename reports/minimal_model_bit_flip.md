# What sets the bit-flip rate of the minimal memory model

2026-11-27. Follow-up to the eliminated memory-only Lindbladian (buffer adiabatically eliminated from
`H_eff = g(a²b† + h.c.) + ε_d/2 (b + b†) − χM²`), compared with the full Floquet ATS bit-flip grid.
All rates are in 1/ns. Parameters are those of the `ats_rate_vs_alpha_all` grid (`models/ats.py` constants,
κ_b/g = 8.39, κ₁ = 0.005 κ₂). Numbers quoted for ε_p = 0.9 (g/2π = 71.5 MHz) unless stated.

## Summary

- A one-mode model with **three terms** already has an optimal cat size, with no satellite:
  a two-photon pump whose rate is detuned by the cat, a memory Kerr, and single-photon loss κ₁.
  Its optimum is at |α|² = 6.5 / 5.0 / 4.5 for ε_p = 0.7 / 0.9 / 1.1,
  against 7.5 / 5.5 / 4.5 for the full eliminated model.
- Removing either the detuning or the Kerr removes the optimum. Each one alone gives a rate that falls
  monotonically with |α|².
- The bit flip is a noise-activated escape across a separatrix between the two cat basins. Its rate is roughly
  **Γ ≈ C · (V²/κ₂,eff) · exp(−d²/2σ²)**:
  - V²/κ₂,eff is how strongly the cat states are kicked out of their dark state.
    V = K (the Kerr) here; V = κ₁ for a plain two-photon cat.
  - d is the distance from the cat to the separatrix, and σ² is the variance of the cat state towards it.
    σ² = 1/4 for a coherent state.
- Below the optimum, d grows with the cat. Above it, d shrinks: the Kerr makes the flow rotate faster and faster,
  while the detuning stops the restoring force from growing, so the separatrix wraps into a spiral that closes in
  on the cat. The cat state also gets wider.
- The formula holds with a constant C (≈ 1.1 and ≈ 4) for the two control models. For the minimal model it explains 70–75 % of the
  rise of ln Γ after the optimum. The rest is not explained.
- κ₁ is kept in the model, but near and past the optimum Γ changes by less than 15 % when κ₁ is removed:
  the Kerr, not κ₁, provides the noise there.
- Compared with the full models, the minimal model puts the optimum at the same cat size or up to 2.5 photons
  earlier. Its rate is 3–70× too low away from the optimum. At small g, the missing ingredient is D_a, the
  second-order memory shift (§5).

## 1. The model

![Model schematic](minimal_model_bit_flip/model_schematic.svg)

The minimal model keeps, from the eliminated model:

```
dρ/dt = −i[H, ρ] + D[L]ρ + κ₁ D[a]ρ
L = √κ_b (Δ_b(n̂) + iκ_b/2)⁻¹ (g a² + ε_d/2),   Δ_b(n̂) = a_c n̂,   a_c = 2χφ_a²φ_b²
H = −K n̂²,   K = χφ_a⁴
```

It drops:
- the buffer self-Kerr inside Δ_b (the self-consistent K_b n_b term);
- the memory–buffer cross term χφ_a²φ_b²{n̂, n̂_b} and the 3χφ_b⁴ n̂_b² term of H_c;
- the second-order shift D_a n̂.

| quantity (ε_p = 0.9) | value |
|---|---|
| g, κ_b | 0.450, 3.77 /ns |
| κ₂ = 4g²/κ_b | 0.214 /ns |
| κ₁ | 1.07e-3 /ns |
| K = χφ_a⁴ | 0.0252 /ns |
| a_c = 2χφ_a²φ_b² | 0.174 /ns |
| n* = κ_b / 2a_c | 10.9 photons |
| D_a (dropped) | −0.171 /ns |

## 2. Which ingredients are needed

I switched the ingredients of the eliminated model on and off one at a time, for ε_p = 0.5–1.1 and
|α|² = 2–12. Every variant keeps κ₁.

![Toy variants](minimal_model_bit_flip/variants.png)

*Top: Γ (▼ marks the minimum, ○ marks points where a satellite exists). Bottom: λ_slow·n of the classical cat, the
"stiffness × distance" proxy discussed in §4.*

| variant (code name) | terms | optimum (ε_p 0.7 / 0.9 / 1.1) |
|---|---|---|
| plain two-photon cat (`plain`) | L with Δ_b = 0, H = 0 | none |
| detuned jump only (`det`) | Δ_b = a_c n̂, H = 0 | none |
| Kerr only (`Ha`) | Δ_b = 0, H = −K n̂² | none |
| detuned jump + cross term (`det+Hx`) | | none |
| **minimal (`det+Ha`)** | Δ_b = a_c n̂, H = −K n̂² | **6.5 / 5.0 / 4.5** |
| minimal + cross term (`det+Hx+Ha`) | | 9.5 / 7.0 / 5.5 |
| eliminated model without D_a (`full-Da`) | | 9.0 / 6.5 / 5.0 |
| eliminated model + D_a (`full`) | | 7.5 / 5.5 / 4.5 |

The minimal model has no satellite before its optimum. A single point at (ε_p 1.1, |α|² 9.5), well past the
optimum, shows a second stable point, most likely an artefact of the fixed-point search.

**Role of κ₁.** Ratio of Γ with κ₁ switched off to Γ with κ₁ on, at ε_p = 0.9:

| |α|² | 3 | 5 | 7 | 9 |
|---|---|---|---|---|
| plain cat, detuned jump only | 0 | 0 | 0 | 0 |
| Kerr only | 0.22 | 0.88 | 0.98 | 0.99 |
| minimal model | 0.13 | 0.87 | 0.97 | 0.92 |
| eliminated model + D_a | 0.34 | 0.92 | 1.01 | 0.98 |

- In the plain cat and the detuned-jump-only model, the cat states are exactly dark (L|±α⟩ = 0 and H = 0),
  so κ₁ is the only source of bit flips.
- As soon as a Hamiltonian term moves |±α⟩, flips happen without κ₁.
- At |α|² ≈ 3 κ₁ still matters, but non-monotonically: Γ at κ₁/2 is above Γ at κ₁. This was not analysed further.

## 3. One physical consequence per term

![Linear scales at the cat](minimal_model_bit_flip/scales.png)

*Linearised mean-field flow at the classical cat, ε_p = 0.9:
(a) restoring rate −Re λ; (b) rotation |Im λ|; (c) distance from the cat to the separatrix, in units of |α_cat|.*

| term | consequence | evidence |
|---|---|---|
| **two-photon pump** g a² + ε_d/2 (inside L) | Makes \|±α⟩ (α² = −ε_d/2g) dark states and pulls the state back to them at a rate 2κ₂n. The a → −a symmetry gives two basins separated by a separatrix through the origin (a saddle). Alone, it cannot flip: the noise has to come from elsewhere. | plain cat: −Re λ = 2κ₂n (panel a); Γ ≈ 1.1 κ₁²/κ₂ e^{−2\|α\|²} |
| **detuning by the cat** Δ_b(n̂) = a_c n̂ (the memory–buffer cross-Kerr of −χM²) | The cat shifts the buffer off resonance, so the effective two-photon loss falls: κ₂,eff = κ₂ / (1 + (n/n*)²). The restoring rate saturates at κ₂n* (2.3 /ns). It keeps \|±α⟩ dark, so it causes no flips by itself. It also tilts the separatrix (d/\|α\| = 0.73 at \|α\|² = 10.5), but with only κ₁ as noise this barely matters. | panel a: detuned-only follows 2κ₂n/(1+(n/n*)²); Γ = 0 without κ₁ |
| **memory Kerr** −K n̂² (the self-Kerr of −χM²) | (i) \|±α⟩ is no longer an eigenstate of H, hence no longer dark: this is the noise that drives the bit flip, with strength ∝ K²/κ₂,eff. (ii) It rotates the flow, \|Im λ\| ≈ 4Kn, which is what bends the separatrix into a spiral. | Kerr only: Γ ≈ 4 K²/κ₂ e^{−2\|α\|²} for \|α\|² = 5–9; panel b |
| **single-photon loss** κ₁ D[a] | A second, much weaker way out of the dark state: (κ₁/K)² ≈ 2e-3 compared with the Kerr. It sets Γ only when nothing else breaks darkness (plain cat). In the minimal model it matters only for small cats. | κ₁ table above |

Why the minimal model needs both the detuning and the Kerr:
- **Kerr only:** rotation and confinement both grow ∝ n, so their ratio is constant. The phase portrait is the same
  at every cat size once rescaled by |α| (panel c: d/|α| ≈ 0.99). Then d = |α| and Γ ∝ e^{−2|α|²}, which keeps
  falling.
- **Detuning added:** the confinement saturates while the rotation keeps growing. The separatrix wraps around the
  cat, so d/|α| falls from 0.97 to 0.43 (panel c).

![Phase portraits](minimal_model_bit_flip/phase_portraits.png)

*Mean-field flow at |α|² = 4 and 9 (ε_p = 0.9), axes in units of |α_cat|. Dashed: separatrix (the stable manifold
of the origin saddle). Purple: the distance d. In the Kerr-only model the picture does not change between the two
cat sizes; in the minimal model the separatrix closes in.*

## 4. What sets the rate

![Mechanism cartoon](minimal_model_bit_flip/mechanism_cartoon.png)

*Minimal model, ε_p = 0.9. Ellipses: 1, 2 and 3 σ of the metastable cat states ρ± (their quantum covariance).
Orange: separatrix. Purple: d. Grey: sense of rotation of the flow.*

**The picture.**
- The cat is a metastable state, continually kicked by noise.
- A bit flip happens when a fluctuation carries it across the separatrix into the other basin.
- For a Gaussian cloud of variance σ² in the direction of the separatrix, the weight beyond distance d is
  ∝ exp(−d²/2σ²).
- The kicks come from whatever breaks the dark-state condition. That is a perturbation V, and it enters at second
  order, as V²/κ₂,eff.

Together:

**Γ ≈ C · (V²/κ₂,eff) · exp(−d²/2σ_u²)**

- σ_u² is the variance of the quantum metastable state ρ₊ along the direction from the cat to the nearest
  separatrix point. It equals 1/4 for a coherent state.
- ρ₊ is built from the steady state and the bit-flip eigenvectors: ρ₊ = ρ_ss + R / Tr(ℓR).

![Rate law](minimal_model_bit_flip/rate_law.png)

*(a) Γ against d². (b) σ_u² against n. (c) The residual prefactor C: constant means the formula captures the full
dependence. Excluded: points where ρ₊ is ill-defined because the bit flip is not slow compared with the rest of the
spectrum (min eigenvalue of ρ₊ < −0.01).*

**Controls.**
- Plain cat: V = κ₁, d = |α|, σ² = 0.250, and **C ≈ 1.1** for |α|² ≥ 5. So Γ ≈ κ₁²/κ₂ e^{−2|α|²}.
- Kerr only: V = K, d/|α| = 0.99, σ² = 0.251, and **C ≈ 4** (3.7–4.5).

**Minimal model.**
- Below the optimum, the e^{−2d²} factor dominates and d grows with the cat.
- Above it, d shrinks (1.96 → 1.78 between |α|² = 5.5 and 8 at ε_p = 0.9) and σ² grows (0.24 → 0.28).
- The cat gets wider because the Kerr shears its fluctuations while the saturated two-photon loss can no longer
  squeeze them back. The 1σ ellipse at |α|² = 8 in the cartoon is visibly stretched along the flow.

Breakdown of the rise of ln Γ after the optimum:

| | Δ ln Γ | distance d (vacuum width) | wider cat (σ²) | κ₂,eff | not explained |
|---|---|---|---|---|---|
| ε_p 0.7, \|α\|² 6.5 → 11 | 5.42 | 2.20 (41 %) | 1.31 (24 %) | 0.27 (5 %) | 1.64 (30 %) |
| ε_p 0.9, \|α\|² 5 → 8 | 3.34 | 1.24 (37 %) | 1.03 (31 %) | 0.20 (6 %) | 0.87 (26 %) |

The unexplained part shows up as C growing with n: from 15 to 200 at ε_p 0.7, and from 40 to 100 at ε_p 0.9.
- The Gaussian-tail estimate treats the escape as a straight jump from the cat to the nearest separatrix point,
  with the noise taken at the cat.
- The real optimal path follows the rotating flow. The noise along it is not the noise at the cat.
- A proper quasi-potential (minimum-action path) calculation would be needed to close the gap.

The old "stiffness × distance" proxy λ_slow·n (bottom row of the variants figure) does not work for the minimal
model: there the cat never softens (−Re λ stays 1.5–1.7 /ns), so λ_slow·n keeps growing past the optimum. What
matters is the geometry of the spiral and the width of the cat, not the local restoring rate.

**Quantum check.** The zero line of the committor coincides with the classical spiral separatrix. The committor is
the left bit-flip eigenmode: it is +1 on states that end in the + cat and −1 on the other side. The steady-state
Husimi function stretches along the spiral as the cat grows.

![Quantum check](minimal_model_bit_flip/quantum_check.png)

## 5. Minimal model against the full models

![Minimal vs full](minimal_model_bit_flip/minimal_vs_full.png)

*Black: full Floquet ATS. Blue dashed: eliminated model + D_a. Orange: minimal model. Brown dotted: minimal model +
D_a. Last panel: ratio of the minimal model to the eliminated model (solid) and to the ATS (dotted).*

**Position of the optimum.**

| ε_p | full ATS | eliminated + D_a | minimal | minimal + D_a |
|---|---|---|---|---|
| 0.7 | 9.0 | 7.5 | 6.5 | 6.5 |
| 0.9 | > 6 (still falling at the last ATS point) | 5.5 | 5.0 | 5.0 |
| 1.1 | 4.5 | 4.5 | 4.5 | 4.5 |
| ≤ 0.5 | none up to 10 | none | none | none |

The minimal model has an optimum exactly where the other models have one, and puts it at the same cat size or up
to 2.5 photons earlier.

**Level of the rate.** The minimal model is too low almost everywhere:

| ε_p | minimal / eliminated | minimal / ATS |
|---|---|---|
| 0.1 | 0.015–0.17 | 0.014–0.17 |
| 0.3 | 0.018–0.28 | 0.013–0.38 |
| 0.5 | 0.02–2.5 | 0.015–0.27 |
| 0.7 | 0.06–53 (crosses the eliminated model's deep minimum) | 0.03–76 |
| 0.9 | 0.07–7.5 | 0.06–0.67 |
| 1.1 | 0.06–2.3 | 0.07–0.21 |

**D_a is what is missing at small g.** D_a n̂ is a memory detuning, so it also spoils the dark states
(|D_a| ≈ 6.8 K at every ε_p).
- Adding it alone to the minimal model ("minimal + D_a") recovers the eliminated model to within 1.0–1.1× at
  ε_p = 0.1, and the ATS to within 0.8–1.9×.
- At ε_p ≥ 0.5 the same addition overshoots: up to 50× above the eliminated model at ε_p 0.5 and 10³× at 0.7.
  D_a raises the minimal model's rate by 17–220×, but raises the full eliminated model's rate by only 1.2–46×
  (ε_p 0.5–0.9, |α|² 4–8).
- So in the eliminated model the dropped terms (the cross term and the buffer self-Kerr) partly compensate D_a.
  I haven't analysed the compensation.

So the minimal model accounts for the existence and position of the optimum. The absolute rate needs more:
- D_a at small g;
- D_a together with the terms that compensate it at large g.

## 6. Caveats

- All of this concerns the eliminated (memory-only) model and its reductions, with the SFS operator ordering. The
  ordering spread of the eliminated model is up to ~9× in the cells past the optimum.
- d is the distance to the classical separatrix, and σ_u² is a quadrature variance of the quantum metastable state.
  The rate law is a Gaussian-tail estimate, not a derivation.
- Far past the optimum (ε_p 0.9 at |α|² ≥ 11, ε_p 1.1 at |α|² ≥ 9.5) the origin is no longer the only saddle, and
  Γ ~ 0.01–0.7 /ns is no longer a rare-event rate. Those points are excluded from the geometry analysis.
- Rates below ~1e-13 /ns are at the numerical floor of the dense solver (plain and detuned-only models at large
  cats).

## 7. Reproduce

All scripts run on the CPU (numpy/scipy, `pixi run python ...`); none needs the GPU.

| step | command | output | time |
|---|---|---|---|
| toy variants (Γ, fixed points) | `scripts/eliminated_memory_toy.py run [variant ...]`, then `plot` | `results/eliminated_memory_toy.{pkl,png}` | ~1 h for 8 variants on 4 cores |
| drift check | `scripts/eliminated_memory_toy.py check` | generic drift = eliminated drift to 1e-9 | s |
| separatrix and distances | `scripts/eliminated_memory_toy_basins.py geometry [variant ...]` | `results/eliminated_memory_toy_geometry.pkl` | ~30 min |
| basin maps | `scripts/eliminated_memory_toy_basins.py map EPS VARIANT A ...` | `results/eliminated_memory_toy_basins_*.png` | ~3.5 min per panel |
| cat width, rate law | `scripts/eliminated_memory_toy_noise.py` | `results/eliminated_memory_toy_noise.pkl` | ~20 min |
| report figures | `scripts/plot_minimal_model_report.py [cartoon portraits scales ratelaw quantum compare]` | `reports/minimal_model_bit_flip/*.png` | `compare` ~10 min the first time |
