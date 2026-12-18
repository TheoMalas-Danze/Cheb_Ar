# From the effective Kerr model to a memory-only Lindbladian

**Starting point.** The effective two-mode model is

$$
\hat H_\mathrm{eff}=g_2\big(\hat a^2\hat b^\dagger+\hat a^{\dagger2}\hat b\big)+\frac{\varepsilon_d}{2}\big(\hat b+\hat b^\dagger\big)-\chi\hat M^2,
\qquad \hat L_b=\sqrt{\kappa_b}\,\hat b,
\qquad \hat M=\varphi_a^2\hat a^\dagger\hat a+\varphi_b^2\hat b^\dagger\hat b .
$$

**Notation.**

| Symbol | Definition |
|---|---|
| $\rho^2$ | $\varphi_b^2/\varphi_a^2$ |
| $n$ | $\lvert\alpha\rvert^2$ (memory population) |
| $S$ | $g_2\alpha^2+\varepsilon_d/2$ (source driving the buffer) |
| $s$ | $\lvert S\rvert^2$ |
| $d_0$ | $a\,n$ with $a\equiv2\chi\varphi_a^2\varphi_b^2$ (buffer detuning due to the memory) |
| $K_b$ | $2\chi\varphi_b^4$ (buffer self-Kerr shift per photon) |

The ratio $a/K_b=1/\rho^2$ is used repeatedly below.

---

## 1. Classical adiabatic elimination

### 1.1 Equations of motion

With $\dot z=-i\,\partial_{z^*}H-Dz$ and $D=\mathrm{diag}(0,\kappa_b/2)$, the classical equations are

$$
\dot\alpha=-i\Big(2g_2\,\alpha^*\beta-2\chi\varphi_a^2M\,\alpha\Big),
$$

$$
\dot\beta=-i\Big(g_2\alpha^2+\frac{\varepsilon_d}{2}-2\chi\varphi_b^2M\,\beta\Big)-\frac{\kappa_b}{2}\beta,
$$

with $M=\varphi_a^2|\alpha|^2+\varphi_b^2|\beta|^2$.

### 1.2 Slaving the buffer

Setting $\dot\beta=0$ and multiplying by $i$ gives

$$
S-2\chi\varphi_b^2M\,\beta-i\frac{\kappa_b}{2}\beta=0 .
$$

Define the buffer detuning $\Delta_b\equiv2\chi\varphi_b^2M$. Then

$$
\boxed{\beta=c\,S,\qquad c=\frac{1}{\Delta_b+i\kappa_b/2}=\frac{\Delta_b-i\kappa_b/2}{F},\qquad F\equiv\Delta_b^2+\frac{\kappa_b^2}{4}.}
$$

The buffer responds as a damped oscillator driven by $S$ and detuned by its own Kerr shift.

### 1.3 Self-consistency: a cubic for $\Delta_b$

The detuning depends on the buffer population $n_b=|\beta|^2$ through $M$:

$$
\Delta_b=2\chi\varphi_b^2\big(\varphi_a^2n+\varphi_b^2n_b\big)=d_0+K_b\,n_b .
$$

The modulus of $\beta=cS$ gives $n_b=s/F$. Eliminating $n_b=(\Delta_b-d_0)/K_b$ leads to

$$
\boxed{(\Delta_b-d_0)\Big(\Delta_b^2+\frac{\kappa_b^2}{4}\Big)=K_b\,s .}
$$

**Uniqueness.** Write $f(\Delta_b)=(\Delta_b-d_0)(\Delta_b^2+\kappa_b^2/4)$ for the left-hand side, and assume $d_0\ge0$ and $K_bs\ge0$ (always the case here: $d_0=a\,n$, $K_b>0$, $s=|S|^2$). The physical root has $n_b\ge0$, i.e. $\Delta_b\ge d_0\ge0$. On this half-line $f'=F+2\Delta_b(\Delta_b-d_0)>0$, and $f$ vanishes at $\Delta_b=d_0$, so there is exactly one physical root.

There are no other real roots either. $f$ has local extrema only if $2d_0>\sqrt3\,\kappa_b$, at $\Delta_\pm=\big[d_0\pm\sqrt{d_0^2-3\kappa_b^2/4}\big]/3$. Both lie below $d_0$ (since $\Delta_+<2d_0/3$), where $f<0$, so the local maximum is negative. Three real roots would need $K_bs$ to lie between the local minimum and the local maximum, hence $K_bs<0$. The cubic therefore has a single real root, which is the physical one. The buffer has no Duffing bistability of its own, because its Kerr shift always pushes it further from resonance.

**Closed form.** Substituting $\Delta_b=u+d_0/3$ gives the depressed cubic $u^3+pu+q=0$, with

$$
p=\frac{\kappa_b^2}{4}-\frac{d_0^2}{3},\qquad
q=-\frac{2d_0^3}{27}-\frac{d_0\kappa_b^2}{6}-K_b s,\qquad
D=\frac{q^2}{4}+\frac{p^3}{27}.
$$

Since the cubic has a single real root, $D\ge0$ (with $D=0$ only in the degenerate case $\kappa_b=0$, $s=0$), and Cardano's formula gives it directly:

$$
\Delta_b=\frac{d_0}{3}+\sqrt[3]{-\frac q2+\sqrt D}+\sqrt[3]{-\frac q2-\sqrt D},
$$

with real cube roots. It is a smooth function of $(n,s)$.

**Derivatives.** Differentiating $(\Delta_b-d_0)F=K_bs$ with $d_0=a\,n$ gives

$$
\big[F+2\Delta_b(\Delta_b-d_0)\big]\,d\Delta_b-aF\,dn=K_b\,ds .
$$

With $G\equiv F+2\Delta_b(\Delta_b-d_0)>0$ (positive because $\Delta_b\ge d_0\ge0$), this yields

$$
\boxed{\partial_n\Delta_b=\frac{aF}{G},\qquad \partial_s\Delta_b=\frac{K_b}{G}.}
$$

### 1.4 The memory-only equation

Insert $\beta=cS$ into the memory equation. The memory Kerr shift is a rescaled copy of the buffer detuning:

$$
2\chi\varphi_a^2M=\frac{\varphi_a^2}{\varphi_b^2}\,2\chi\varphi_b^2M=\frac{\Delta_b}{\rho^2}.
$$

Hence

$$
\boxed{\dot\alpha=-2ig_2\,\frac{\alpha^*S}{\Delta_b+i\kappa_b/2}+i\,\frac{\Delta_b}{\rho^2}\,\alpha,
\qquad \Delta_b=\Delta_b\big(|\alpha|^2,\ |g_2\alpha^2+\varepsilon_d/2|^2\big).}
$$

Using $1/(\Delta_b+i\kappa_b/2)=(\Delta_b-i\kappa_b/2)/F$, the right-hand side splits into three terms:

$$
\dot\alpha=\underbrace{-\frac{\kappa_bg_2}{F}\,\alpha^*S}_{\text{two-photon dissipation}}\;
\underbrace{-\,2i\,\frac{g_2\Delta_b}{F}\,\alpha^*S}_{\text{conservative two-photon exchange}}\;
\underbrace{+\,i\,\frac{\Delta_b}{\rho^2}\,\alpha}_{\text{memory detuning}} .
$$

With $\kappa_2(\Delta_b)=4g_2^2\kappa_b/(\kappa_b^2+4\Delta_b^2)$, the first term reads $-\kappa_2\,\alpha^*\big(\alpha^2+\varepsilon_d/2g_2\big)$. It is the usual stabilization of the cat, with a rate reduced by the Kerr detuning of the buffer.

Only $\dot\beta=0$ has been used, so the fixed points of this equation are exactly those of the two-mode model. The equation is also invariant under $\alpha\to-\alpha$.

---

## 2. Equivalent quantum Lindbladian

### 2.1 What "equivalent" means

The memory equation is nonlinear in $\alpha$, while a Lindbladian is linear in $\rho$. Since $\langle f(\hat a)\rangle\neq f(\langle\hat a\rangle)$ in general, no Lindbladian reproduces the equation exactly for $\langle\hat a\rangle$ in every state. We look instead for a **linear** Lindbladian

$$
\dot\rho=-i[\hat H,\rho]+\mathcal D[\hat L]\rho,\qquad \mathcal D[\hat L]\rho=\hat L\rho\hat L^\dagger-\tfrac12\{\hat L^\dagger\hat L,\rho\},
$$

whose Ehrenfest equation for $\langle\hat a\rangle$ reduces to the memory equation in the semiclassical limit. In that limit, operator averages factorize as $\langle g(\hat a,\hat a^\dagger)\rangle\to g(\alpha,\alpha^*)$, which is exact for coherent states at leading order.

### 2.2 Semiclassical drift of a Lindbladian

The Ehrenfest equation reads

$$
\frac{d}{dt}\langle\hat a\rangle=-i\langle[\hat a,\hat H]\rangle+\frac12\Big\langle\hat L^\dagger[\hat a,\hat L]\Big\rangle+\frac12\Big\langle[\hat L^\dagger,\hat a]\hat L\Big\rangle .
$$

At leading order, $[\hat a,f(\hat a,\hat a^\dagger)]\to\partial_{\alpha^*}f$ (with $\hbar=1$). Therefore $[\hat L^\dagger,\hat a]\to-\partial_{\alpha^*}L^*$, and the drift is

$$
\boxed{\dot\alpha=-i\,\partial_{\alpha^*}H+\frac12\Big(L^*\,\partial_{\alpha^*}L-L\,\partial_{\alpha^*}L^*\Big).}
$$

We need $H$ and $L$ such that this drift equals the right-hand side of Sec. 1.4. All functions are taken to depend on $\alpha$ through $n=|\alpha|^2$ and $s=|S|^2$, with

$$
\partial_{\alpha^*}n=\alpha,\qquad \partial_{\alpha^*}S=0,\qquad \partial_{\alpha^*}S^*=2g_2\alpha^*,\qquad \partial_{\alpha^*}s=2g_2\,\alpha^*S .
$$

### 2.3 The jump operator

The natural candidate is the photon leaking out of the buffer, $L=\sqrt{\kappa_b}\,\beta=\sqrt{\kappa_b}\,c\,S$. Write $c$ in polar form:

$$
c=\frac{\Delta_b-i\kappa_b/2}{F}=-\frac{i}{\sqrt F}\,e^{i\phi},\qquad e^{i\phi}=\frac{\kappa_b/2+i\Delta_b}{\sqrt F},\qquad \phi=\arctan\frac{2\Delta_b}{\kappa_b}.
$$

Up to an irrelevant global phase, $L=r\,e^{i\phi}S$ with $r=\sqrt{\kappa_b/F}$. Here $r$ and $\phi$ are real functions of $(n,s)$.

**Dissipative drift.** Using $\partial_{\alpha^*}S=0$, the derivatives of $L$ and $L^*$ are

$$
\partial_{\alpha^*}L=e^{i\phi}S\big(\partial r+ir\,\partial\phi\big),\qquad
\partial_{\alpha^*}L^*=e^{-i\phi}\Big[2g_2r\,\alpha^*+S^*\big(\partial r-ir\,\partial\phi\big)\Big],
$$

where $\partial\equiv\partial_{\alpha^*}$. The two products in the drift are

$$
L^*\partial L=r\,s\,(\partial r+ir\,\partial\phi),\qquad
L\,\partial L^*=2g_2r^2\alpha^*S+r\,s\,(\partial r-ir\,\partial\phi).
$$

The $\partial r$ terms cancel, and the dissipative drift is

$$
\frac12\big(L^*\partial L-L\,\partial L^*\big)=-g_2r^2\,\alpha^*S+i\,r^2s\,\partial_{\alpha^*}\phi
=-\frac{\kappa_bg_2}{F}\alpha^*S+i\frac{\kappa_b s}{F}\,\partial_{\alpha^*}\phi .
$$

The first term is exactly the two-photon dissipation of Sec. 1.4. The second term appears because the phase of $c$ depends on $\alpha$. The Hamiltonian must absorb it.

**Why the phase must be kept.** Choosing a jump operator without this phase, $L=\sqrt{\kappa_b/F}\,S$, removes the second term. The remaining conservative drift is then not the derivative of any real function for $\kappa_b\neq0$: the integrability condition of Sec. 2.4 fails. The phase of the buffer response is therefore essential.

### 2.4 The Hamiltonian

The Hamiltonian must provide the rest of the drift:

$$
-i\,\partial_{\alpha^*}H=-2i\,\frac{g_2\Delta_b}{F}\,\alpha^*S+i\,\frac{\Delta_b}{\rho^2}\,\alpha-i\,\frac{\kappa_bs}{F}\,\partial_{\alpha^*}\phi .
$$

Take $H=H(n,s)$. Then $\partial_{\alpha^*}H=H_n\,\alpha+H_s\,2g_2\alpha^*S$, and similarly for $\phi$. Matching the coefficients of $\alpha$ and $2g_2\alpha^*S$ gives

$$
H_s=\frac{\Delta_b}{F}+\frac{\kappa_bs}{F}\,\phi_s,\qquad
H_n=-\frac{\Delta_b}{\rho^2}+\frac{\kappa_bs}{F}\,\phi_n .
$$

From $\phi=\arctan(2\Delta_b/\kappa_b)$ we get $\phi_x=\dfrac{\kappa_b}{2F}\,\partial_x\Delta_b$. Using the derivatives of Sec. 1.3 and $K_bs=(\Delta_b-d_0)F$:

$$
H_s=\frac{\Delta_b}{F}+\frac{\kappa_b^2K_bs}{2F^2G}=\frac{\Delta_b G+\tfrac{\kappa_b^2}{2}(\Delta_b-d_0)}{FG}.
$$

Since $\Delta_bG=\Delta_bF+2\Delta_b^2(\Delta_b-d_0)$, the numerator equals $\Delta_bF+(\Delta_b-d_0)\big(2\Delta_b^2+\kappa_b^2/2\big)=\Delta_bF+2(\Delta_b-d_0)F$. Hence

$$
H_s=\frac{3\Delta_b-2d_0}{G}.
$$

For the other derivative, $a\,s/F=a(\Delta_b-d_0)/K_b=(\Delta_b-d_0)/\rho^2$, so

$$
H_n=-\frac{\Delta_b}{\rho^2}+\frac{\kappa_b^2(\Delta_b-d_0)}{2\rho^2G}.
$$

**Integration.** Use $(\Delta_b,n)$ as independent variables. At fixed $n$, $\partial_{\Delta_b}H=H_s/\partial_s\Delta_b=(3\Delta_b-2d_0)/K_b$, so

$$
H=\frac{1}{K_b}\Big(\frac32\Delta_b^2-2d_0\Delta_b\Big)+h(n).
$$

To fix $h$, compute $H_n$ at fixed $s$ from this expression:

$$
H_n=\frac{3\Delta_b-2d_0}{K_b}\,\frac{aF}{G}-\frac{2a\Delta_b}{K_b}+h'(n)
=\frac{1}{\rho^2}\,\frac{(3\Delta_b-2d_0)F-2\Delta_bG}{G}+h'(n).
$$

The numerator is $(\Delta_b-2d_0)F-4\Delta_b^2(\Delta_b-d_0)$. The required numerator is $-\Delta_bG+\tfrac{\kappa_b^2}{2}(\Delta_b-d_0)=-\Delta_bF-2\Delta_b^2(\Delta_b-d_0)+\tfrac{\kappa_b^2}{2}(\Delta_b-d_0)$. Their difference is

$$
(\Delta_b-d_0)\Big[2F-2\Delta_b^2-\frac{\kappa_b^2}{2}\Big]=0 .
$$

Therefore $h'(n)=0$. This also shows that the integrability condition $\partial_nH_s=\partial_sH_n$ is satisfied.

**Result.** With $\Delta_b=d_0+K_bn_b$, $d_0^2/(2K_b)=\chi\varphi_a^4n^2$ and $d_0=2\chi\varphi_a^2\varphi_b^2n$:

$$
\boxed{H_c=\frac{1}{K_b}\Big(\frac32\Delta_b^2-2d_0\Delta_b\Big)
=-\chi\varphi_a^4n^2+2\chi\varphi_a^2\varphi_b^2\,n\,n_b+3\chi\varphi_b^4\,n_b^2,
\qquad n_b=\frac{s}{F}.}
$$

$H_c$ is the energy of the eliminated system. It differs from $-\chi M^2=-\chi\big(\varphi_a^4n^2+2\varphi_a^2\varphi_b^2nn_b+\varphi_b^4n_b^2\big)$: the buffer terms change sign and the buffer self-Kerr is tripled. These differences account for the energy stored in the slaved buffer, including the conservative part of the two-photon exchange.

We checked numerically, at several values of $\alpha$, that $H_c$ and $L=\sqrt{\kappa_b}\,cS$ reproduce the memory equation of Sec. 1.4 to machine precision.

### 2.5 Quantization

The memory-only Lindbladian is

$$
\boxed{\dot\rho=-i\big[\hat H_c,\rho\big]+\kappa_b\,\mathcal D\big[\hat c\,\hat S\big]\rho,
\qquad \hat S=g_2\hat a^2+\frac{\varepsilon_d}{2},\qquad \hat c=\big(\hat\Delta_b+i\kappa_b/2\big)^{-1},}
$$

with $\hat\Delta_b=\Delta_b(\hat n_a,\hat S^\dagger\hat S)$ and $\hat H_c=H_c(\hat n_a,\hat S^\dagger\hat S)$.

**Ordering.** The operators $\hat n_a$ and $\hat S^\dagger\hat S$ do not commute, because the drive term in $\hat S$ changes the photon number by two. The functions $\hat\Delta_b$ and $\hat H_c$ are therefore defined only up to an ordering prescription, for instance Weyl-symmetric ordering, or a symmetrized solution of the operator cubic. All prescriptions reproduce Sec. 1.4 at leading order. They differ by quantum corrections of relative order $1/|\alpha|^2$.

**Properties.**

- The Lindbladian is linear in $\rho$, so it has a spectrum. In the bistable region, its slowest eigenvalues describe the metastable cat–satellite manifold and the switching rate between the two.
- It commutes with the parity superoperator $\rho\mapsto e^{i\pi\hat n}\rho\,e^{i\pi\hat n}$. It thus splits into the blocks $\rho_{mn}$ with $m-n$ even and $m-n$ odd.
- In the Fock basis, $\hat\Delta_b$ and $\hat H_c$ are dense $N\times N$ matrices, so $\mathcal L$ is dense of size $N^2\times N^2$.

### 2.6 Limit $\chi\to0$

**Exact limit.** When $\chi\to0$, $d_0$ and $K_b$ vanish while $n_b=s/F\to4s/\kappa_b^2$ stays finite. Hence

$$
\hat\Delta_b\to0,\qquad \hat c\to-\frac{2i}{\kappa_b},\qquad \hat H_c\to0 .
$$

In particular $H_c\to0$ because each of its terms carries a factor $\chi$. The ordering ambiguity disappears, and the jump operator becomes

$$
\sqrt{\kappa_b}\,\hat c\,\hat S\to-\frac{2i}{\sqrt{\kappa_b}}\Big(g_2\hat a^2+\frac{\varepsilon_d}{2}\Big)
=-i\sqrt{\kappa_2}\,\big(\hat a^2-\alpha_\infty^2\big),
\qquad \kappa_2=\frac{4g_2^2}{\kappa_b},\quad \alpha_\infty^2=-\frac{\varepsilon_d}{2g_2}.
$$

We recover the standard two-photon dissipation:

$$
\dot\rho=\kappa_2\,\mathcal D\big[\hat a^2-\alpha_\infty^2\big]\rho .
$$

The classical drift is $\dot\alpha=-\kappa_2\,\alpha^*(\alpha^2-\alpha_\infty^2)$. It has two stable fixed points at $\pm\alpha_\infty$ and a saddle at $0$, which forms a dissipative double well. At the quantum level, the kernel of the Lindbladian is degenerate and spanned by $|\pm\alpha_\infty\rangle$ and their coherences. There is no Hamiltonian double well of the Kerr-cat type at $\chi=0$.

The satellite disappears in this limit, since its radius $x_s=x_K/(3\rho^2)$ with $x_K=g_2/(\chi\varphi_a^4)$ diverges.

**First order in $\chi$.** To first order, $n_b\simeq4s/\kappa_b^2$ and $\Delta_b\simeq2\chi\varphi_b^2\big(\varphi_a^2n+4\varphi_b^2s/\kappa_b^2\big)$. Expanding $c=-\dfrac{2i}{\kappa_b}\Big(1-\dfrac{2i\Delta_b}{\kappa_b}\Big)^{-1}$ gives

$$
\hat H_c\simeq-\chi\varphi_a^4\,\hat a^{\dagger2}\hat a^2+\frac{8\chi\varphi_a^2\varphi_b^2}{\kappa_b^2}\,\hat a^\dagger\hat a\,\hat S^\dagger\hat S+\frac{48\chi\varphi_b^4}{\kappa_b^4}\big(\hat S^\dagger\hat S\big)^2,
$$

$$
\hat L\simeq-\frac{2i}{\sqrt{\kappa_b}}\Big(1+\frac{2i\hat\Delta_b}{\kappa_b}\Big)\hat S,
\qquad \hat\Delta_b\simeq2\chi\varphi_b^2\Big(\varphi_a^2\hat n_a+\frac{4\varphi_b^2}{\kappa_b^2}\hat S^\dagger\hat S\Big).
$$

This is the dissipative cat with a self-Kerr, a dissipation-induced cross term, and a correction to the jump operator. All operators are polynomials, so they are banded in the Fock basis and the Liouvillian stays sparse. The ordering only needs to be symmetrized in the products $\hat a^\dagger\hat a\,\hat S^\dagger\hat S$ and $\hat\Delta_b\hat S$.

This expansion cannot produce the satellite, which requires $\Delta_b\sim\kappa_b$. It is mainly useful as a check of a numerical implementation against known results for the dissipative cat.
