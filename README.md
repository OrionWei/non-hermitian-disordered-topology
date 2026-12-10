# Topology in Disordered Active Elastic Lattices

**Orion Wei — Research project with Prof. Anton Souslov**  
Theory of Condensed Matter Group, Cavendish Laboratory, University of Cambridge  
July 2026 – Present

## Research Motivation

This project investigates whether an effective translationally invariant description of a disordered active elastic lattice can predict its topological properties, and under what conditions disorder destroys nontrivial topology.

## 1. Microscopic Model and Effective Medium Theory (July–September)

I derived the $`4\times4`$ Bloch dynamical matrix $`D(\mathbf{q})`$ of an active honeycomb lattice with longitudinal passive and transverse active bond stiffnesses, $`k^p`$ and $`k^a`$. I subsequently introduced passive next-nearest-neighbour interactions to address the floppy modes in the nearest-neighbour honeycomb model.

I formulated an effective medium theory (EMT) based on the coherent potential approximation (CPA), allowing correlated fluctuations in the passive and active stiffnesses of individual bonds.

For a bond perturbation $`V`$ relative to the effective medium, the Green's operator, scattering matrix and CPA self-consistency condition take the form

```math
\begin{aligned}
G_{\mathrm{eff}}(z)&=(zI-D_{\mathrm{eff}})^{-1},\\
T&=V(I-G_{\mathrm{eff}}V)^{-1},\\
\langle T\rangle_{\mathrm{dis}}&=0.
\end{aligned}
```

Using the separable Fourier-space structure of the single-bond perturbation, I reduced this operator condition to coupled scalar self-consistency equations for the effective passive and active stiffnesses. I subsequently implemented a numerical solver using Brillouin-zone integration and Broyden's method.

### Analytical Result: CPA Self-Consistency Equations

The self-consistency equations I derived are

```math
\boxed{\begin{aligned}
\left\langle\frac{k^{p\prime}-k^p}{1-\mathcal{J}}\right\rangle_{\mathrm{dis}}&=0,\\[6pt]
\left\langle\frac{k^{a\prime}-k^a}{1-\mathcal{J}}\right\rangle_{\mathrm{dis}}&=0.
\end{aligned}}
```

Here, $`k^{p\prime}`$ and $`k^{a\prime}`$ denote the random microscopic passive and active bond stiffnesses, respectively, and $`k^p`$ and $`k^a`$ their effective-medium counterparts.

The dimensionless scalar $`\mathcal{J}`$ is given by

```math
\mathcal{J}=\hat{\mathbf{a}}_2^{\,T}\mathcal{H}\left[(k^{p\prime}-k^p)\hat{\mathbf{a}}_2+(k^{a\prime}-k^a)\hat{\boldsymbol{\phi}}_2\right],
```

where $`\hat{\mathbf{a}}_2`$ and $`\hat{\boldsymbol{\phi}}_2`$ are the longitudinal and transverse unit vectors of the perturbed bond, and $`\mathcal{H}`$ is the bond-projected Green's function:

```math
\mathcal{H}=\frac{v_0}{(2\pi)^2}\int_{\mathrm{BZ}}\mathrm{d}^2\mathbf{q}\,R(\mathbf{q})\mathcal{G}(\mathbf{q})L(\mathbf{q}),
```

with

```math
\begin{aligned}
\mathcal{G}(\mathbf{q})&=-D_{\mathrm{eff}}^{-1}(\mathbf{q}),\\[6pt]
L(\mathbf{q})&=\begin{pmatrix}-1\\ e^{-i\mathbf{q}\cdot\mathbf{a}_2}\end{pmatrix}\otimes I_2,\\[6pt]
R(\mathbf{q})&=\begin{pmatrix}1&-e^{i\mathbf{q}\cdot\mathbf{a}_2}\end{pmatrix}\otimes I_2.
\end{aligned}
```

Here, $`v_0`$ is the unit-cell area, $`\mathbf{q}`$ is the Bloch wavevector, BZ denotes the Brillouin zone, $`\mathbf{a}_2`$ is the perturbed bond vector, $`I_2`$ is the two-dimensional identity matrix, and $`D_{\mathrm{eff}}(\mathbf{q})`$ is the effective Bloch dynamical matrix. The static Green's function is understood on the subspace excluding rigid translational zero modes.

The disorder average $`\langle\cdot\rangle_{\mathrm{dis}}`$ is taken over the joint probability distribution of the microscopic bond stiffnesses, allowing statistical correlations between the passive and active stiffnesses of the same bond.

The resulting equations determine a translationally invariant effective medium whose topological properties can subsequently be computed.

## 2. Independent Calculations of Topology (August–October)

### Momentum-Space Chern Numbers

I developed a biorthogonal momentum-space Chern-number calculation for the effective homogeneous medium, implementing:

- Overlap-based band tracking using the Hungarian assignment algorithm.
- Numerical convergence tests with respect to Brillouin-zone discretization.
- Non-Abelian determinant overlaps for degenerate spectral subspaces.

At $`k^p=1`$ and $`k^a=4`$, numerical bandwise Chern-number estimates converged to

```math
(C_1,C_2,C_3,C_4)=(-1,+1,0,0)
```

on a $`120\times120`$ momentum-space grid.

Individual band invariants require spectral isolation. I identified a band degeneracy at the $`\Gamma`$ point, necessitating the consideration of composite spectral subspaces.

### Real-Space Chern Numbers

For individual realizations of disordered lattices, I implemented Kitaev's real-space two-current Chern formulation using spectral projectors obtained by resolvent integration.

The Riesz spectral projector is given by

```math
\boxed{P_\Gamma=\frac{1}{2\pi i}\oint_\Gamma(zI-D)^{-1}\,\mathrm{d}z.}
```

Here, $`D`$ is the real-space non-Hermitian dynamical matrix, $`I`$ is the identity operator, $`z\in\mathbb{C}`$ is the complex spectral parameter, and $`\Gamma`$ is a positively oriented closed contour enclosing the desired spectral subset without intersecting the spectrum of $`D`$.

I developed sparse contour-integration methods, examined finite-size and spatial sampling effects, and conducted ensemble simulations on the Cavendish Theory of Condensed Matter computing infrastructure.

These two independent computational frameworks allow the topological predictions of the CPA to be benchmarked directly against the topology of explicitly disordered lattices.

## 3. Numerical Findings and Emerging Questions (October–November)

![Chern number versus disorder entropy](chern_vs_entropy.png)

*Figure 1. Comparison of CPA predictions and real-space
Chern-number estimates across different disorder
distributions, parametrized by joint distribution entropy.*

The CPA and real-space topological invariants agree in the weak-disorder regime.

Across the tested disorder distributions, preliminary numerical results suggest:

- A non-monotonic relationship between disorder entropy and the accuracy of CPA topological predictions, including regimes of disagreement followed by a recovery of agreement at higher entropy.
- An intermediate disorder regime in which real-space Chern-number estimates cluster near zero, suggesting possible disorder-induced topological trivialization.
- A potentially stronger dependence of CPA predictiveness on disorder entropy than on the functional form of the underlying probability distribution.

Strong-disorder numerical artefacts and possible loss of spectral isolation remain to be resolved before interpreting these observations as genuine topological transitions.

### Preliminary Numerical Results

<!-- Insert the CPA versus real-space Chern-number figure here. -->

The numerical investigations compare momentum-space Chern numbers predicted by the CPA with real-space Chern-number estimates across Gaussian, bimodal and uniform disorder distributions, including correlated and independent fluctuations in the passive and active bond stiffnesses.

### Ongoing Numerical Investigations

I am currently extending the numerical investigation in two directions:

1. Examining the spatial dependence of real-space Chern-number estimates by varying the centre about which they are computed, particularly in disorder regimes where topological transitions are hypothesized to occur.
2. Increasing the sampling resolution in disorder parameter space around the hypothesized topological transitions.

## 4. Current Direction: Index-Theoretic Criteria (November–Present)

Motivated by the numerical observations, I am investigating two theoretical questions concerning the robustness of topology in disordered non-Hermitian systems.

### 4.1. A Sufficient Criterion for the Topological Predictiveness of the CPA

I am investigating sufficient conditions for CPA predictiveness through the homotopy of spectral projectors associated with the continuous interpolation

```math
D_t=D_{\mathrm{eff}}+t(D-D_{\mathrm{eff}}),\qquad t\in[0,1].
```

Here, $`D_{\mathrm{eff}}`$ denotes the effective-medium dynamical operator represented in the same real-space basis as the disordered dynamical operator $`D`$, and $`t`$ is the continuous homotopy parameter.

The associated family of Riesz projectors is

```math
P_t=\frac{1}{2\pi i}\oint_\Gamma(zI-D_t)^{-1}\,\mathrm{d}z.
```

Preservation of spectral isolation throughout the homotopy, together with the requisite locality and Fredholm-index conditions, would imply

```math
\boxed{\operatorname{Ch}(P_D)=\operatorname{Ch}(P_{\mathrm{eff}}).}
```

The objective is to translate this topological stability argument into a quantitative sufficient criterion expressed in terms of the underlying disorder probability distribution.

### 4.2. An Upper Disorder Bound for Nontrivial Topology

Separately, I seek to establish whether, for a specified family of disorder distributions, there exists a finite disorder threshold beyond which a well-defined Chern invariant must vanish.

Writing $`W`$ for a suitable measure of disorder strength and $`W_c`$ for the conjectured ensemble-dependent threshold, the proposed result would take the form

```math
W>W_c\quad\Longrightarrow\quad\operatorname{Ch}(P_D)=0,
```

within the regime in which the invariant remains well-defined.

This question is distinct from establishing the stability of topology under weak disorder: it concerns sufficient conditions for topological trivialization rather than topological preservation.

Both index-theoretic investigations are ongoing.
