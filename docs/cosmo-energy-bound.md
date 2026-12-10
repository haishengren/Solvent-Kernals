# Stop a COSMO energy solve at an error budget in eV

An electronic-structure host may need a polarization energy to 10⁻⁵ eV without needing a boundary charge to a relative linear-system tolerance of 10⁻¹⁰. This research interface constructs a **geometry-specific lower bound on the smallest eigenvalue** of the normalized Gaussian SWIG single layer. It uses that number and the actual linear-system defect to stop at a requested *energy width*, without solving for a dense reference or estimating the eigenvalue iteratively.

```cpp
#include <SolventKernals/CosmoEnergyBound.hpp>
namespace sk = SolventKernals;
namespace research = sk::research;
// 'request' is energy-only, model=COSMO, cavity=SWIG, solver=MatrixFree.
research::CosmoBoundOptions options;
options.target_width_eV = 1e-5;
auto estimate = research::cosmo_energy_bound(request, options);
if (estimate.status == research::CosmoBoundStatus::TargetReached) {
    const auto w = *estimate.window;
    double midpoint_eV = w.lower_eV + 0.5 * w.width_eV;
    // Use midpoint_eV and retain w.width_eV with the result.
}
```

This entry point is separate from `solve`: accepting an energy width does **not** certify induced charges, gradients, sampled potentials, or convergence of the host SCF calculation. `IterationLimit` returns the available wider window. `NoPositiveMinorant` means there is no usable window from the selected overlap scale; use a different scale or the conventional solver. Kokkos initialization follows the selected backend, just as for the other matrix-free kernels.

## A Fourier minorant for nonidentical Gaussian widths

Use the active-set [single-layer coordinates](reciprocal-swig.md). The matrix in these coordinates is

$$
 A=I-F+LGL,\qquad L_i=\sqrt{F_i/c_i},\quad
 c_i=\sqrt{2/\pi}\,\zeta_i,\quad t_i=1/(4\zeta_i^2).
$$

For a center $s_i$, a normalized real-space Gaussian density has Fourier factor $e^{-t_i k^2}e^{-ik\cdot s_i}$. For any positive $a$, the scalar inequality $1/k^2\ge e\,a\,e^{-ak^2}$ follows from $x e^{-x}\le 1/e$ with $x=ak^2$. Apply the inequality to the **Coulomb quadratic form**, not to individual entries of the collocation matrix. Fourier integration gives a positive-semidefinite matrix difference $G-H(a)\succeq0$, where

$$
 H_{ij}(a)=\frac{e\,a}{2\sqrt{\pi}\,(a+t_i+t_j)^{3/2}}
    \exp\!\left[-\frac{|s_i-s_j|^2}{4(a+t_i+t_j)}\right].
$$

The factor follows from the Coulomb multiplier $4\pi/k^2$ and inverse-transform convention $(2\pi)^{-3}\int d^3k$. Here $t_i,a$ have dimensions Å², $H$ has dimensions Å⁻¹, and $A$ is dimensionless. In particular, the bound permits *different* Gaussian widths. It applies to the Gaussian SWIG layer, not an arbitrary collocation or point-Coulomb operator.

All entries of $H$ are nonnegative. Hence a single matrix-free traversal gives

$$
 \lambda_{\min}(A)\ge\lambda_{\min}(I-F+LHL)\ge
 \mu(a)=\min_{i\in I}\left[1-F_i+L_i^2H_{ii}-\sum_{j\in I,j\ne i}L_iL_jH_{ij}\right].
$$

The first step is Loewner monotonicity; the second is the symmetric Gershgorin bound. The default $a=2\,\mathrm{median}_{i\in I}(t_i)$ is a scale choice, not an assumption in the proof. Negative $\mu$ need not mean the true operator is indefinite. Even on ordinary water an overly broad overlap can lose diagonal dominance.

## Converting a defect to an energy window

Set $b=-LV$ and $K=\tfrac12 k_{\rm e}(\epsilon-1)/(\epsilon+\delta)$, with the same COSMO offset $\delta$ and electrostatic constant as the library. The exact discretized polarization energy is $E_*=-K b^TA^{-1}b$. For a trial vector $x$, set $r=b-Ax$ and

$$
 U(x)=K(x^TAx-2b^Tx)=-Kx^T(b+r).
$$

Completing the square gives $U-E_*=K r^TA^{-1}r$. When $\mu>0$,

$$
 U-\frac{K\|r\|^2}{\mu}\ \le E_*\le\ U.
$$

The calculation uses CG to generate trials but does not need a conjugacy assumption for this inequality. A small recursive CG residual only triggers a fresh application of the single-layer operator. The **recomputed** defect supplies the window and the stopping decision. Up to internal RHS scaling, the width is exactly the last correction displayed above.

The inequality is proved in exact arithmetic for the fixed discretization. The current implementation computes the Gaussian functions, the spectral floor, the defect and the endpoints in ordinary binary64, without outward-rounded interval functions. The returned window is a numerical evaluation of the bound, not a machine-verified enclosure. In particular, very narrow endpoints may round to the same double. The independently reported `width_eV` avoids obtaining the width by subtracting two nearly equal energies. Solvent parameter, cavity discretization and electronic-structure errors are outside this estimate.

## Checks and timing

`SolventKernals_swig_cosmo_energy_bound` compares the window against independent dense LU for water and for a surface with zero exposure and a positive exposure below 10⁻¹⁷. A dense Cholesky test checks positive pivots of $A-\mu I$ on both geometries. Budgets range from 10⁻³ to 10⁻¹⁰ eV. The suite also tests iteration limits and a nonpositive minorant. For a complete timed calculation, including the spectral-floor pass:

```sh
SolventKernals_swig_cosmo_energy_bound --bench 2 4 1e-5 bound
SolventKernals_swig_cosmo_energy_bound --bench 2 4 1e-5 residual
```

`residual` is the same-solvent strict reciprocal-CG solve. The two stopping criteria answer different numerical questions; report the achieved energy width, the independent energy difference and the elapsed time together. The overlap pass can dominate at small sizes or very tight targets.
