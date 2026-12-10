# Prepare a solvent response for a family of charge distributions

At a fixed cavity, an electronic-structure driver may update charges many times, or vary the populations of a few fixed density patterns. A Gaussian SWIG COSMO solve is linear in its electrostatic source. This interface replaces repeated surface solves with a quadratic energy and its derivative in *source coordinates*. Unlike a table of individually converged source columns, it also tells the caller how far any linear combination can be from the exact discrete answer.

## Define what may change

The simplest overload accepts a vector of source positions. The coefficient at each position is its charge in elementary charges. Alternatively, `CosmoSourceModes` supplies a matrix $P$: the physical point charges used with coefficient vector $a$ are $Pa$. Columns can be signed and need not be orthogonal or linearly independent. The following two modes describe a fixed background and a charge transfer; even a large transfer preserves net charge.

```cpp
#include <SolventKernals/SolventKernals.hpp>
#include <SolventKernals/CosmoChargeEquilibrium.hpp>

namespace sk = SolventKernals;
namespace rs = sk::research;

sk::SolvationRequest cavity;
cavity.model = sk::ModelKind::COSMO;
cavity.continuum_cavity = sk::ContinuumCavity::SWIG;
cavity.continuum_solver = sk::ContinuumSolver::MatrixFree;
cavity.parallel.backend = sk::ParallelBackend::Serial;
cavity.solvent = sk::solvent_parameters("water");
cavity.molecule.atoms = {{6, 0., 1.8, {0., 0., 0.}}};
rs::CosmoSourceModes modes{
    {{.21, .10, .05}, {.91, -.15, .21}}, 2,
    {.8, 1., .2, -1.}};  // row-major: q1 = .8 + x, q2 = .2 - x
rs::CosmoFamilyOptions options;
options.target_width_eV = 1e-7;
const auto family = rs::build_cosmo_response_family(cavity, modes, options);
if (family.status == rs::CosmoFamilyStatus::TargetReached) {
    const auto value = family.evaluate({1., .16});
    // value.lower_eV, value.upper_eV: polarization energy at this transfer
    // value.potential_eV_per_e[1]: derivative w.r.t. transfer = phi1 - phi2
    // value.potential_error_bound_eV_per_e[1]: error bound on that difference
}
```

The cavity request must be energy-only. Its atoms define the surface; their stored charges are not added to the query. An existing explicit electrostatic source or density is rejected rather than silently combined with the supplied patterns. Query potentials are conjugate to the *source coefficients*, not the potential at arbitrary positions or a nuclear gradient. Changing the cavity, dielectric, positions or patterns invalidates the preparation. A coefficient change does not. A returned family retains only small host matrices and can be queried after Kokkos shuts down.

`target_width_eV` applies to the unit Euclidean ball in the supplied coordinates: a vector $a$ of norm 2 can have up to four times that width. The individual result reports the actual width for that vector. With `RankLimit` or `SubspaceExhausted`, the available wider enclosure can still be used. `NoPositiveMinorant` means the selected Gaussian overlap scale did not produce a positive spectral bound. The interface supplies no window in that case.

## From a surface residual to an entire response matrix

Let $A$ be the normalized, positive-definite Gaussian single layer and $B$ the map from source coefficients to the weighted surface potential. For point-charge patterns this is the Gaussian Coulomb source matrix times $P$. Let $K$ include the positive dielectric and unit conversion factors and the factor of one half. The exact polarization energy matrix is $E=-K B^T A^{-1}B$.

For **any** trial map $X$, set $R=B-AX$. The variational upper matrix and an error majorant are

$$
 U=K(X^TAX-X^TB-B^TX),\qquad W=(K/\mu)R^TR.
$$

The [geometry-specific Fourier bound](cosmo-energy-bound.md) supplies $0<\mu\le\lambda_{\min}(A)$. Completing the square gives $U-E=KR^TA^{-1}R$, hence $0\preceq U-E\preceq W$. In particular, $a^T(U-W)a\le E(a)\le a^TUa$. This is an ordering of quadratic forms, not of individual off-diagonal elements. Differentiating the trial energy gives the conservative response $2Ua$. For **any** transfer direction $d$, the error in its conjugate potential obeys

$$
 |2d^T(U-E)a|\le 2\sqrt{(d^TWd)(a^TWa)} .
$$

Taking $d$ to be a coordinate axis gives the reported component bounds. A small energy error alone would not establish this result.

**How the space is built.** Starting at $X=0$, diagonalize the small residual Gram $R^TR$. Map the leading unresolved source combinations back to the surface and expand the trial space in these directions. Up to eight directions share one Gaussian-pair traversal. Two passes of $A$-orthogonalization against previously accepted directions implement the Galerkin update. Directions with already small residuals are not expanded merely because the corresponding source exists. Rank counts boundary directions; it need not be smaller than the number of source coefficients. The full $N\times N$ Coulomb matrix is never stored.

Before accepting a uniform width (or returning at the rank limit), reapply the actual surface operator to $X$. A Gershgorin upper bound in the rotated Gram basis bounds the largest squared residual. A thin QR of the final **residual itself** yields a small triangular factor for evaluating widths stably when charges cancel. Setup retains $O(N(m+r)+m^2)$ values for $N$ active surface points, $m$ source modes and $r$ trial directions. Pair actions cost quadratic work in $N$. Once built, a query costs $O(m^2)$ and no boundary work. On Kokkos the pair kernels and spectral-floor traversal run in its execution space; the small-mode algebra and basis orthogonalization run on the host. The bounds are exact-arithmetic statements evaluated in binary64, not directed-rounding interval arithmetic.

## Bound a relaxed charge model, not just a trial charge

Consider a host with fixed geometry, conserved-charge modes $(1,x)$, and quadratic energy $c+h^Tx+x^TJx/2$. Adding both solvent endpoint matrices produces two *total* quadratic functions $L(x)\le F(x)\le H(x)$, including the fixed-background constant and its cross terms. The host supplies $c,h,J$; this API does not approximate an arbitrary electronic SCF functional by a quadratic.

```cpp
rs::QuadraticChargeHost host{3.25, {-1.25}, {7.0}};
const auto eq = rs::equilibrate_cosmo_charges(family, host);
if (eq.stable) {
    const auto& s = *eq.stable;
    // s.coefficients[0]: upper-model minimizer, in the charge-transfer coordinate
    // s.coefficient_error_radius: maximum Euclidean distance to the true minimizer
    // s.lower_eV, s.upper_eV, s.width_eV: relaxed TOTAL energy, not just solvent energy
}
```

* **Stable.** A positive lower bound $\ell$ on the lowest curvature of $L$ makes the exact model strongly convex. Two small linear systems determine the envelope minima. For the upper trial $x_H$, the true relaxed energy lies between $\min L$ and $H(x_H)$, and $\|x_H-x_*\|\le\sqrt{2[H(x_H)-\min L]/\ell}$. The code computes the width without subtracting large total energies. An additive gas-phase energy offset does not change it.
* **NegativeCurvature.** The upper total Hessian has a direction with strictly negative Rayleigh quotient. The same direction is necessarily downhill in curvature for the exact quadratic model: the unconstrained transfer energy is unbounded below. The result provides that direction and its upper curvature. Models with explicit charge saturation require a different minimization.
* **Inconclusive.** The lower Hessian does not establish stability and the upper Hessian supplies no strict negative witness. Singular and near-zero curvature are not labeled as instability. Tightening the solvent response may separate a physical soft mode from an overly wide enclosure.

Run `SolventKernals_charge_stability` for a one-dimensional, charge-conserving example. It selects trial hardnesses from the coarse bracket, refines an unresolved case, and only then compares the result to independently evaluated dense COSMO energies. [Test cases](../tests/cosmo_charge_equilibrium.cpp) include noncommuting matrix corrections, exact zero curvature and invariance of the width under a 10¹⁵ eV energy shift. For where this differs from earlier work, see the [literature comparison](response-operator-prior-art.md); for cost and errors, see the [measurements](prepared-response-results.md).
