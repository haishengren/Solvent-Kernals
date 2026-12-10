# 3D-RISM Hessian actions from one converged solvent distribution

To follow a vibrational direction or apply a Hessian inside an eigensolver, the host needs $Hv$, not every element of $H$. `OzLinearResponse` converges the solvent once at the unperturbed geometry. Each call then differentiates the closure in the specified **combined displacement of all atoms**. The result contains the change of each atomic gradient along that direction. No nonlinear solve at a displaced geometry, finite-difference step or $3N\times3N$ matrix is needed.

```cpp
#include <SolventKernals/OzLinearResponse.hpp>

namespace sk = SolventKernals::research;
// q already describes the molecule, grid and bulk susceptibility for an OZ solve.
sk::OzLinearResponse solvent(q);
std::vector<libsolvent::Vec3> v(q.molecule.atoms.size());
v[0].x = 1.0;
auto hv = solvent.apply(v);                // Hessian column for the first atom's x coordinate
auto base_energy = solvent.base().energy;  // eV; no additional calculation
```

For a dimensionless direction the returned vector has units eV/Å². Keep the plan for subsequent directions at the same geometry. A coordinate basis gives the full, **unsymmetrized** Hessian column by column. The independent Hessian in `solve(request)` retains its existing displaced-gradient implementation. Individual plans own their workspaces and must not be used concurrently. Select the serial backend for a small standalone problem; a host-initialized Kokkos backend uses the original batched FFT plans and keeps the iterative vectors in its execution space.

## The same physical derivative, a smaller symmetric problem

Write $b=-u/(k_BT)$, $h=\chi c+k_0$, $g=1+h$ at convergence and let $A$ be diagonal with the slope of the closure. For HNC the slope is $g$; for KH it is $\min(g,1)$. A dot denotes a directional derivative with respect to the solute coordinates. The bulk and fixed-charge $k_0$ term do not vary, so

$$
\dot h=\chi\dot c,\qquad \dot g=A(\dot b+\dot h-\dot c),\qquad
[A+(I-A)\chi]\dot c=q,\quad q=A\dot b.
$$

These response equations and the contraction of the distribution derivative with the solute–solvent force are established: see [Hirata, §3.1, Eqs. 24–30](https://pmc.ncbi.nlm.nih.gov/articles/PMC10647392/). The computational change here is to solve for a **signed, square-root-scaled correction** to $q$, not to iterate the full unsymmetric direct-correlation equation.

Let $R_{ii}=\rho_i$ be the bulk site densities, $T=R^{1/2}\chi R^{-1/2}$, $W=\sqrt{|I-A|}$, and $J=\operatorname{sign}(I-A)$ on the active entries $A_{ii}\ne1$. The supplied susceptibility obeys $R\chi=\chi^T R$ on the periodic grid, including reversal of spatial offsets in cross-site kernels. Thus $T$ is self-adjoint. Substituting $R^{1/2}\dot c=R^{1/2}q+Wy$ into the preceding equation gives

$$
(JA+WTW)y=-W(T-I)R^{1/2}q .
$$

To see the reduction, write the unscaled operator as $I+(I-A)(\chi-I)$ and note $I-A=JW^2$. Substitution, followed by division of the *equation* by $JW$ on active entries, gives $J+W(T-I)W=JA+WTW$. The implementation only multiplies by $W$; it does not divide a field value by a near-zero contrast.

- **KH:** on the entire enhanced branch $A_{ii}=1$ and $\dot c_i=q_i$ exactly. These field entries are eliminated from all Krylov vectors. The FFT still runs on the full physical grid.
- **HNC:** sites with $g>1$ contribute a negative signature. MINRES handles the symmetric indefinite system without assuming that the bulk response or the reduced matrix is positive definite. Outside a hard core, $0<g<1$ sites also contribute to the response.
- **Bulk data:** the core checks density-weighted reciprocity. The [Amber XVV importer](../src/rism_xvv.cpp) already projects bounded roundoff in imported site pairs onto reciprocity. The tangent uses exactly the same imported kernel as the nonlinear solve, without further averaging. Site multiplicities are already in the imported densities and response.
- **Stopping:** the scalar MINRES residual estimate only triggers a check. Reconstruct $\dot c$, reapply the original $\chi$, and require $\|R^{1/2}(\chi\dot c-\dot g)\|_2/\|R^{1/2}q\|_2$ to meet the requested tolerance. A zero right-hand side needs no linear solve. A singular or insufficiently converged tangent is never returned as a successful action.

The KH closure is continuously differentiable at its branch switch, so its first field derivative exists there. In a hard core the closure-based $\dot g=q+A(\dot h-\dot c)$ avoids multiplying a residual-sized error in $\chi\dot c$ by a very large repulsive force. The final result contracts both terms of the differentiated gradient, $\sum_{i,k}\rho_i\Delta V[\dot g_{ik}\nabla_R u_{ik}+ g_{ik}(\nabla_R^2u_{ik})v]$. Cartesian Coulomb and Lennard–Jones derivatives are analytical. The grid, site parameters, explicit ESP points and electronic quadrature are held fixed. Atomic charges (or nuclear charges for explicit densities) and Lennard–Jones centres move with their atoms.

For a comparison on the same physical equation set `options.solver = sk::OzTangentSolver::DirectDIIS`. This applies the full-space unsymmetric map with the base problem's mixing and DIIS history controls and the same original-equation stopping test. This alternative can be faster when nearly all cells remain active or when the sign matrix is indefinite. The signed solver uses seven short-recurrence vectors of active-set size; full fields for the FFT, closure data and the retained base workspace are still needed.

## What the small-molecule comparison establishes

The [five-mode benchmark](../tools/benchmark_oz_linear_response.py) compares complete 6 × 6 Hessians for the same two-site solute, not artificially translated single probes. Each run includes the central solve, FFT plan setup and six actions or twelve displaced gradients. The signed and direct-DIIS solvers converge the tangent to a weighted relative residual of 10⁻¹⁰; nonlinear solves have an absolute maximum closure defect of 10⁻¹¹. These different residuals have different meanings. The comparison checks all 36 matrix elements, not the equivalence of the tolerance numbers. Fixed-grid coordinates, charges and LJ parameters are in the [test driver](../tests/oz_linear_response.cpp).

On an Apple M3 Pro with **Kokkos Serial**, a 20³ grid at 1 Å spacing and the pinned [TIP3P and SPC XVV inputs](reference_inputs.md#tip3p-and-spc-bulk-susceptibilities) gave the following medians [over five rotated, warmed runs](../benchmarks/oz-linear-response/m3pro-serial.json). Counted convolutions below exclude the common central nonlinear solve.

| Bulk, closure | Active / total site-grid entries | Signed MINRES: time / convolutions | Direct tangent DIIS: time / convolutions | Best median among three displaced initializers |
|---|---:|---:|---:|---:|
| TIP3P, KH | 8,156 / 16,000 | 68.79 ms / 321 | 164.37 ms / 558 | 211.85 ms (projected closure) |
| SPC, HNC | 16,000 / 16,000 | 63.78 ms / 348 | 48.80 ms / 168 | 71.87 ms (closure transport) |

Use signed MINRES first for the measured KH case. In the HNC case the direct tangent needed less than half as many convolutions and was faster. The maximum signed-versus-direct tangent difference was $4.61\times10^{-11}$ eV/Å²; the largest difference from any displaced Hessian at step $2\times10^{-4}$ Å was $2.12\times10^{-7}$ eV/Å². The finite-difference and iterative errors are both present in that last comparison.

**One direction instead of a full matrix.** With $v=[(0.53,-0.38,0.26),(-0.21,0.42,0.17)]$, a displacement reference needs exactly two gradient solves and **no central solve**. In [six rotated single-direction runs](../benchmarks/oz-linear-response/m3pro-action.json), the TIP3P/KH signed solver took 36.93 ms including plan construction, compared with 60.18 ms for the two gradients; the action alone on the prepared plan took 6.59 ms. For SPC/HNC the corresponding totals were 18.22 ms (signed), 15.06 ms (direct tangent DIIS) and 17.54 ms (two gradients). The direct-DIIS action on a prepared HNC plan took 6.30 ms. A new plan per isolated HNC direction therefore did not pay for signed MINRES in this case. With either closure the largest difference from the displaced action was below $7.24\times10^{-8}$ eV/Å². Pass `--observable action --samples 6` to the same benchmark driver to repeat this comparison.

A separate unequal-density, spatially asymmetric two-site susceptibility test uses combined nontrivial directions and independent gradient solves. Decreasing the step from 0.002 to 0.0005 to 0.000125 Å reduced the maximum action difference from $6.81\times10^{-6}$ to $4.26\times10^{-7}$ to $2.66\times10^{-8}$ eV/Å². The test also checks bilinear reciprocity, superposition, a scalar second difference of the free energy, both signs of the HNC contrast, the exact all-unit-slope case, a nonzero constant $k_0$ correction, and iteration-limit failure.

```sh
# B is the selected CMake build. For the four-core OpenMP configuration:
python3 tools/benchmark_oz_linear_response.py \
  --binary "$B/SolventKernals_oz_linear_response" \
  --tip3p "$TIP3P_XVV" --spc "$SPC_XVV" --space OpenMP --threads 4 \
  --grid 20 --samples 5 --output oz-hessian.json
```

**Scope.** The plan accepts single-worker, finite-periodic, unsplit OZ calculations with the KH or HNC closure, including position-independent finite-box charge corrections. Explicit neutral and ionic long-range splits are currently rejected. At the solute–site distance clamp the derivative of the potential has a kink, so a coupled grid point exactly on the boundary causes an error. These actions differentiate the specified discrete solvent functional with fixed source charges; a quantum-chemistry host must add its electronic response and other Hessian contributions separately.
