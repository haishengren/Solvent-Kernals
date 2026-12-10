# Solving the SWIG primal and response equations together

A fixed-geometry IEFPCM energy requires one Gaussian single-layer solve; a gradient or sampled reaction potential also requires its adjoint. Both equations can use **the same symmetric positive-definite operator on exposed points**, even though the full SWIG collocation matrix is nonsymmetric. In this experimental path a single pass over Gaussian surface pairs advances two independent conjugate-gradient recurrences. The dielectric primal and adjoint still use the existing GMRES solver.

```cpp
request.continuum_solver = SolventKernals::ContinuumSolver::MatrixFree;
request.continuum_cavity = SolventKernals::ContinuumCavity::SWIG;
request.swig.reciprocal_cg = true;
request.swig.reference_sphere = true;  // optional reference-sphere preconditioner
```

These flags select a numerical method, not another solvent model. The serial CPU entry point still needs no Kokkos runtime. In a host-initialized Kokkos build the compact fields and Gaussian actions reside in the selected execution space. Each worker operates on one complete surface. Leave both flags off for the original restarted-GMRES path.

## Why the same operator serves both solves

Let $F_i\in[0,1]$ denote exposure, $c_i=\zeta_i\sqrt{2/\pi}>0$ the Gaussian self interaction, $G_{ij}$ the symmetric two-Gaussian Coulomb interaction (including $G_{ii}=c_i$), and $S'$ the collocation single layer in the finite amplitude coordinates: $S'_{ii}=c_i$ and $S'_{ij}=G_{ij}F_j$ off the diagonal. For surface source potential $V$, the original equations are

$$
S'u=y,\quad q=Fu,\qquad (S')^Tz=FV.
$$

On the set $I=\{i:F_i>0\}$, set $L_i=\sqrt{F_i}/\sqrt{c_i}$. Use

$$
A=\operatorname{diag}(1-F)+LGL,\qquad
Ax=Ly,\qquad Aw=LV.
$$

Here $A_{ii}=1$ exactly, and off the diagonal $A_{ij}=L_iG_{ij}L_j$. The Gaussian Coulomb Gram form is nonnegative: in Fourier space it is the integral of the squared modulus of a linear combination of Gaussian densities against $4\pi/k^2$. The diagonal term penalizes any component with $F_i<1$; if the remaining fully exposed Gaussian densities are linearly independent, $A$ is positive definite. CG checks its curvature. The full matrix `A` is never formed; the square roots here are scalar.

Recover $q_i=L_i x_i$, $z_i=L_i w_i$ on $I$; both are exactly zero outside $I$. Compute the full amplitude from its original row,

$$
u_i=\frac{y_i-\sum_{j\in I,j\ne i}G_{ij}q_j}{c_i}.
$$

This formula works for both buried points and arbitrarily small positive exposures; it never divides by $F_i$ or $\sqrt{F_i}$. Eliminating a zero exposure here does not delete the corresponding point from the geometry or from the gradient. The ordinary fixed-grid gradient contracts the recovered amplitudes and charges, not derivatives of the square root of the exposure.

## Why the second right-hand side can be small

For dielectric contrast $f=(\epsilon-1)/(\epsilon+1)$ and the IEFPCM double-layer matrix $M=I-fB/(2\pi)$, the code's source operator is $(1-f)I-M$. Thus

$$
y+V=(1-f)M^{-1}V.
$$

Near the conducting limit, $y$ is close to $-V$ when $M^{-1}V$ is bounded. Instead of casting the adjoint as a second unrelated solve, project $b_2=LV$ onto $b_1=Ly$:

$$
\theta=\frac{b_1^T b_2}{b_1^T b_1},\qquad
A d=b_2-\theta b_1,\qquad w=\theta x+d.
$$

The implementation scales the two physical right-hand sides separately before the projection and restores their units on output. A zero first right-hand side sets $\theta=0$. The two searches have independent step lengths, stop independently, and do not invert a two-by-two residual Gram matrix. In exact arithmetic the correction vanishes for proportional right-hand sides. A finite-tolerance dielectric solve may leave a nonzero correction even at very large $\epsilon$. In COSMO, $y=-V$ and the existing identity $z=-q$ already removes the second solve.

The transformed residual is a **trigger** for a check, not the acceptance criterion. The check explicitly applies both original full-grid operators to the returned amplitudes and adjoint charges, using the original Gaussian kernel. Each applicable residual is divided by the original right-hand-side norm (with the same $10^{-14}$ floor as GMRES). Failure tightens the transformed trigger or reports nonconvergence at the iteration limit. The returned `residual` is the largest original-system residual across all linear solves. `iterations` counts scalar Krylov steps, not fused pair traversals.

## What the isolated sphere provides

With the same 302 Lebedev directions and weights on each atom, the Gaussian exponents scale as $1/R$, and the entire isolated, fully exposed single-layer kernel, including its diagonal, scales as $1/R$. After the self normalization above, its matrix $C$ is independent of radius. One 302-by-302 inverse is therefore sufficient for all atoms. With $W=\operatorname{diag}(\sqrt F)$ the exact active diagonal block on one atom is $I-F+WCW$. The preconditioner **applies** $I-F+WC^{-1}W$, rather than asserting it is the inverse of a partly buried block. It is positive definite on the active subspace, equals the exact inverse for a fully exposed isolated atom and approaches the identity on buried directions. Off-atom interactions always remain in the actual operator and residual.

The Kokkos path packs both components for every atom as columns of a common matrix and uses Kokkos Kernels GEMM for the shared sphere inverse. The first invocation constructs the geometry-independent table on the host. Later calls reuse it, but still prepare the active map and workspace for the current surface. The all-pair operator remains quadratic in the number of active sites; each complete certificate also evaluates active sources on the full surface. No approximation to the Green function, geometry or solvent parameters is introduced.

## How to distinguish the savings

`SolventKernals_swig_reciprocal` with no arguments compares gradients, energies and potentials to independent dense LU and checks coordinate and charge finite differences. Its timing mode runs one warm-up followed by one timed full calculation:

```sh
SolventKernals_swig_reciprocal --bench gmres         2 4 78.3553 gradient
SolventKernals_swig_reciprocal --bench separate      2 4 78.3553 gradient
SolventKernals_swig_reciprocal --bench paired        2 4 78.3553 gradient
SolventKernals_swig_reciprocal --bench paired-sphere 2 4 78.3553 gradient
```

Here `2` is the number of water molecules and `4` the requested CPU threads. `separate` uses the same transformed operator, projected right-hand sides and independent CG recurrences as `paired`, but traverses surface pairs twice when both directions are active. Thus the separate/paired comparison isolates traversal fusion; paired/paired-sphere isolates preconditioning. `cg_traversals` counts actual compact-operator evaluations, not expected speedup. `relative_remainder` is the norm of the projected second right-hand side divided by the norm of the original transformed second right-hand side. For an energy-only or COSMO request there is no second solve to fuse.
