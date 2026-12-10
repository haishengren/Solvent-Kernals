# Response-free translation subspaces for a fixed-grid 3D-RISM Hessian

A full Cartesian OZ Hessian requires two converged gradient calculations for each of the 3N Cartesian coordinates. These calculations use the same susceptibility, explicit grid centre, cell spacing, and dimensions. They do not use the same solute potential. To reuse liquid structure without substituting approximate forces, select:

```cpp
request.derivatives = SolventKernals::DerivativeLevel::Hessian;
request.rism_iteration.acceleration = SolventKernals::RismAcceleration::DIIS;
request.rism_iteration.hessian_seed = SolventKernals::RismHessianSeed::ProjectedClosure;
auto result = SolventKernals::evaluate(request);
```

The default is still independent initialization. The option is implemented for the full, rank-local OZ Hessian with serial or Kokkos execution; it does not share fields between processes, separate requests, or the independent gradient calls made by a host's Hessian-column API.

## The field transported and the one recomputed

Let γ = h − c, using the **total** direct correlation. Define b = −u/(kBT). The HNC excess closure is f(t) = expm1(t); KH uses that exponential for t < 0 and t otherwise. A converged state obeys c = f(b + γ) − γ. The positive displacement starts from γ₀, the converged central indirect field. After reconverging at +δ, the negative displacement starts from γ̂₋ = γ₀ + (γ₀ − γ₊). Each new geometry evaluates its own b, then initializes its direct field as

```
c_seed = f(b_new + γ_predicted) − γ_predicted.
```

On the KH linear branch this reduces to b_new; in a highly depleted core it approaches −1 − γ_predicted. For a smooth branch the central prediction for γ₊ has first-order error in δ, and its reflected prediction for γ₋ has second-order error. These are initial-field estimates, not a higher-order finite-difference Hessian. Where the closure or the distance floor changes branch, the scaling need not hold.

For a fixed susceptibility and the same total solute charge, the discrete OZ map from total c to h is affine (the optional uniform k=0 term is unchanged). Consequently the extrapolated γ is the exact difference of h and c at an **affine direct-field predictor**. Reapplying the closure is equivalent to its first unit-mixing Picard update, without an extra FFT. A DIIS history is never copied: DIIS starts fresh for each displaced geometry and tests its own unmixed defect. Therefore this initialization need not give the same iteration sequence as taking one full DIIS iteration from the direct-field predictor.

If the long-range split is active, the workspace records total c after restoration, and subtracts c_lr at the **new** geometry after prediction. The base field is reused across directions; the positive field is reused only for its negative partner. Each retained field contains one double per site and grid point. The closure-transported and direct-reflection modes retain two fields; the direct-copy mode retains one, independent initialization none. The Kokkos implementation retains them in its execution space.

## Fit two or three exact OZ response directions without another FFT

The full response on this grid is h = Xc + k, where X is the periodic matrix of site convolutions and k is a site-wise constant. A cyclic lattice shift T along the displaced Cartesian axis commutes with X. Thus when applied to a converged pair (c₀,γ₀), both D₁ = (T−T⁻¹)/2 and D₂ = (T+T⁻¹)/2−I give exact response directions (dc,dγ), with dγ = (X−I)dc. This is a property of the discrete convolution. It does not assume that moving one atom rigidly translates the liquid. At the negative displacement, a third direction is available: the actual positive-minus-central field pair, divided by δ/grid spacing. The two or three directions span a small subspace of the **full** grid.

At the affine starting pair (ĉ,γ̂), compute the actual new-geometry residual r = f(b_new+γ̂)−γ̂−ĉ and the tangent columns Jⱼ = [f′(b_new+γ̂)−1]dγⱼ − dcⱼ. Minimize the linearized sum of squared defects by solving the 2×2 or 3×3 system (JᵀJ + λI)a = −Jᵀr, with λ = 10⁻¹² max diag(JᵀJ). Evaluate the nonlinear residual on (ĉ + Σaⱼ dcⱼ, γ̂ + Σaⱼ dγⱼ). Both fields remain an affine OZ response pair, so even this nonlinear check requires no FFT. Accept the pair only if its maximum absolute defect is no larger than the unprojected pair's; otherwise use the unprojected pair. Reapply the physical closure as above, then run the normal solve to convergence. The safeguard compares the *pre-Picard* pair; it is not a guarantee that all subsequent residuals decrease.

`ProjectedClosure` retains four fields (c and γ for the centre and +δ), independent of the number of atoms or coordinates. The implementation uses one Kokkos reduction for the Gram matrix, right-hand side and initial maximum defect, and one reduction for the nonlinear check. The small fit runs on the host; no grid field is transferred there for the fit. The extra sweeps and synchronization can cost more than the nonlinear iterations they save, especially on a GPU or a small grid. `rism_hessian_projected_starts` counts accepted projections; every displaced solve must still meet its original tolerance.

## Prior art and comparison

Luchko et al. already extrapolated the **direct** correlation in Amber molecular dynamics, including a two-point linear prediction. The `ReflectDirect` baseline is that same algebra on a symmetric displacement stencil. See [Three-dimensional molecular theory of solvation coupled with molecular dynamics in Amber](https://pmc.ncbi.nlm.nih.gov/articles/PMC2861832/) §2.3.1. The narrower hypothesis tested here is whether refitting lattice-translation response directions against the new solute potential and reapplying the closure reduce work beyond direct-field extrapolation. The literature and code comparison is in the [method survey](research-method-survey.md). It does not change the susceptibility, closure equation, free-energy functional, or the finite-difference order.

The optional [comparison driver](../tools/benchmark_oz_stencil.py) times complete converged Hessians with the same DIIS(8), unit mixing, and 10⁻¹⁰ maximum closure defect. It checks every Hessian entry against a separate 10⁻¹² independent calculation. It compares five strategies in rotating order: independent, direct-copy, direct-reflection, closure transport without a fit, and projected closure. For an incremental gain, compare the projected method to direct reflection and unprojected closure transport, not just to cold starts.

```sh
python3 tools/benchmark_oz_stencil.py --binary "$BUILD/libsolvent_rism_oz_demo" \
  --tip3p "$TIP3P_XVV" --spc "$SPC_XVV" --threads 4 --grid 20 --samples 5 \
  --output oz-stencil-cpu.json
```

Each recorded solve includes the central geometry, all six displaced gradients of one probe, response/closure iterations, final exported observables and Hessian assembly. The staged driver creates the FFT plans during setup and performs one unmeasured warm-up. For more than one solute atom the [regression fixture](../tests/oz_stencil_transport.cpp) additionally checks gradients, potentials, every Hessian element and reuse after a workspace restart, for both KH and HNC. The two iteration counters in the result sum over the positive and negative displacements separately; `result.iterations` and `result.residual` continue to describe the central solve.

The timed solutes are single model probes in homogeneous bulk water. In the continuum, rigid translation of a lone probe leaves its solvation energy unchanged. The nonzero positional Hessians here measure the fixed grid's dependence on probe position. Agreement with the tighter solve tests the initializer at the same discretization; it does not establish accuracy for molecular vibrational frequencies.
