# Solvation kernels

## Native calculations

Include [SolventKernals.hpp](../include/SolventKernals/SolventKernals.hpp) or import `solventkernals` in Python. Use `evaluate_cpu(request)` for one serial calculation. In a Kokkos host, initialize once, call `evaluate(request)` for each calculation and finalize after releasing all workspaces. See the [C++ example](../examples/kernel.cpp).

- The default is IEFPCM in water. Set `request.model` to select COSMO, SMD or RISM3D. Native geometry, radii, LJ sigma and grid spacing are in Å. Charges are in e, LJ epsilon and energies in eV. Cartesian gradients are in eV/Å; Hessians are in eV/Å².
- Use `solvent_parameters(name)` for a continuum solvent and `available_solvents()` for names. Intrinsic SMD needs atomic numbers. Its [descriptors](../src/smd_database.hpp) come from the Minnesota solvent descriptor database; [radii](../src/smd_radii.hpp) come from the SMD and COSMO tables in NWChem. The CDS contribution is density independent.
- Set `derivatives` to `DerivativeLevel::Gradient` or `DerivativeLevel::Hessian` in C++. To request reaction potentials, set `reaction_potential_points` in input order. Choose a fixed cavity and grid for a consistent response. Use [HessianPlan](../include/SolventKernals/HessianWork.hpp) when the host distributes individual displacement columns.
- To combine conformers, pass matched gas energies and solution-minus-gas energy shifts in eV to [ConformerEnsemble](../python/solventkernals/ensemble.py). It does not generate geometries.

## Spatial SMD

Use [PreparedSMD](../python/solventkernals/pyscf_surface.py) with a fixed, all-electron PySCF molecule. The [solvent table](../python/solventkernals/_pcm_lengths.py) stores lengths in Å at 298.15 K. Each entry contains a quadrupolar length from the traceless charge second moment about the molecular center of mass, an equivalent sphere radius from the liquid molar volume and the separation of the positive and negative charge centroids. The span uses intrinsic atomic orbital populations from a gas-phase PBE0/6-31G* solvent calculation. These are properties of the selected solvent model, not solute fit parameters.

The area-weighted Coulomb layer defines the surface modes. The solver maps their eigenvalues to wave numbers, evaluates the solvent reflection with finite dipole and quadrupole form factors, and applies it to both IEF operators before factorization. The same operator and its adjoint determine the reaction field. At zero wave number the reflection is (ε − 1)/(ε + 1).

- Use `mf.SMD(env)` or [embed](../python/solventkernals/pyscf_embedding.py) for the total including CDS. Calling `env.kernel(dm)` alone gives only the electrostatic contribution. Do not add CDS to an SMD SCF result.
- For a strict spatial calculation, set `spatial_response=True`. Do not override the card permittivity or combine this with `quadrupole=True`, which selects a distinct spherical approximation. Neither spatial screening nor the tabulated lengths define a mixture rule.
- `scan_smd(gas, names)` returns solution-minus-gas shifts in Hartree, in input order. Spatial responses are solved directly for each distinct card. A positive `check_hartree` permits interpolation only for scalar responses with the same cavity. The check residual is not a guaranteed error bound.
- For a scalar dielectric alone, use `PreparedIEFPCM(mol)`, set `eps`, and attach with `mf.PCM(env)`. Its `iter_dielectrics(values)` shares the fixed surface and integral cache. Call `reset(mol)` after changing geometry or settings.

## Periodic 3D-RISM

Use the full Kokkos-FFT build. Start from a matched pure-liquid Amber XVV and Lennard-Jones parameters for every interacting guest site. A solvent name alone supplies no susceptibility. Prepare energy-only KH requests with a radial susceptibility, unsplit electrostatics, no background correction, no ionic screening and no reaction-potential probes. Both solvent and solute must be neutral. Keep each charge farther from every box face than the short-distance floor plus 2.5 grid spacings; check box and mesh convergence separately.

The following example takes three prepared requests: the guest, one molecule of the liquid with native charges and LJ interactions, and that same solvent molecule with charges zeroed. All three use the same solvent model, temperature and grid. `wca_sites` lists zero-based **solvent** site indices where only repulsion is retained in guest contacts. An empty list keeps full LJ interactions.

```python
import solventkernals as sk

def insertion(guest, full_tag, empty_tag, xvv_path, wca_sites=()):
    bulk = sk.load_amber_xvv(xvv_path)
    for q in (guest, full_tag, empty_tag):
        sk.apply_amber_xvv(q.solvent, bulk)
        q.parallel.backend = sk.ParallelBackend.Kokkos
        q.rism_iteration.stationary_energy = True
        q.rism_iteration.coefficient_limit = 256.0
        q.rism_mixing = 1.0
        q.max_iterations = 1200
        q.convergence_threshold = 1e-6

    full = sk.oz_periodic_work(full_tag)
    empty = sk.oz_periodic_work(empty_tag, wca_sites=wca_sites)
    return sk.oz_solvation_energy(guest, bulk, full.direct_moment,
                                  empty.entropy_volume, wca_sites=wca_sites)
```

In a standalone Python host, call `sk.initialize_parallel()` before the first solve and `sk.finalize_parallel()` in a `finally` block after all solves. The equivalent [C++ entry points](../include/SolventKernals/OzPressure.hpp) use the same arguments.

Store the dimensionless full tag moment and the uncharged tag **entropy volume** (Å³) with the bulk model, mesh and contact selection. Reuse them across guests under those conditions. The signed cubic volume is a different quantity. The energy in eV includes the exterior LJ tail once.

For diagnostics, `oz_packing_cycle` exposes uncharged KH, uncharged PSE-2 and charged KH results, including iteration counts and residuals. The scalar preset uses stationary energies, unit mixing and a DIIS coefficient limit of 256. For electronic density feedback, use `GridRISM(..., periodic=True).insertion_response(bulk, tagged_moment=..., tagged_entropy_volume=...)`. For uncorrected KH fields use `oz_periodic_kh`. Do not interpret an insertion energy correction as a nuclear derivative.

## Analytic nuclear derivatives

Select the entry point by the **energy you differentiate**. The three calls below differentiate the equations at the input geometry without displacements. They require the Python build. The existing `evaluate` / `DerivativeLevel.Hessian` and `HessianPlan` paths retain their numerical Hessian semantics.

### Scalar and spatial SMD with a relaxed density

Use a real, closed-shell all-electron PySCF RHF or RKS calculation, standard SWIG spheres and `fp32_cache=False`. See the [complete example](../README.md#self-consistent-smd-in-pyscf). Rebuild and converge the environment at the desired geometry; do not toggle the cache flag after convergence. With the converged `solution`:

```python
r = env.nuclear_derivatives(solution)  # order=1 returns only energy and gradient
g_solution = r.gradient  # (N,3), Hartree/bohr
H_solution = r.hessian   # (N,N,3,3), Hartree/bohr²
H_cartesian = H_solution.transpose(0, 2, 1, 3).reshape(3*mol.natm, -1)
```

The solution derivatives include AO and surface motion, mode mixing, orbital relaxation and CDS. Subtract corresponding gas derivatives for the solvation contribution. Use this call instead of PySCF's generic scalar PCM Hessian driver. RKS follows the host fixed XC quadrature convention; check convergence of the XC grid separately. The SWIG node coordinates and weights are differentiated. The calculation holds the set of exposed directions fixed locally. Frozen solvents, directional hydroxyl offsets, exterior meshes and the optional spherical quadrupole approximation are outside this path. The dense Hessian workspace grows as O(N × number_of_surface_points²).

### Fixed atomic charges in a continuum

```python
from solventkernals.native_derivatives import native_derivatives

energy, gradient, hessian = native_derivatives(request)
```

Supply a hard-sphere IEFPCM, COSMO or intrinsic SMD request with atomic charges. The dense CPU response uses NumPy and SciPy and returns eV, eV/Å and eV/Å² in shapes scalar, (N,3) and (3N,3N), independent of the request's derivative level. It assumes an unchanged visibility and contact topology. Check conditioning and point-count sensitivity near sphere intersections.

### Periodic 3D-RISM with fixed site parameters

Use the Kokkos KH energy request and solvent-only tags described [above](#periodic-3d-rism). After initializing Kokkos, call:

```python
from solventkernals.oz_derivatives import oz_derivatives

r = oz_derivatives(guest, bulk, model="cycle", wca_sites=wca_sites,
                   tagged_moment=full.direct_moment,
                   tagged_entropy_volume=empty.entropy_volume)
print(r.energy, r.gradient, r.hessian)  # eV, eV/Å, eV/Å²
print(r.closure_residual, r.response_residual)
```

Select `model="kh"` or `model="pc+"` to differentiate the charged state alone; neither requires tags. Use `order=1` for the gradient without the Hessian. Kokkos produces the converged states and susceptibility blocks. The host solves tangent and adjoint equations with NumPy and SciPy ≥1.12. The returned arrays use (N,3) and (3N,3N) in atom-major order. The Hessian needs storage proportional to 3N times the number of site-grid values. Set the nonlinear tolerance on the request; `response_tol` controls the linear solves independently (default 1e−10).

The grid origin, box, susceptibility, site parameters, partial charges and solvent tags are fixed. The response includes the periodic potential, exterior LJ tail and selected pressure terms. It excludes intramolecular forces and charge relaxation. Check grid spacing and translation of the entire solute relative to the mesh: a converged linear response does not eliminate grid artifacts. Avoid geometries exactly at distance floors, contact cutoffs or changes in the active closure and volume branches.

## Repeated C-PCM solves in one SCF

`SurfaceCPCM(mol)` reuses a double-precision Cholesky factor of the scaled
surface matrix for successive densities. The extra storage is 8N² bytes for
N exposed points. If it exceeds `factor_mib` (default 32 MiB), the plan uses
recycled conjugate gradients instead. Set `factor_mib=0` to request that path
explicitly. Both paths check the residual against the original matrix at
the requested tolerance (default 1e−11). A trial solution outside tolerance
is corrected by CG. Call `reset()` when changing the geometry or cavity.

For singly contracted S and shared-exponent SP shells the CPU adapter
evaluates the Gaussian probe integrals once per primitive pair, reusing
the same Boys functions for all Cartesian components. Higher angular
momenta, unmatched P shells and general contractions use the existing
libcint integral engine. Both paths use the same AO cache policy and
surface rule. The choice of linear solver or integral engine does not
change the number of surface points.

### Compact C-PCM for fixed-geometry electronic energies

For a PySCF molecule `mol`, request the compact rule explicitly:

```python
from pyscf import scf
from solventkernals.pyscf_surface import SurfaceCPCM

env = SurfaceCPCM(mol, surface_rule="compact", hydrogen_ng=110)
env.lebedev_order = 23   # 194 directions per non-H sphere
env.eps = 78.39
mf = scf.RHF(mol).PCM(env).run()
```

Omit `hydrogen_ng` to use the same grid on all atoms. This argument is a
**point count**, whereas `lebedev_order` is the quadrature order. The
194/110 preset puts more directions on larger non-H spheres. The number
of active points still depends on geometry and radii. To inspect it, use
`len(env.surface["area"])` after the first solve.

On sphere J the mean-area Gaussian has inverse length
ζ = XI[N] / (R √(4π/N)), where XI is PySCF's Lebedev exponent factor.
The compact rule sets the width of the quintic exposure switch to its
full width at half maximum, 2√(ln 2)/ζ. It retains the SWIG inner-radius
shift and the node-specific Gaussian widths in the surface interaction
matrix. It samples the nuclear and electronic potentials at the nodes
as points, using the same AO integrals for the reverse Fock contraction.
The S/SP path takes the point limit analytically; libcint uses PySCF's
point-probe convention (exponent 10¹⁶ bohr⁻²).

The default `surface_rule="SWIG"` retains PySCF-compatible exposure
and Gaussian potential averaging. Compact and SWIG energies need not
agree at a fixed grid order. Check refinement and angular sensitivity
for new solute classes. This adapter supplies the density response, not
nuclear gradients or Hessians.

### Compact C-PCM in GPU4PySCF

Use the optional GPU adapter directly on the host's CUDA device:

```python
from gpu4pyscf import scf
from solventkernals.gpu_surface import CompactCPCM

env = CompactCPCM(mol, hydrogen_ng=110)
env.lebedev_order = 23
env.eps = 78.39
mf = scf.RHF(mol).PCM(env).run()
```

The adapter was tested with GPU4PySCF 1.9.4, CuPy 13.6.0 and PySCF 2.14.0.
It does not require a CUDA build of the C++ core. The host generates the
compact quadrature once. GPU4PySCF supplies the CUDA surface matrix and
point-potential integrals. CuPy scales the matrix and reuses its FP64
Cholesky factor, checking the relative residual on every solve. The AO
map is FP64 and needs 8 times the number of points times the square of
the AO count in bytes. GPU4PySCF stages this map through pinned host
memory once. If it exceeds `ao_cache_mib` (default 256), the adapter
contracts on the device without caching. The dense matrix and factor
are separate from this limit. Choose a device before building the plan;
reset when changing geometry or quadrature. Use `env.to_cpu()` for a
fresh FP64 CPU plan with matching radii and grid. Only the ground-state
response is supported, not nuclear derivatives.


## Precision and convergence

| Path | FP32 storage | FP64 operations and controls |
| --- | --- | --- |
| Matrix-free GMRES | Previous normalized Arnoldi columns | Current column, operator application, projections, solution updates and true residual check. An inner restart never signals convergence by itself. |
| PySCF C-PCM, IEF-PCM, layered IEF-PCM and SMD | Cached pair integrals after subtracting atom-centered monopoles | Subtraction, uncached integrals, contractions, boundary solve and energy. Forward and transpose use the same stored map. |
| 3D-RISM OZ DIIS | Differences between mapped fields and normalized residuals | Latest absolute field, Gram sums, coefficients, FFTs, closure, energy and original-equation check. Products of stored residuals use FP32. |

The AO cache defaults to 64 MiB. `ao_cache_mib=0` streams all columns in double precision. Use `fp32_cache=False` for conventional IEF-PCM nuclear derivatives. For scalar or spatial SMD nuclear derivatives also use a double-precision map and the response API above. Up to four right-hand sides share a loaded map element; the full cache is never expanded to FP64.

`RismAcceleration.Auto` selects DIIS for OZ with positive mixing and linear updates otherwise. Select `LinearMixing` explicitly to disable history. For H history slots and N site-grid values, compact DIIS uses 8(H+1)N bytes instead of 16HN for the history and anchor, excluding FFT buffers. The scalar functions `oz_periodic_work` and `oz_packing_cycle` default to a numerical shift of 0.25. For an unshifted double-history control, pass `shift=0.0, fp32_history=False`. A shift changes the iteration, not the accepted physical equation. Nonconvergence raises an exception in these scalar functions.
