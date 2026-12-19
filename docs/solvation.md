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

## Precision and convergence

| Path | FP32 storage | FP64 operations and controls |
| --- | --- | --- |
| Matrix-free GMRES | Previous normalized Arnoldi columns | Current column, operator application, projections, solution updates and true residual check. An inner restart never signals convergence by itself. |
| PySCF C-PCM, IEF-PCM, layered IEF-PCM and SMD | Cached pair integrals after subtracting atom-centered monopoles | Subtraction, uncached integrals, contractions, boundary solve and energy. Forward and transpose use the same stored map. |
| 3D-RISM OZ DIIS | Differences between mapped fields and normalized residuals | Latest absolute field, Gram sums, coefficients, FFTs, closure, energy and original-equation check. Products of stored residuals use FP32. |

The AO cache defaults to 64 MiB. `ao_cache_mib=0` streams all columns in double precision. Use `fp32_cache=False` for conventional IEF-PCM nuclear derivatives. Spatial SMD is fixed-geometry only. Up to four right-hand sides share a loaded map element; the full cache is never expanded to FP64.

`RismAcceleration.Auto` selects DIIS for OZ with positive mixing and linear updates otherwise. Select `LinearMixing` explicitly to disable history. For H history slots and N site-grid values, compact DIIS uses 8(H+1)N bytes instead of 16HN for the history and anchor, excluding FFT buffers. The scalar functions `oz_periodic_work` and `oz_packing_cycle` default to a numerical shift of 0.25. For an unshifted double-history control, pass `shift=0.0, fp32_history=False`. A shift changes the iteration, not the accepted physical equation. Nonconvergence raises an exception in these scalar functions.
