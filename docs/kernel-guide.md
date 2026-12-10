# Solvation requests and results

Use `SolventKernals::solvate_cpu(molecule)` for a single-threaded aqueous IEFPCM energy. Use a `SolvationRequest` when you need another cavity, a custom solvent, fields for an SCF step, or derivatives. Both interfaces are available in the [public header](../include/SolventKernals/SolventKernals.hpp). See the [build instructions](../README.md) to link the library.

## Request a gradient and a reaction potential

```cpp
#include <SolventKernals/SolventKernals.hpp>

int main() {
    namespace sk = SolventKernals;
    sk::SolvationRequest request;
    request.molecule.atoms = {{1, +1.0, 1.1, {0.0, 0.0, 0.0}},
                              {2, +2.0, 1.4, {3.0, 0.0, 0.0}}};
    request.solvent = sk::solvent_parameters("water");
    request.derivatives = sk::DerivativeLevel::Gradient;
    request.reaction_potential_points = {{1.0, 0.0, 0.0}};

    const auto result = sk::evaluate_cpu(request);
    return result.converged ? 0 : 1;
}
```

An atom's first four fields are its atomic number, source charge (elementary charges), radius (Å), and position (Å). For the example above, `result.gradient` contains one Cartesian energy gradient per atom in eV/Å, and `result.reaction_potential[0]` is the potential at the requested point in eV per positive elementary charge. Query-point ordering is preserved. Energies are in eV. A requested Hessian is a row-major `(3N) × (3N)` Cartesian matrix in eV/Å²; `result.hessian_source` distinguishes the restricted analytic surface formula from gradient finite differences.

## Choose the physical inputs

| Model | Required input or choice |
| --- | --- |
| IEFPCM or COSMO | Supply a molecule and dielectric parameters. The default uses a hard-sphere cavity and a matrix-free boundary solve. Select the 302-point-per-atom SWIG cavity explicitly when comparing to that discretization. |
| SMD | Select a parameterized solvent by name. Electrostatics and the cavity, dispersion, and solvent-structure surface term use separate cavities. Surface geometry and some control operations run on the host. |
| 3D-RISM | Supply solute interactions, solvent sites, and a bulk susceptibility for the **same site model and thermodynamic state**. The standard Ornstein–Zernike solver supports KH and HNC closures. A site preset alone does not supply a molecular liquid response. |

For a fixed external charge representation, `electrostatic_sources` **replaces** the atom-charge and electron-density sources: include the nuclei if the calculation needs them. Alternatively, `electron_density` accepts positive electron-number densities and their integration weights; the library includes the nuclear charges automatically. A gradient with external sources fixed in space excludes the host's basis-set and electronic-density response.

For 3D-RISM in TIP3P water, start from `rism_solvent_parameters("tip3p")`, read an Amber susceptibility with `load_amber_xvv(path)`, and attach it using `apply_amber_xvv(solvent, bulk)`. A [pinned TIP3P XVV input](https://github.com/Valdes-Tresanco-MS/gmx_MMPBSA/blob/b49998a55b8bdbe7ba72310893af240d647a86be/GMXMMPBSA/data/xvv_files/tip3p.xvv) is available from gmx_MMPBSA. For larger grids use the host-initialized Kokkos-FFT route. The explicit `ReferenceFunctional` mode implements a different equation; it is not a substitute for missing bulk data.

For PySCF density grids with negative quadrature weights, the default adapter's positive-weight filter changes the net electronic charge. For fixed-geometry energies and potentials, use the explicit charge-source interface with each nucleus and each signed electronic contribution `q = -density * weight`; explicit sources replace, rather than supplement, the default sources. Their positions stay fixed in a nuclear derivative.

## Where the work runs

`evaluate_cpu(request)` selects the serial implementation even if a Kokkos runtime already exists. For OpenMP or a device backend, initialize Kokkos in the host and use `evaluate(request)`. Kokkos Kernels supplies linear algebra for the continuum solver, and Kokkos-FFT supplies transforms for the Ornstein–Zernike response. The library never starts an MPI job or assigns nodes.

[See a complete Kokkos host](../integration/host-pcm/) or [distribute finite-difference Hessian columns](../integration/host-mpi/).
