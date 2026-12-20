# SolventKernals

SolventKernals is a C++20 library for computing the solvent response to a molecular geometry and an electrostatic source. Choose a continuum model (IEFPCM, COSMO, or SMD) or a site-resolved liquid model (3D-RISM). A quantum chemistry program supplies the density and runs its own SCF cycle; the library returns the energy, requested derivatives, and reaction potential at points chosen by the caller.

## Build and run on a CPU

You need a C++20 compiler, CMake 3.24 or later, Ninja, and the single- and double-precision FFTW development libraries. On first configuration, CPM fetches [Kokkos 5.3.1, Kokkos Kernels 5.3.1, and Kokkos-FFT 2.0.0](cmake/cpm-package-lock.cmake) at their locked commits. To reuse downloaded sources across builds, set `CPM_SOURCE_CACHE` to a persistent directory.

```sh
cd Solvent-Kernals  # source directory
cmake --preset cpu
cmake --build --preset cpu --parallel
ctest --test-dir build/SolventKernals/cpu --output-on-failure
cmake --install build/SolventKernals/cpu --prefix "$PWD/build/install"
```

The `cpu` preset builds the serial Kokkos execution space. Use `kokkos-openmp` for a multicore CPU; `cmake --list-presets` shows the CUDA, HIP, and SYCL configurations. Each accelerator build needs its own compiler and FFT backend.

## Compute a polarization energy

For a standalone C++ calculation, pass a molecule to `solvate_cpu`. The example computes aqueous IEFPCM polarization for two model point charges 3 Å apart. No Kokkos initialization is needed for this single-threaded API.

```cpp
#include <SolventKernals/SolventKernals.hpp>
#include <iostream>

int main() {
    namespace sk = SolventKernals;
    sk::Molecule molecule;
    // Atomic number, charge (e), cavity radius (Å), position (Å)
    molecule.atoms = {{1, +1.0, 1.5, {0.0, 0.0, 0.0}},
                      {1, -1.0, 1.5, {3.0, 0.0, 0.0}}};
    const auto result = sk::solvate_cpu(molecule);
    std::cout << result.energy << " eV\n";
}
```

In the host's CMake project, link the installed target. Configure the project with the installation directory on `CMAKE_PREFIX_PATH`.

```cmake
find_package(SolventKernals 0.2 CONFIG REQUIRED)
add_executable(my_qc main.cpp)
target_link_libraries(my_qc PRIVATE SolventKernals::SolventKernals)
```

For custom solvent parameters, gradients, or reaction-potential samples, build a `SolvationRequest` and call `evaluate_cpu(request)`. For a production-size 3D-RISM grid on a CPU, initialize Kokkos in the host and call `evaluate(request)` to use FFTW via Kokkos-FFT; the standalone serial reference uses a direct response. See [model inputs and units](docs/solvation.md).

## Use Python

With Python and its development headers installed, enable the optional bindings for the same interpreter you use to run the calculation:

```sh
cmake --preset cpu -DLIBSOLVENT_BUILD_PYTHON=ON -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build --preset cpu --target _libsolvent
export PYTHONPATH="$PWD/build/SolventKernals/cpu/python${PYTHONPATH:+:$PYTHONPATH}"
```

```python
import solventkernals as sk

result = sk.solvate_cpu([[0, 0, 0], [3, 0, 0]], [1, -1], radii=[1.5, 1.5])
print(result.energy)  # eV
```

## Choose a solvent response

| Calculation | Entry point | Required inputs |
| --- | --- | --- |
| IEFPCM, COSMO or conventional SMD | `solvate_cpu` or `evaluate` | Geometry, electrostatic source, solvent; include atomic numbers for intrinsic SMD radii |
| Fixed-geometry C-PCM | [SurfaceCPCM or CompactCPCM](docs/solvation.md#compact-c-pcm-for-fixed-geometry-electronic-energies) | PySCF on CPU, optional GPU4PySCF on CUDA |
| Spatial SMD energies | `PreparedSMD` or `scan_smd` | PySCF molecule and pure solvent name |
| Periodic 3D-RISM insertion energy | `oz_solvation_energy` | Neutral guest, LJ parameters, matched radial XVV and two solvent tags |
| Analytic SCF gradient and Hessian | `env.nuclear_derivatives(solution)` | Scalar or spatial SMD, closed-shell PySCF solution, double AO map |
| Analytic fixed-charge gradient and Hessian | `native_derivatives` / `oz_derivatives` | Hard-sphere continuum request / periodic KH request with matching XVV |
| Site fields or derivatives | `evaluate` with `RISM3D` | Bulk susceptibility, solvent sites and a complete solute request |

Native energies are in eV, positions in Å and charges in elementary charge units. PySCF uses atomic units. The spatial correction requires an AO density and the prepared SWIG surface. A native point-charge SMD calculation does not select it.

### Self-consistent SMD in PySCF

Install PySCF, NumPy and SciPy in the same Python environment as the extension.

```python
from pyscf import gto, scf
from solventkernals.pyscf_surface import PreparedSMD, scan_smd

mol = gto.M(atom="O 0 0 0; H .75716 0 .58626; H -.75716 0 .58626",
            basis="6-31g*", verbose=0)
gas = scf.RHF(mol).run()
env = PreparedSMD(mol, "acetone", spatial_response=True, fp32_cache=False)
env.lebedev_order = 17
solution = gas.copy().SMD(env).run(dm0=gas.make_rdm1())
print(solution.e_tot - gas.e_tot)  # Hartree, including CDS once

response = env.nuclear_derivatives(solution)  # relaxed solution, including CDS
solvation_gradient = response.gradient - gas.nuc_grad_method().kernel()
solvation_hessian = response.hessian - gas.Hessian().kernel()

for point in scan_smd(gas, ["benzene", "dmso"], lebedev_order=17):
    print(point.solvent, point.delta_hartree)
```

By default, prepared SMD uses spatial screening for 48 tabulated pure liquids at 298.15 K and conventional scalar screening otherwise. Check `env.spatial_response`, or pass `True` to reject missing data. Use `spatial_response=False` for conventional SMD. Identical cavities in a scan share their AO cache and surface modes, not their converged densities.

### Periodic 3D-RISM

For **one compact neutral guest in a pure neutral liquid**, use `oz_solvation_energy` for PSE-2 packing and KH charging. Prepare the two solvent tags once per liquid and contact protocol. See [how to prepare the request and tags](docs/solvation.md#periodic-3d-rism). Ordinary field evaluations do not apply a scalar pressure correction.

## Analytic nuclear derivatives

The [derivative guide](docs/solvation.md#analytic-nuclear-derivatives) shows how to request the analytic gradient and full Hessian, including the periodic pressure and packing corrections. Use the dedicated Python entry points for analytic response. The existing C++ displacement plans and their Python bindings still provide numerical Hessians.

## Mixed precision

- Matrix-free IEFPCM, COSMO and SMD GMRES keep the current vector in FP64 and save older basis columns in FP32. Acceptance uses the original FP64 residual.
- PySCF surface adapters store only the AO integral remainder in FP32. Use `fp32_cache=False` for the full map.
- OZ DIIS stores field increments and normalized defects in FP32. The periodic scalar APIs accept `fp32_history=False` for a double-precision control.

Rebuild clients and bindings together when upgrading. See [precision controls and limits](docs/solvation.md#precision-and-convergence) for details.

## Embed in a parallel host

- **One OpenMP or accelerator process:** the host initializes Kokkos once and calls `evaluate(request)` in that execution space. The [standalone CMake host](integration/host-pcm/) compares a nuclear-source IEFPCM energy and gradient with PySCF.
- **Multiple worker processes:** distribute independent requests, or use `HessianPlan` to assign individual columns of one finite-difference Hessian. [The MPI host example](integration/host-mpi/) computes each column on its assigned worker and assembles the matrix by column ID. Only the example links MPI; placement, communication, and scheduling belong to the host. This does not distribute a single PCM linear solve or a 3D FFT across nodes.

## License

SolventKernals is distributed under the [GNU Lesser General Public License, version 2.1](LICENSE). Bundled quadrature data have a separate [IntegratorXX license notice](src/data/IntegratorXX-LICENSE.txt).
