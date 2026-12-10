# SolventKernals

SolventKernals is a C++20 library for computing the solvent response to a molecular geometry and an electrostatic source. Choose a continuum model (IEFPCM, COSMO, or SMD) or a site-resolved liquid model (3D-RISM). A quantum chemistry program supplies the density and runs its own SCF cycle; the library returns the energy, requested derivatives, and reaction potential at points chosen by the caller.

## Build and run on a CPU

You need a C++20 compiler, CMake 3.24 or later, Ninja, and the single- and double-precision FFTW development libraries. On first configuration, CPM fetches [Kokkos 5.3.1, Kokkos Kernels 5.3.1, and Kokkos-FFT 2.0.0](docs/dependencies.md) at their locked commits. To reuse downloaded sources across builds, set `CPM_SOURCE_CACHE` to a persistent directory.

```sh
git clone https://github.com/haishengren/Solvent-Kernals.git
cd Solvent-Kernals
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

For custom solvent parameters, gradients, or reaction-potential samples, build a `SolvationRequest` and call `evaluate_cpu(request)`. For a production-size 3D-RISM grid on a CPU, initialize Kokkos in the host and call `evaluate(request)` to use FFTW via Kokkos-FFT; the standalone serial reference uses a direct response. The [kernel guide](docs/kernel-guide.md) explains the inputs and units.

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

For a self-consistent PySCF calculation, [attach `SurfaceCPCM(mol)`](benchmarks/program-comparison/pyscf/README.md) to an RHF calculation. This adapter uses the electronic density and returns the reaction field to the Fock matrix; it does not replace the density with atomic charges.

## Embed in a parallel host

- **One OpenMP or accelerator process:** the host initializes Kokkos once and calls `evaluate(request)` in that execution space. The [standalone CMake host](integration/host-pcm/) compares a nuclear-source IEFPCM energy and gradient with PySCF.
- **Multiple worker processes:** distribute independent requests, or use `HessianPlan` to assign individual columns of one finite-difference Hessian. [The MPI host example](integration/host-mpi/) computes each column on its assigned worker and assembles the matrix by column ID. Only the example links MPI; placement, communication, and scheduling belong to the host. This does not distribute a single PCM linear solve or a 3D FFT across nodes.

On one machine, a serial CPU worker and a Kokkos OpenMP worker reproduced the full single-process Hessian in the two-atom example with a maximum absolute difference of **5.20 × 10⁻¹⁴ eV/Å²**. This checks column assembly on one machine. Cross-node scaling and mixed CPU/GPU performance of the MPI example have not been measured.

## Single-node CPU benchmarks

On four cores of an Intel Xeon Platinum 8375C, a two-water SWIG-IEFPCM gradient and reaction-potential calculation fell from **2.380 s to 0.582 s** (4.09×). A two-site TIP3P 3D-RISM calculation on a 32³ grid fell from **0.206 s to 0.087 s** (2.36×) with the same 199 iterations. Both versions used the same Kokkos stack, thread count and convergence criteria. The [benchmark report](docs/cpu-performance.md) gives the inputs, numerical checks, individual timings and reproduction commands.

For an end-to-end comparison, see [BDF, Q-Chem, PySCF and SolventKernals on the same CPU core](docs/single-node-program-comparison.md). It reports gas-to-solution energy shifts, explains a point-versus-Gaussian discrepancy, and separates the benefit of caching AO integrals from the cost of solving the boundary equations.

## Choosing an experimental solver

- **SWIG IEFPCM gradients or reaction potentials:** set `request.swig.reciprocal_cg = true` for a matrix-free SWIG request. A single Gaussian pair traversal advances the primal and adjoint single-layer solves. The optional [reference-sphere preconditioner](docs/reciprocal-swig.md) helped on the four-water case but was not consistently faster for smaller systems.
- **COSMO energy only:** the [energy-window API](docs/cosmo-energy-bound.md) accepts an absolute width in eV instead of a charge residual. It returns the interval when the cavity yields a positive spectral bound, or an explicit status when no usable bound is available.
- **Fixed-grid 3D-RISM Hessians:** choose a [displaced-field initializer](docs/oz-stencil-transport.md) to reuse the converged central solvent distribution. All displaced gradients still converge on their own geometry. The option applies to a full Hessian on one worker.

See the [Xeon and Tesla V100 comparison](docs/method-research-results.md) for timings, errors and reproduction commands. These methods are opt-in; existing calls keep their original solver. When upgrading, rebuild C++ hosts and Python extensions against the same headers as the library: the request and result structures have gained fields.

### Reuse the solvent response at fixed geometry

For a sequence of charge distributions, prepare a [COSMO charge-response family](docs/cosmo-response-family.md) once. Each subsequent query returns an energy interval and reaction potentials in the host's source basis, without a surface solve. A quadratic charge-equilibration host can use the same family to bound its relaxed total energy or detect a polarization instability.

For an OZ Hessian–vector product, [prepare the solvent at the original geometry](docs/oz-linear-response.md) and pass a Cartesian direction. This differentiates the converged solution; it does not require a displacement step. See [accuracy, setup costs and CPU/GPU comparisons](docs/prepared-response-results.md) when choosing between these methods and a direct solve.

For finite changes in atomic charges rather than infinitesimal displacements, the [KH charging-path API](docs/kh-charging-path.md) brackets intermediate solvent free energies and separates forward and reverse relaxation by solvent site. Its numerical error window applies to the chosen grid; the report also shows a case where enlarging the box reverses a small physical trend.

## License

SolventKernals is distributed under the [GNU Lesser General Public License, version 2.1](LICENSE). The bundled quadrature data have a separate [IntegratorXX license notice](src/data/IntegratorXX-LICENSE.txt).
