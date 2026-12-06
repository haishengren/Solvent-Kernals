# Check an installed SolventKernals package

This standalone C++ program links the installed CMake target, starts a host-owned Kokkos runtime, and evaluates an aqueous IEFPCM energy and gradient. It does not link against a build-tree target or require Python at run time.

From the repository root, point `CMAKE_PREFIX_PATH` at the installation from the [CPU build](../../README.md):

```sh
cmake -S integration/host-pcm -B build/host-pcm -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/host-pcm
ctest --test-dir build/host-pcm -V
```

[The calculation](main.cpp) uses bare H and He nuclei (+1 and +2 elementary charges) separated by 3 Å, intrinsic radii of 1.1 and 1.4 Å, a 1.4 Å probe, a dielectric constant of 78.3553, and a 302-point-per-atom SWIG surface. The reference energy and six gradient components from [the PySCF 2.14.0 reference run](../../libsolvent/validation/2026-10-11-pybind-pyscf/pyscf_pybind_crosscheck.current.stdout) are included in the source.

The test checks the energy against −20.169598582138939 eV to within 10⁻⁷ eV and each Cartesian gradient component to within 10⁻⁶ eV/Å. In a Kokkos Serial run the absolute energy difference was 7.54 × 10⁻¹⁰ eV and the largest gradient difference was 2.10 × 10⁻¹⁰ eV/Å. This benchmark isolates the cavity and nuclear source; it does not exercise electronic quadrature or an SCF iteration.
