# Two CPU optimizations, measured against the same solvers

The SWIG continuum solver was spending time on exactly zero matrix elements. The 3D-RISM solver was transforming real fields as if all their complex Fourier coefficients were independent. Both optimizations below keep the geometry, equations and stopping criteria fixed.

## What changed in each kernel

- **SWIG IEFPCM and COSMO.** In a matrix-free application, a point with exactly zero exposure makes no off-diagonal contribution in its source column (or the corresponding adjoint row). With *P* fixed surface points and *Z* such points, only *(P−Z)(P−1)* non-diagonal Gaussian coefficients are needed instead of *P(P−1)*. Small **nonzero** exposures and all self terms remain. For dimensionless Gaussian separation *t* ≥ 8, the potential and radial numerators already round to 1 in binary64; the application uses the Coulomb coefficient without evaluating erf or exp. It still performs a quadratic interaction sum, without storing a dense matrix. See [SWIG equations](swig_pcm.md).
- **3D-RISM Ornstein–Zernike response.** The Kokkos path uses batched real-to-complex and complex-to-real transforms and multiplies site-pair responses on the retained half-spectrum. A grid of side *N* retains *N²(⌊N/2⌋+1)* frequencies per site pair. The coefficients can still be complex: dropping their imaginary parts would break asymmetric real-space responses. On even grids, projecting off-grid analytic charge tails onto their Hermitian part at Nyquist frequencies preserves the real part of the original inverse transform. See [spectrum storage and conventions](oz_spectrum.md).
- **Scope.** Hard-sphere PCM and the SMD cavity/dispersion/solvent-structure term do not use this SWIG optimization; SMD electrostatics can use it when the SWIG cavity is selected. The SMD parameters, closures, DIIS equations and finite-difference displacement rules did not change. Hard-sphere PCM still has quadratic pair work; assembling more than one Hessian column still requires independent displaced gradients. The [host](architecture.md) owns those work assignments. Neither optimization requires MPI or a task scheduler.

## How the comparison was run

One Intel Xeon Platinum 8375C Linux node exposed 32 logical CPUs, one per advertised core. Both builds used GCC 14.4.0, Release (`-O3 -DNDEBUG`), Kokkos OpenMP 5.3.1, Kokkos Kernels 5.3.1, Kokkos-FFT 2.0.0 and FFTW 3.3.11. The baseline used the solvers from commit [8528a21](https://github.com/haishengren/Solvent-Kernals/commit/8528a21), with the same dependency and compiler compatibility changes as the candidate. There were no overlapping benchmarks. Four-thread runs were bound to logical CPUs 0–3; one-thread runs were bound to CPU 0.

The tables report median seconds over **three independent pairs** per workload. Launch order alternated. Each invocation performed an untimed warm-up and one timed solve. SWIG times the complete requested solve; the staged OZ timing reuses its workspace and excludes XVV parsing and FFT plan creation. The speedup is the baseline median divided by the candidate median **at the same thread count**. These are single-node kernel timings, not end-to-end SCF or GPU measurements.

## SWIG timings

Water monomers and dimers used the same 302-point rule per atom and GMRES restart 30. The gradient workloads also requested potentials at the original atom positions. Times below include all three observables when requested.

| Water molecules | Requested result | Threads | Base (s) | Optimized (s) | Speedup |
|---:|---|---:|---:|---:|---:|
| 1 | Energy | 1 | 1.3180 | 0.2689 | 4.90× |
| 1 | Energy | 4 | 0.4026 | 0.0818 | 4.92× |
| 1 | Energy, gradient, potential | 1 | 2.6485 | 0.5583 | 4.74× |
| 1 | Energy, gradient, potential | 4 | 0.6707 | 0.1554 | 4.32× |
| 2 | Energy | 1 | 4.6779 | 1.0692 | 4.38× |
| 2 | Energy | 4 | 1.1968 | 0.2704 | 4.43× |
| 2 | Energy, gradient, potential | 1 | 9.4169 | 2.2040 | 4.27× |
| 2 | Energy, gradient, potential | 4 | 2.3797 | 0.5816 | 4.09× |

In the independent [dense-LU comparison](../tests/swig_operator.cpp), 163 of 604 points had exactly zero exposure and 195 were in the switching region. Across COSMO and IEFPCM, on the host-serial and OpenMP paths, the largest discrepancies were **2.48 × 10⁻¹³ eV** in energy, **7.38 × 10⁻¹³ eV/Å** in the norm of an atomic gradient difference and **6.95 × 10⁻¹² eV/e** in sampled potential (upper bounds rounded outwards). All four solves satisfied the original residual tolerance of 10⁻¹⁰. Separately, the installed C++ [H–He host example](../integration/host-pcm/) reproduced the PySCF nuclear-source energy within 7.55 × 10⁻¹⁰ eV and its gradient within 2.10 × 10⁻¹⁰ eV/Å.

## 3D-RISM timings

The two-site TIP3P bulk susceptibility was held fixed while the grid changed. The probe used a charge of +0.001 e; the grid spacing was 1 Å, the closure KH, the mixing factor 0.5 and the residual tolerance 10⁻⁷. The memory column is retained **response spectrum only**, not peak process memory.

| Grid | Threads | Base (s) | Optimized (s) | Speedup | Spectrum, base → optimized (bytes) |
|---:|---:|---:|---:|---:|---:|
| 32³ | 1 | 0.7145 | 0.3046 | 2.35× | 1,048,576 → 557,056 |
| 24³ | 4 | 0.1133 | 0.0566 | 2.00× | 442,368 → 239,616 |
| 32³ | 4 | 0.2062 | 0.0874 | 2.36× | 1,048,576 → 557,056 |
| 48³ | 4 | 0.8388 | 0.4292 | 1.95× | 3,538,944 → 1,843,200 |

All measured OZ solves converged in 199 iterations; baseline and optimized energies agreed at the 12 significant digits printed by the driver. An independent [direct-DFT comparison](../tools/verify_oz_numerics.py) used the same TIP3P data but a 5³ grid, both KH and HNC closures, and tighter convergence. Energy, gradients and sampled potentials matched at printed precision; the largest Cartesian Hessian difference was 3.00 × 10⁻¹³ eV/Å². Energy derivatives from independent coordinate displacements agreed with the analytical gradients within 6.30 × 10⁻⁹ eV/Å. The [odd/even grid tests](../tests/oz_real_fft.cpp) also compare an off-grid charge tail to the explicit full-frequency sum. These comparisons establish numerical equivalence for the stated problems, rather than accuracy against experimental solvation energies.

On the optimized kernels, moving from one to four cores gave a **3.79×** speedup for the two-water gradient and potential (94.7% parallel efficiency), and **3.49×** for the 32³ OZ solve (87.2%). Here efficiency is T₁/(4T₄); unlike the per-thread-count tables, both times in each ratio use the optimized code.

## Reproduce the comparison

[Individual SWIG and OZ measurements](../benchmarks/xeon-8375c/) include the number of iterations and residual; only machine-local paths in the OZ records have been replaced with variable names. Start from a checkout with Git history, a C++20 toolchain, Ninja and both precisions of threaded FFTW. Obtain the [pinned TIP3P XVV](reference_inputs.md#tip3p-and-spc-bulk-susceptibilities) and set `TIP3P_XVV` to its path.

```sh
python3 tools/prepare_optimization_baseline.py build/baseline-src
cmake -S build/baseline-src -B build/base-omp -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLIBSOLVENT_KOKKOS_ENABLE_OPENMP=ON
cmake --build build/base-omp --parallel --target \
  libsolvent_continuum_performance_demo libsolvent_rism_oz_demo
cmake --preset kokkos-openmp
cmake --build --preset kokkos-openmp --parallel

BASE="$PWD/build/base-omp/libsolvent"  # original release layout
CAND="$PWD/build/SolventKernals/kokkos-openmp"
export OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores
ctest --test-dir "$CAND" --output-on-failure
taskset -c 0-3 python3 tools/benchmark_swig.py \
  "$BASE/libsolvent_continuum_performance_demo" "$CAND/libsolvent_continuum_performance_demo" \
  --threads 4 --molecules 1 2 --samples 3 --csv swig-4.csv
taskset -c 0-3 python3 tools/benchmark_oz_half_spectrum.py \
  --baseline "$BASE/libsolvent_rism_oz_demo" --candidate "$CAND/libsolvent_rism_oz_demo" \
  --xvv "$TIP3P_XVV" --threads 4 --grids 24 32 48 --samples 3 --output oz-4.json
```

For the one-thread comparison, bind to one CPU, set both thread counts to 1, and use `--grids 32` for OZ. On systems without Linux `taskset`, use the host's affinity mechanism instead.
