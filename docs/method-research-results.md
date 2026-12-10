# Choosing a solver by the observable you need

For a fixed-source COSMO **energy**, the most useful new option is to ask for an error budget in eV. For an IEFPCM **gradient or reaction potential**, the most consistent speedup came from solving two surface-charge equations together. For a 3D-RISM **Hessian**, reusing a solvent field saved substantial work, but the most elaborate initializer was not always fastest. All three options leave the physical model and the default solver unchanged.

The measurements below compare modes within the same build. The two servers ran independently: a Xeon Platinum 8375C (32 cores, GCC 14.4, Kokkos OpenMP, FFTW 3.3.11) and a Tesla V100 PCIe 16 GB (SM 70, CUDA 12.4, cuFFT). Both used Release builds of Kokkos 5.3.1, Kokkos Kernels 5.3.1 and Kokkos-FFT 2.0.0. These are single-process solve times, not SCF or inter-node speedups.

## COSMO: a stopping criterion in energy units

The [energy-window API](cosmo-energy-bound.md) computes a lower spectral bound for the actual Gaussian cavity. If it is positive, the solver recomputes its true charge residual and converts it to a lower and upper energy. On the water dimer the spectral floor was 0.4114085. With a requested width of 10⁻⁵ eV, the sixth CG step already gave endpoints of about −0.1270333924 and −0.1270297628 eV. The strict charge-residual solve gave −0.12703084553 eV, inside that interval.

Dimer results below compare **different stopping requirements**, including the work to construct the spectral floor. Each time is the median of four warmed solves for that method and target, alternating their launch order. The strict solver targets a relative residual of 10⁻¹⁰; it is not tuned to meet either energy budget.

| Device | Requested width (eV) | Achieved width (eV) | CG steps, window / strict | Time, window / strict (ms) |
|---|---:|---:|---:|---:|
| Xeon, 4 cores | 10⁻⁵ | 3.63 × 10⁻⁶ | 6 / 29 | 22.93 / 59.18 |
| Xeon, 4 cores | 10⁻⁸ | 3.50 × 10⁻⁹ | 10 / 29 | 29.39 / 59.15 |
| V100 | 10⁻⁵ | 3.63 × 10⁻⁶ | 6 / 28 | 9.79 / 33.71 |
| V100 | 10⁻⁸ | 3.50 × 10⁻⁹ | 10 / 28 | 13.85 / 34.02 |

A nonpositive spectral floor returns no interval. This matters in practice: an overly broad Gaussian overlap scale fails even on the water fixture. The inequality bounds only the algebraic error for this fixed source and discretization; the implementation evaluates it in binary64 without outward rounding. The [regression test](../tests/swig_cosmo_energy_bound.cpp) also compares against dense LU, tests the spectral floor by factoring the dense shifted matrix and exercises zero and very small exposures. Individual measurements: [4 cores](../benchmarks/method-research/window-4cpu.json), [V100](../benchmarks/method-research/window-v100.json).

## SWIG IEFPCM: pair the two single-layer solves before adding a preconditioner

Four water molecules, 302 surface points per atom, dielectric constant 78.3553, energy and reaction potential at each atom. The baseline is the already optimized matrix-free GMRES path. All modes must meet the same original-system residual tolerance, 10⁻¹⁰. The separate and paired CG modes use the same transformed equations: their difference is whether a Gaussian coefficient is calculated twice or shared by the two directions.

| Device | GMRES (s) | Separate CG (s) | Paired CG (s) | Paired CG + sphere (s) | GMRES / paired + sphere |
|---|---:|---:|---:|---:|---:|
| Xeon, 4 cores | 2.221 | 1.224 | 1.074 | 0.974 | 2.28× |
| Xeon, 32 cores | 0.318 | 0.169 | 0.150 | 0.139 | 2.29× |
| V100 | 0.390 | 0.275 | 0.219 | 0.205 | 1.91× |

The medians cover four independent processes per mode, rotated through all four launch positions. Each performs an untimed warm-up; the timings therefore exclude the first construction of the reusable unit-sphere inverse. On four cores the dimer gradient and potential took 0.582 s with GMRES and 0.301 s with paired CG; on the V100, 0.214 and 0.127 s respectively. Adding the sphere *increased* the V100 dimer time to 0.129 s. Start with pairing; time the optional preconditioner on the actual size and hardware.

In the timed tests the largest difference from GMRES across all devices and sizes was below 7 × 10⁻¹² eV in energy and 3 × 10⁻¹¹ eV/e in sampled potential. The separate [dense-LU and finite-difference regression](../tests/swig_reciprocal.cpp) includes strong overlap, near-zero exposure and the conducting limit. An [independent dense calculation](../benchmarks/method-research/sphere-oracle.json) verified that changing the sphere radius from 0.82 to 5.10 Å changed its normalized Gram matrix by at most 5.56 × 10⁻¹⁶. The resulting spectral bound applies to an atomic block, not the full interacting molecule.

[Method and input flags](reciprocal-swig.md) · Individual measurements: [4 cores](../benchmarks/method-research/swig-4cpu.json), [32 cores](../benchmarks/method-research/swig-32cpu.json), [V100](../benchmarks/method-research/swig-v100.json).

## 3D-RISM: most of the saving comes from reusing a converged field

Each timed run includes the central solve and all six displaced gradients of an off-grid probe, using a 20³ grid at 1 Å spacing. All modes use the same KH or HNC equations, DIIS(8), unit mixing and maximum closure defect of 10⁻¹⁰. Medians are over five processes with rotating run order, one warm-up and prebuilt FFT plans. The relevant published baseline is reflected direct-field extrapolation, not a cold DIIS start.

| Device | Solvent, closure, probe | Independent (ms) | Reflect direct (ms) | Reapply closure (ms) | Projected closure (ms) |
|---|---|---:|---:|---:|---:|
| Xeon, 4 cores | TIP3P, KH, neutral | 97.89 | 62.81 | 61.17 | 59.74 |
| Xeon, 4 cores | TIP3P, KH, charged | 53.43 | 35.97 | 35.37 | 35.52 |
| Xeon, 4 cores | SPC, HNC, neutral | 28.71 | 19.78 | 18.80 | 19.65 |
| V100 | TIP3P, KH, neutral | 89.52 | 54.15 | 63.07 | 43.27 |
| V100 | TIP3P, KH, charged | 44.94 | 29.64 | 43.56 | 28.71 |
| V100 | SPC, HNC, neutral | 24.60 | 19.50 | 16.67 | 22.35 |

Relative to direct reflection, projection reduced total displaced iterations from 231 to 210, 151 to 141 and 77 to 69 on both devices. On the V100 HNC case, that last reduction **increased** time from 19.50 to 22.35 ms. The extra field sweeps and synchronization need to earn their cost. None of these timings justify changing the default.

The largest projected Hessian element difference from an independent 10⁻¹² same-grid solve was 1.90 × 10⁻⁸ eV/Å² (rounded up). Translating a single probe in a homogeneous continuum should not change its energy: the nonzero positional Hessians reflect the fixed grid. This comparison tests convergence to the same *discrete* solution. A [two-atom regression](../tests/oz_stencil_transport.cpp) separately checks a full 6 × 6 Hessian. [Method and memory costs](oz-stencil-transport.md) · All five modes: [4 cores](../benchmarks/method-research/oz-4cpu.json), [V100](../benchmarks/method-research/oz-v100.json).

## Reproduce a measurement

Configure and build from the repository root. The commands below select the four-core setup; put the two [pinned water susceptibilities](reference_inputs.md#tip3p-and-spc-bulk-susceptibilities) in files named by the `TIP3P_XVV` and `SPC_XVV` environment variables.

```sh
cmake --preset kokkos-openmp
cmake --build --preset kokkos-openmp --parallel
B="$PWD/build/SolventKernals/kokkos-openmp"
export OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close
ctest --test-dir "$B" --output-on-failure

taskset -c 0-3 python3 tools/benchmark_cosmo_window.py \
  --binary "$B/SolventKernals_swig_cosmo_energy_bound" --space OpenMP --threads 4 --output window.json
taskset -c 0-3 python3 tools/benchmark_swig_reciprocal.py \
  --binary "$B/SolventKernals_swig_reciprocal" --space OpenMP --threads 4 --output swig.json
taskset -c 0-3 python3 tools/benchmark_oz_stencil.py \
  --binary "$B/libsolvent_rism_oz_demo" --tip3p "$TIP3P_XVV" --spc "$SPC_XVV" \
  --threads 4 --grid 20 --samples 5 --output oz.json
```

On the V100, configure the `cuda` preset with `-DCMAKE_CXX_COMPILER=/path/to/kokkos/bin/nvcc_wrapper -DKokkos_ARCH_VOLTA70=ON` and build it. Point `B` at the CUDA build, omit CPU affinity, and pass `--threads 1` with `--space Cuda` for SWIG/COSMO or `--backend cuda` for OZ. Each driver checks the reported execution space and its numerical reference. The [comparison with existing software and literature](research-method-survey.md) separates published ingredients from the specific combinations tested here.
