# Two ways to avoid repeated solvent solves

Use the **COSMO charge-response family** when the uncertainty in a charge-dependent energy or in a polarization instability matters. It supplies information that a single accurate energy, or a table without an error estimate, does not. If only repeated values are needed and a dense matrix fits, compare a single reusable Cholesky factorization before choosing the method. For **3D-RISM**, use a prepared analytic Hessian action when the geometry is fixed across directions; the best linear solver depends on the closure.

We tested two independent workers: four pinned cores of an Intel Xeon Platinum 8375C (GCC 14.4, OpenMP, FFTW) and one Tesla V100 PCIe 16 GB (CUDA 12.4, cuFFT). Both use the same Release Kokkos 5.3.1, Kokkos Kernels 5.3.1 and Kokkos-FFT 2.0.0. All timings below include preparing the problem at the central geometry. No cross-node efficiency or electronic SCF speedup is inferred.

## A soft charge-transfer mode: insufficient information is not instability

In the [charge-stability example](../examples/cosmo_charge_stability.cpp), two charges inside a Gaussian cavity are $0.8+x$ and $0.2-x$ in elementary charges. The gas-phase energy is $3.25-1.25x+Jx^2/2$ eV. The question is whether the *coupled*, relaxed energy has a finite minimum at a given hardness $J$. A critical hardness separates a stable model above it from negative curvature below it.

| Solvent calculation | Critical hardness $J_c$ (eV/e²) | Decision at $J=0.2840831619$ eV/e² |
|---|---|---|
| 4 response directions | [0.2836825607, 0.2844837631] | Inconclusive |
| 17 response directions | [0.2838801597, 0.2838801612] | Stable |
| Independent dense COSMO at three charge distributions | 0.2838801602 | Stable |

The [actual run](../benchmarks/prepared-response/soft-mode.txt) chose the trial hardness *from the coarse window*, before computing the dense answer. Holding it fixed and refining the solvent response gave $x=0.1583951$ e with an error radius of 0.0018498 e and a total energy between 1.0135032710 and 1.0135032713 eV (displayed endpoint precision). At a gas hardness of 0.1418412804 eV/e² even the coarse model supplied a strict negative-curvature witness. This is a test of a quadratic, unconstrained transfer model, not a prediction of instability in a particular molecule. The [derivation and API](cosmo-response-family.md) explain how background charges, energy widths and curvature bounds enter.

## COSMO: comparison with cached exact responses, not only repeated solves

One water-sized cavity (556 active points), 12 independently varied positions, and 32 signed charge distributions of unit Euclidean norm. The target was a width of 10⁻⁵ eV over the *entire* charge ball. The dispersed sources required 34 boundary directions; a separate compact cloud needed 13. All subsequent queries used only the source matrices. For the dispersed cloud, the largest energy difference from the strict fixed-source solver among the 32 queries was $1.83\times10^{-6}$ eV and the largest source-potential discrepancy was $1.76\times10^{-6}$ eV/e (both rounded up across the two workers).

| 32 dispersed queries, setup included | Xeon, four cores (ms) | V100 worker (ms) |
|---|---:|---:|
| Prepared family: energies, potentials and bounds | 11.07 | 24.44 |
| Independently solve each charge vector, strict residual | 490.02 | 859.47 |
| Independently solve each charge vector, matched eV budget (energy only) | 191.40 | 259.28 |
| Precompute all 12 strict single-source solves, cache the matrix | 180.76 | 311.98 |

The same algebra permits an exact dense charge-response table with **one** surface factorization for all 12 right-hand sides. The following CPU comparison uses that stronger baseline. SolventKernals uses Gaussian pair actions; the independent CPU baseline assembles the Gaussian matrix in tiles, factors it with LAPACK Cholesky and contracts the solved source columns with BLAS. Both retain small tables online. Times are medians of three independent builds plus eight queries; global BLAS and Kokkos thread counts are both four.

| Water molecules | Active points | Trial rank / pair passes | Prepared family (s) | Dense BLAS (s) | Peak process RSS, family / dense (MiB) |
|---:|---:|---:|---:|---:|---:|
| 1 | 556 | 34 / 8 | 0.0110 | 0.0128 | 11 / 83 |
| 4 | 2,224 | 62 / 11 | 0.127 | 0.103 | 12 / 135 |
| 8 | 4,448 | 72 / 12 | 0.462 | 0.392 | 14 / 270 |
| 16 | 8,896 | 80 / 15 | 1.960 | 1.846 | 21 / 737 |
| 32 | 17,792 | 86 / 17 | 8.880 | 10.554 | 41 / 2,594 |

For 4–16 waters the exact dense route was faster. At 32 waters the family first beat it again in this sweep (1.19×); the dense factor alone requires 2.36 GiB. Peak RSS includes the process and, for the dense baseline, the Python/SciPy runtime. Each input adds one water translated by 8 Å. At more than four waters the 12 source centers remain near the first 12 atoms; the boundary grows but the dimension of the input charge space does not. These sizes therefore test large-cavity storage, not a complete molecular density basis or a compact protein. Surface work remains quadratic for the matrix-free family. Its immediate advantages are the uncertainty estimate and the absence of dense surface storage.

[CPU family runs](../benchmarks/prepared-response/family-4cpu.json) · [V100 family runs](../benchmarks/prepared-response/family-v100.json) · [Size series with memory and setup breakdowns](../benchmarks/prepared-response/).

## GPU memory buys a fast exact table when it fits

To separate a matrix-free benefit from a backend mismatch, an [independent CUDA driver](../tools/benchmark_cosmo_dense_cuda.cu) builds the same Gaussian matrix in FP64 on the V100, calls cuSOLVER Cholesky once, and uses cuBLAS for all 12 source columns. The timed region includes physical surface preparation, normalization, transfers, matrix construction, factorization, source contraction and eight queries. Both paths use a warmed runtime; the dense measurements record one-time library initialization separately. cuSOLVER is a benchmark dependency, not a dependency of the library.

| Waters | Active points | Family, setup + queries (s) | Dense CUDA, setup + queries (s) | Dense factor alone (GiB) |
|---:|---:|---:|---:|---:|
| 1 | 556 | 0.0190 | 0.0036 | 0.0023 |
| 4 | 2,224 | 0.0859 | 0.0080 | 0.0369 |
| 8 | 4,448 | 0.2369 | 0.0206 | 0.1474 |
| 16 | 8,896 | 0.5347 | 0.0808 | 0.5896 |
| 32 | 17,792 | 1.3885 | 0.4279 | 2.3585 |
| 64 | 35,584 | 3.4264 | 2.8970 | 9.4341 |

The V100's dense factorization was faster at every size in this table. At 32 waters the matrix itself uses 2.36 GiB; the dense table takes about 0.43 s to prepare and query versus 1.39 s for the family. A repeated-solve speedup on this device is not a speedup over its fastest tested exact table. At 64 waters dense CUDA still won, 2.897 s against 3.426 s. [GPU phase timings through 32 waters](../benchmarks/prepared-response/dense-v100.json) · [64-water measurements](../benchmarks/prepared-response/dense-v100-64.json).

**Beyond the tested dense routine’s storage limit:** the 96-water cavity has 53,376 active surface points. The standard FP64 cuSOLVER factor alone would occupy 22,791,979,008 bytes (21.23 GiB), exceeding the card’s 16 GiB; we did not attempt that allocation. This is specific to full in-place POTRF storage, not a limit on packed, out-of-core or other exact algorithms. The matrix-free family completed construction and eight queries in **7.073 s** (three-run median, rank 101, 24 pair passes) with a uniform unit-ball width of 7.60 × 10⁻⁶ eV. We independently solved **one** of the eight charge vectors with strict matrix-free CG: −2.698395549764 eV lay inside its 2.65 × 10⁻⁶ eV window, 7.47 × 10⁻⁷ eV below the upper endpoint. All 12 potential components satisfied their individual bounds. That single strict query took 5.193 s. [96-water results, including the exact controls and per-query comparisons](../benchmarks/prepared-response/family-v100-96.json).

## 3D-RISM: distinguish one displacement direction from six

Two interacting model solute atoms, 20³ fixed grid, 1 Å spacing, original TIP3P or SPC water susceptibility. All baseline displaced geometries reconverge to a nonlinear maximum defect of 10⁻¹¹; tangent solves test the original density-weighted equation at a relative residual of 10⁻¹⁰. The physical comparison is a derivative on the **same discrete grid**, not a comparison to measured vibrational frequencies.

| Complete 6 × 6 solvent Hessian (ms) | Signed MINRES | Direct tangent DIIS | Fastest of three displaced-gradient initializers |
|---|---:|---:|---:|
| Xeon, TIP3P/KH | 57.34 | 111.37 | 148.01 (projection) |
| V100, TIP3P/KH | 56.46 | 106.30 | 157.59 (closure transport) |
| Xeon, SPC/HNC | 51.49 | **34.74** | 55.45 (closure transport) |
| V100, SPC/HNC | 69.09 | **46.27** | 48.27 (closure transport) |

For KH the signed solver needed 321 susceptibility applications for six directions, versus 558 for the direct tangent DIIS route. For HNC, direct tangent DIIS needed 168; signed MINRES used 344–345. In both cases the two *analytical* solvers agreed to within $4.61\times10^{-11}$ eV/Å² per Hessian entry. All displaced results were within $2.12\times10^{-7}$ eV/Å² of the tangent matrix with a 0.0002 Å displacement.

| One combined, non-axis direction (ms), **including setup** | Signed MINRES | Direct tangent DIIS | Two displaced gradients |
|---|---:|---:|---:|
| Xeon, TIP3P/KH | 38.88 | 51.51 | 59.08 |
| V100, TIP3P/KH | 28.91 | 49.19 | 65.88 |
| Xeon, SPC/HNC | 20.51 | 16.09 | 19.62 |
| V100, SPC/HNC | 17.47 | 17.50 | 33.65 |

The one-direction comparison charges the analytic method for its base solve; the finite-difference route pays only for two gradients, not a central solve it does not need. Relative to the complete six-column test there is less work to amortize. The maximum one-direction difference was $7.24\times10^{-8}$ eV/Å². These results favor signed MINRES for the KH fixture and direct tangent DIIS for the full HNC Hessian. See [the signed-response derivation](oz-linear-response.md) for the exact treatment of unit-slope sites and the restriction to unsplit finite-box calculations.

Full timings, residuals and matrices: [CPU Hessian](../benchmarks/prepared-response/oz-hessian-4cpu.json), [GPU Hessian](../benchmarks/prepared-response/oz-hessian-v100.json), [CPU single direction](../benchmarks/prepared-response/oz-action-4cpu.json), [GPU single direction](../benchmarks/prepared-response/oz-action-v100.json).

## Reproduce the comparisons

Use the [CPU or accelerator build](../README.md) with tests and examples enabled. Obtain the [pinned TIP3P and SPC inputs](reference_inputs.md#tip3p-and-spc-bulk-susceptibilities). The COSMO family and equilibrium regression tests require no external scientific data. Below, `B` is the OpenMP build directory. On Linux bind the CPU runs to four cores; set `OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close` and use `taskset -c 0-3` if those CPUs are available.

```sh
ctest --test-dir "$B" -R 'cosmo_response_family|cosmo_charge_equilibrium|oz_linear_response' --output-on-failure
"$B/SolventKernals_charge_stability"
python3 tools/benchmark_cosmo_response_family.py \
  --binary "$B/SolventKernals_cosmo_response_family" --space OpenMP --threads 4 \
  --sources 12 --queries 32 --samples 3 --dense-blas --output family.json
python3 tools/benchmark_cosmo_response_family.py \
  --binary "$B/SolventKernals_cosmo_response_family" --space OpenMP --threads 4 \
  --waters 32 --sources 12 --queries 8 --families spread --samples 3 \
  --matrix-scan --dense-blas --output size-32.json
python3 tools/benchmark_oz_linear_response.py \
  --binary "$B/SolventKernals_oz_linear_response" --space OpenMP --threads 4 \
  --tip3p "$TIP3P_XVV" --spc "$SPC_XVV" --grid 20 --samples 5 --output oz.json
```

For one direction add `--observable action`. For the V100 select the full CUDA build with cuFFT, set `CUDA_VISIBLE_DEVICES=0`, and replace `--space OpenMP --threads 4` with `--space Cuda --threads 1`. Omit `--dense-blas` to avoid running a host-only SciPy reference in a CUDA measurement. For the native GPU dense baseline, build the standalone validation program on the V100:

```sh
nvcc -O3 -arch=sm_70 -std=c++17 tools/benchmark_cosmo_dense_cuda.cu -lcusolver -lcublas -o dense_cuda
python3 tools/benchmark_cosmo_dense_cuda.py --candidate "$B/SolventKernals_cosmo_response_family" \
  --dense ./dense_cuda --waters 1 4 8 16 32 64 --sources 12 --queries 8 --samples 3 --output v100.json
# Compare only a strict matrix-free reference at a size outside this card's full-matrix capacity.
python3 tools/benchmark_cosmo_dense_cuda.py --candidate "$B/SolventKernals_cosmo_response_family" \
  --dense ./dense_cuda --matrix-free-only --device-memory-mib 16384 --waters 96 --sources 12 \
  --queries 8 --samples 3 --output v100-96.json
```

The [prior-art comparison](response-operator-prior-art.md) distinguishes analytical Hessians, reusable response matrices and matrix bounds in the literature from the particular constructions tested here.
