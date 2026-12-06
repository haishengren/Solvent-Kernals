# Compute one Hessian with multiple workers

This standalone MPI host divides a two-atom IEFPCM calculation into six Cartesian Hessian columns. Each worker computes both displaced gradients for its assigned column, then sends a column ID and six doubles to rank 0. Only rank 0 stores the full matrix. MPI is an application dependency, not a SolventKernals dependency.

## Try two CPU processes

Build [SolventKernals 0.2 or later](../../README.md) and install an MPI implementation with C++ compiler support. From the repository root:

```sh
cmake -S integration/host-mpi -B build/host-mpi -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/host-mpi
mpiexec -n 2 ./build/host-mpi/host_hessian --worker cpu --check
```

Each rank reports its execution space and number of columns (three per rank in this example). With `--check`, rank 0 also computes a complete single-process CPU Hessian and compares all 36 entries with an absolute tolerance of 10⁻⁶ eV/Å². Omit this option when you do not want to repeat the calculation.

| Worker setting | Execution |
| --- | --- |
| `cpu` | Single-threaded CPU, with no Kokkos initialization. |
| `kokkos-cpu` | Host-initialized CPU Kokkos. For OpenMP builds, set `OMP_NUM_THREADS` and process affinity to suit the host allocation. |
| `cuda`, `hip`, or `sycl` | The corresponding Kokkos device build must include continuum kernels; a restricted RISM-only build cannot run this example. |

On a CPU-only Kokkos build with an MPI launcher that supports `:` (such as Open MPI), add `-DTEST_MPMD_CPU=ON` at configure time and run `ctest --test-dir build/host-mpi --output-on-failure`. This also checks that an unavailable CUDA backend terminates the job rather than leaving rank 0 waiting for a column.

## Combine CPU and GPU builds

Build the same host application against an appropriate SolventKernals build on each machine. Both executables must use compatible MPI installations. This Open MPI example illustrates one way to assign the processes; substitute real node names and executable paths. The host controls which devices are visible.

```sh
mpiexec -n 1 --host cpu-node /opt/host-cpu/host_hessian --worker kokkos-cpu --check \
      : -n 1 --host gpu-node /opt/host-cuda/host_hessian --worker cuda
```

Every worker needs the same physical request, atom ordering, and displacement. The example assigns columns round-robin, but the application can hand `HessianPlan::evaluate_column(id)` to any available worker. The receiver calls `HessianAssembly::add(id, values)` in arrival order and `finish()` after all columns arrive. Use a distinct job identifier or communication context per molecule if requests overlap. This decomposition distributes gradient evaluations, not a single PCM linear solve or 3D FFT.

## Accuracy on one machine

On Apple Silicon with Open MPI 5.0.9, three CPU processes each calculated two columns; all entries matched the single-process result. With one serial CPU worker and one Kokkos Serial worker, the maximum absolute difference was 3.47 × 10⁻¹⁴ eV/Å². With one serial CPU worker and one OpenMP worker (`OMP_NUM_THREADS=2`), each computed three columns and the maximum difference was 5.20 × 10⁻¹⁴ eV/Å². These tests cover cross-process assembly and mixed CPU execution paths, not physical GPU operation or cross-node scaling.
