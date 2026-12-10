# Which Kokkos versions does SolventKernals use?

A standalone build uses the following releases, checked against the upstream projects on **2026-12-10**. CPM fetches the listed commit, not a moving branch or tag.

| Library | Latest stable release | Published (UTC) | Commit used by CPM |
| --- | --- | --- | --- |
| Kokkos | [5.3.1](https://github.com/kokkos/kokkos/releases/tag/5.3.1) | 2026-12-03 | `ede7b0af80069e31121da93db0b9c16e31bfae9c` |
| Kokkos Kernels | [5.3.1](https://github.com/kokkos/kokkos-kernels/releases/tag/5.3.1) | 2026-12-07 | `dea9c66123a027753257422e6b6741fc2c42f140` |
| Kokkos-FFT | [v2.0.0](https://github.com/kokkos/kokkos-fft/releases/tag/v2.0.0) | 2026-07-27 | `28cbdc0bb8e5205992c42d82b63716fe56a8f058` |

[Kokkos Kernels 5.3.1](https://github.com/kokkos/kokkos-kernels/blob/5.3.1/CMakeLists.txt#L141-L158) requires Kokkos 5.2.2 or newer; [Kokkos-FFT 2.0.0](https://github.com/kokkos/kokkos-fft/blob/v2.0.0/CMakeLists.txt#L31-L38) requires 5.0.0 or newer. The CPU preset uses C++20, Kokkos Serial, and FFTW; the OpenMP preset uses threaded host execution. The FFTW installation must provide both single and double precision. Accelerator presets require the corresponding device toolchain and FFT library.

## Building inside a host application

- If the host defines `Kokkos::kokkos`, `Kokkos::kokkoskernels`, or `KokkosFFT::fft` before `add_subdirectory`, SolventKernals reuses each supplied target. The host remains responsible for compatible versions, execution spaces, compiler and ABI settings.
- For missing targets, CPM uses the [source lock](../cmake/cpm-package-lock.cmake). If local package discovery is explicitly enabled with `CPM_USE_LOCAL_PACKAGES=ON`, each automatically discovered Kokkos package must match its locked release exactly. Ordinary source builds need no system Kokkos installation.
- An installed SolventKernals package finds the versions used by its CPM build. Already-defined host targets still take precedence. Keep the Kokkos stack used to build the library on the consumer's CMake search path.

## Checking or updating a release

From the repository root, `python3 tools/verify_cpm_pins.py` compares the CMake declarations and the committed lock **offline**. To compare the pins with today's upstream releases, run:

```sh
python3 tools/verify_cpm_pins.py --check-upstream
```

The optional online check uses an authenticated GitHub CLI (`gh`) for release metadata and Git to resolve annotated tags to their commits. If a newer release is available, update both [CMakeLists.txt](../CMakeLists.txt) and the lock, then rebuild and run the relevant kernel and consumer tests before changing the table. Optional Python bindings have their own pybind11 pin; it is not part of the Kokkos stack.
