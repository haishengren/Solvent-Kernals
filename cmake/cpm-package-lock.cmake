# CPM Package Lock
# This file is committed with SolventKernals and contains only immutable source
# declarations. NAME inside each Kokkos declaration is the actual CMake
# package name; omitting it lets CPM infer a name from the repository URL.
# Edit it deliberately together with the root CMakeLists.txt
# after changing a dependency.  The generated cpm-update-package-lock target
# is configuration-specific and must not be used from a preset that disables
# one of the packages below.

# Kokkos 5.3.1
CPMDeclarePackage(Kokkos
  NAME Kokkos
  GITHUB_REPOSITORY kokkos/kokkos
  VERSION 5.3.1
  FIND_PACKAGE_ARGUMENTS "EXACT CONFIG"
  GIT_TAG ede7b0af80069e31121da93db0b9c16e31bfae9c
  OPTIONS "Kokkos_ENABLE_TESTS OFF"
)

# Kokkos Kernels 5.3.1
CPMDeclarePackage(KokkosKernels
  NAME KokkosKernels
  GITHUB_REPOSITORY kokkos/kokkos-kernels
  VERSION 5.3.1
  FIND_PACKAGE_ARGUMENTS "EXACT CONFIG"
  GIT_TAG dea9c66123a027753257422e6b6741fc2c42f140
  OPTIONS "KokkosKernels_ENABLE_TESTS OFF"
)

# Kokkos-FFT 2.0.0
CPMDeclarePackage(KokkosFFT
  NAME KokkosFFT
  GITHUB_REPOSITORY kokkos/kokkos-fft
  VERSION 2.0.0
  FIND_PACKAGE_ARGUMENTS "EXACT CONFIG"
  GIT_TAG 28cbdc0bb8e5205992c42d82b63716fe56a8f058
  OPTIONS "KokkosFFT_ENABLE_TESTS OFF;KokkosFFT_ENABLE_EXAMPLES OFF"
)

# pybind11 v2.13.6
CPMDeclarePackage(pybind11
  GITHUB_REPOSITORY pybind/pybind11
  GIT_TAG a2e59f0e7065404b44dfe92a28aca47ba1378dc4
)
