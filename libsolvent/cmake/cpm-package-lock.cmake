# CPM Package Lock
# This file is committed with SolventKernals and contains only immutable source
# declarations.  Edit it deliberately together with libsolvent/CMakeLists.txt
# after changing a dependency.  The generated cpm-update-package-lock target
# is configuration-specific and must not be used from a preset that disables
# one of the packages below.

# Kokkos 5.2.2
CPMDeclarePackage(Kokkos
  GITHUB_REPOSITORY kokkos/kokkos
  GIT_TAG 8e15454876298832f013ebcaf08d53825b5bda40
  OPTIONS "Kokkos_ENABLE_TESTS OFF"
)

# Kokkos Kernels 5.2.2
CPMDeclarePackage(KokkosKernels
  GITHUB_REPOSITORY kokkos/kokkos-kernels
  GIT_TAG 30ad8eddc07f98f73ad22d5ed59cbea78277b03e
  OPTIONS "KokkosKernels_ENABLE_TESTS OFF"
)

# Kokkos-FFT 2.0.0
CPMDeclarePackage(KokkosFFT
  GITHUB_REPOSITORY kokkos/kokkos-fft
  GIT_TAG 28cbdc0bb8e5205992c42d82b63716fe56a8f058
  OPTIONS "KokkosFFT_ENABLE_TESTS OFF;KokkosFFT_ENABLE_EXAMPLES OFF"
)

# pybind11 v2.13.6
CPMDeclarePackage(pybind11
  GITHUB_REPOSITORY pybind/pybind11
  GIT_TAG a2e59f0e7065404b44dfe92a28aca47ba1378dc4
)
