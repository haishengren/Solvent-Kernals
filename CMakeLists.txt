cmake_minimum_required(VERSION 3.24)
project(SolventKernals VERSION 0.2.0 LANGUAGES CXX)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LIBSOLVENT_KOKKOS_ENABLE_OPENMP "Enable Kokkos OpenMP execution space" OFF)
option(LIBSOLVENT_KOKKOS_ENABLE_CUDA "Enable Kokkos CUDA execution space" OFF)
option(LIBSOLVENT_KOKKOS_ENABLE_HIP "Enable Kokkos HIP execution space" OFF)
option(LIBSOLVENT_KOKKOS_ENABLE_SYCL "Enable Kokkos SYCL execution space" OFF)
set(LIBSOLVENT_KOKKOS_ARCH "" CACHE STRING
    "Semicolon-separated Kokkos architecture names, e.g. ZEN4;ARMV81;AMPERE80;HOPPER90;AMD_GFX90A;AMD_GFX942_APU")
option(LIBSOLVENT_KOKKOS_FFT_ENABLE_CUFFT "Enable cuFFT backend" OFF)
option(LIBSOLVENT_KOKKOS_FFT_ENABLE_ROCFFT "Enable rocFFT backend" OFF)
option(LIBSOLVENT_KOKKOS_FFT_ENABLE_ONEMKL "Enable oneMKL backend for SYCL FFT" OFF)
if(NOT DEFINED _SolventKernals_default_tools)
  set(_SolventKernals_default_tools ${PROJECT_IS_TOP_LEVEL})
endif()
option(LIBSOLVENT_BUILD_EXAMPLES "Build example programs" ${_SolventKernals_default_tools})
option(LIBSOLVENT_BUILD_TESTS "Register CTest regression checks" ${_SolventKernals_default_tools})
option(LIBSOLVENT_BUILD_PYTHON "Build the pybind11 Python extension" OFF)
option(LIBSOLVENT_CUDA_RISM_ONLY
       "Build the CUDA target for 3D-RISM only; disable continuum/SWIG device translation units"
       OFF)

if(LIBSOLVENT_BUILD_PYTHON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(LIBSOLVENT_BUILD_TESTS)
  include(CTest)
endif()

# libsolvent dispatches device kernels through Kokkos::DefaultExecutionSpace.
# Building multiple device families into one target would make that default
# toolchain-dependent, while the public Accelerator selector can only verify
# one selected family. Select a single execution space per kernel build.
set(_LIBSOLVENT_DEVICE_BACKEND_COUNT 0)
foreach(_backend_option IN ITEMS
    LIBSOLVENT_KOKKOS_ENABLE_CUDA
    LIBSOLVENT_KOKKOS_ENABLE_HIP
    LIBSOLVENT_KOKKOS_ENABLE_SYCL)
  if(${_backend_option})
    math(EXPR _LIBSOLVENT_DEVICE_BACKEND_COUNT
         "${_LIBSOLVENT_DEVICE_BACKEND_COUNT} + 1")
  endif()
endforeach()
if(_LIBSOLVENT_DEVICE_BACKEND_COUNT GREATER 1)
  message(FATAL_ERROR
    "CUDA, HIP, and SYCL Kokkos backends are mutually exclusive in one "
    "SolventKernals build; configure one device family per preset")
endif()
if(LIBSOLVENT_KOKKOS_FFT_ENABLE_CUFFT AND
   NOT LIBSOLVENT_KOKKOS_ENABLE_CUDA)
  message(FATAL_ERROR
    "LIBSOLVENT_KOKKOS_FFT_ENABLE_CUFFT requires LIBSOLVENT_KOKKOS_ENABLE_CUDA=ON")
endif()
if(LIBSOLVENT_KOKKOS_FFT_ENABLE_ROCFFT AND
   NOT LIBSOLVENT_KOKKOS_ENABLE_HIP)
  message(FATAL_ERROR
    "LIBSOLVENT_KOKKOS_FFT_ENABLE_ROCFFT requires LIBSOLVENT_KOKKOS_ENABLE_HIP=ON")
endif()
if(LIBSOLVENT_KOKKOS_FFT_ENABLE_ONEMKL AND
   NOT LIBSOLVENT_KOKKOS_ENABLE_SYCL)
  message(FATAL_ERROR
    "LIBSOLVENT_KOKKOS_FFT_ENABLE_ONEMKL requires LIBSOLVENT_KOKKOS_ENABLE_SYCL=ON")
endif()

include(cmake/CPM.cmake)
# Keep a source-controlled lock for every CPM dependency used by the
# project.  The declarations below remain in this file so a normal source
# checkout is self-contained; CPMUsePackageLock makes the committed lock the
# authoritative declaration.  CPM still emits a configuration-specific lock
# target for inspection, but the source lock is edited deliberately so a
# CPU-only build cannot erase declarations for disabled accelerator packages.
set(CPM_INCLUDE_ALL_IN_PACKAGE_LOCK ON CACHE BOOL
    "Keep every libsolvent CPM declaration in the generated package lock" FORCE)
CPMUsePackageLock("${CMAKE_CURRENT_SOURCE_DIR}/cmake/cpm-package-lock.cmake")

# Keep the generated Minnesota descriptor table auditable without making the
# downloaded reference text a runtime dependency of installed consumers.
find_package(Python3 COMPONENTS Interpreter QUIET)
set(_LIBSOLVENT_SMD_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/下载的参考文献/smd/mnsddb.txt")
set(_LIBSOLVENT_SMD_VERIFY
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_smd_database.py")
if(Python3_Interpreter_FOUND AND EXISTS "${_LIBSOLVENT_SMD_SOURCE}" AND
   EXISTS "${_LIBSOLVENT_SMD_VERIFY}")
  add_custom_target(libsolvent_verify_smd_database
    COMMAND "${Python3_EXECUTABLE}" "${_LIBSOLVENT_SMD_VERIFY}"
            "${_LIBSOLVENT_SMD_SOURCE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/smd_database.hpp"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Verifying generated Minnesota SMD descriptor table"
    VERBATIM)
endif()
set(_LIBSOLVENT_XVV_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/下载的参考文献/rism/tip3p.xvv")
set(_LIBSOLVENT_XVV_VERIFY
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_rism_reference.py")
if(Python3_Interpreter_FOUND AND EXISTS "${_LIBSOLVENT_XVV_SOURCE}" AND
   EXISTS "${_LIBSOLVENT_XVV_VERIFY}")
  add_custom_target(libsolvent_verify_rism_reference_data
    COMMAND "${Python3_EXECUTABLE}" "${_LIBSOLVENT_XVV_VERIFY}"
            "${_LIBSOLVENT_XVV_SOURCE}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Verifying pinned Amber TIP3P XVV reference data"
    VERBATIM)
endif()
set(_LIBSOLVENT_SPC_XVV_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/下载的参考文献/rism/spc.xvv")
if(Python3_Interpreter_FOUND AND EXISTS "${_LIBSOLVENT_SPC_XVV_SOURCE}" AND
   EXISTS "${_LIBSOLVENT_XVV_VERIFY}")
  add_custom_target(libsolvent_verify_spc_rism_reference_data
    COMMAND "${Python3_EXECUTABLE}" "${_LIBSOLVENT_XVV_VERIFY}"
            "${_LIBSOLVENT_SPC_XVV_SOURCE}"
            --sha256
            bff3d0e9138d842c9e8659c939da89ec244fa7862ed233460c38af97930a7285
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Verifying pinned Amber SPC XVV reference data"
    VERBATIM)
endif()

# Installed consumers should locate the version used for this build. Read
# local-source overrides from the actual dependency directory; CPM knows the
# version for packages that it found preinstalled. A host-provided target
# bypasses CPM and has no locked-version requirement imposed here.
function(_solventkernals_record_dependency package)
  if(${package}_ADDED AND IS_DIRECTORY "${${package}_SOURCE_DIR}")
    get_directory_property(_version DIRECTORY "${${package}_SOURCE_DIR}"
                           DEFINITION ${package}_VERSION)
  else()
    CPMGetPackageVersion(${package} _version)
  endif()
  if(_version MATCHES "^[0-9]+([.][0-9]+)+$")
    set(_SolventKernals_find_${package} "${_version} EXACT CONFIG" PARENT_SCOPE)
  endif()
endfunction()

if(NOT TARGET Kokkos::kokkos)
  if(TARGET mdspan)
    set(_SolventKernals_host_mdspan TRUE)
  endif()
  set(Kokkos_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_OPENMP ${LIBSOLVENT_KOKKOS_ENABLE_OPENMP} CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_CUDA ${LIBSOLVENT_KOKKOS_ENABLE_CUDA} CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_HIP ${LIBSOLVENT_KOKKOS_ENABLE_HIP} CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_SYCL ${LIBSOLVENT_KOKKOS_ENABLE_SYCL} CACHE BOOL "" FORCE)
  if(LIBSOLVENT_KOKKOS_ARCH)
    foreach(arch IN LISTS LIBSOLVENT_KOKKOS_ARCH)
      set(Kokkos_ARCH_${arch} ON CACHE BOOL "Enable Kokkos ${arch} architecture" FORCE)
    endforeach()
  endif()
  # Immutable commit for the Kokkos 5.3.1 release tag.
  CPMAddPackage(NAME Kokkos GITHUB_REPOSITORY kokkos/kokkos
                VERSION 5.3.1
                FIND_PACKAGE_ARGUMENTS "EXACT CONFIG"
                GIT_TAG ede7b0af80069e31121da93db0b9c16e31bfae9c
                OPTIONS "Kokkos_ENABLE_TESTS OFF")
  _solventkernals_record_dependency(Kokkos)
  # AppleClang searches /usr/local/include before -isystem. Treat headers of
  # this CPM-built Kokkos stack as ordinary includes in both the producer
  # and its installed targets, so stale global Kokkos/mdspan headers cannot win.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND Kokkos_ADDED)
    set(_kokkos_exports kokkos kokkoscore kokkoscontainers kokkosalgorithms kokkossimd)
    if(NOT _SolventKernals_host_mdspan AND TARGET mdspan)
      get_target_property(_mdspan_src mdspan SOURCE_DIR)
      get_target_property(_mdspan_imported mdspan IMPORTED)
      if(NOT _mdspan_imported AND _mdspan_src STREQUAL "${Kokkos_SOURCE_DIR}/tpls/mdspan")
        set_property(TARGET mdspan PROPERTY INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "")
        list(APPEND _kokkos_exports mdspan)
      endif()
    endif()
    foreach(_export IN LISTS _kokkos_exports)
      if(TARGET ${_export})
        set_property(TARGET ${_export} PROPERTY IMPORTED_NO_SYSTEM ON)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
          set_property(TARGET ${_export} PROPERTY EXPORT_NO_SYSTEM ON)
        endif()
      endif()
    endforeach()
  endif()
endif()
if(NOT TARGET Kokkos::kokkoskernels)
  # Instantiate only the types used by the solvation kernels, not the full ETI matrix.
  set(KokkosKernels_ADD_DEFAULT_ETI OFF CACHE BOOL "Precompile default Kokkos Kernels instantiations")
  # Supernodal SPTRSV is unused and requires LayoutLeft ETI.
  set(KokkosKernels_ENABLE_SUPERNODAL_SPTRSV OFF CACHE BOOL "Build supernodal SPTRSV")
  set(KokkosKernels_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
  # Immutable commit for the Kokkos Kernels 5.3.1 release tag.
  CPMAddPackage(NAME KokkosKernels GITHUB_REPOSITORY kokkos/kokkos-kernels
                VERSION 5.3.1
                FIND_PACKAGE_ARGUMENTS "EXACT CONFIG"
                GIT_TAG dea9c66123a027753257422e6b6741fc2c42f140
                OPTIONS "KokkosKernels_ENABLE_TESTS OFF")
  _solventkernals_record_dependency(KokkosKernels)
endif()
if(NOT TARGET KokkosFFT::fft)
  set(KokkosFFT_ENABLE_CUFFT ${LIBSOLVENT_KOKKOS_FFT_ENABLE_CUFFT} CACHE BOOL "" FORCE)
  set(KokkosFFT_ENABLE_ROCFFT ${LIBSOLVENT_KOKKOS_FFT_ENABLE_ROCFFT} CACHE BOOL "" FORCE)
  set(KokkosFFT_ENABLE_ONEMKL ${LIBSOLVENT_KOKKOS_FFT_ENABLE_ONEMKL} CACHE BOOL "" FORCE)
  set(KokkosFFT_ENABLE_DISTRIBUTED OFF)
  # Immutable commit for Kokkos-FFT v2.0.0.
  CPMAddPackage(NAME KokkosFFT GITHUB_REPOSITORY kokkos/kokkos-fft
                VERSION 2.0.0
                FIND_PACKAGE_ARGUMENTS "EXACT CONFIG"
                GIT_TAG 28cbdc0bb8e5205992c42d82b63716fe56a8f058
                OPTIONS "KokkosFFT_ENABLE_TESTS OFF;KokkosFFT_ENABLE_EXAMPLES OFF")
  _solventkernals_record_dependency(KokkosFFT)
endif()

set(_LIBSOLVENT_SOURCES
  src/surface_cpcm.cpp
  src/cosmo_charge_equilibrium.cpp
  src/cosmo_family_query.cpp
  src/cpu.cpp
  src/hessian_work.cpp
  src/continuum_boundary.cpp
  src/derivatives.cpp
  src/geometry.cpp
  src/sasa_area.cpp
  src/swig_pcm.cpp
  src/reaction_potential.cpp
  src/models.cpp
  src/parallel.cpp
  src/partition.cpp
  src/rism.cpp
  src/rism_grid.cpp
  src/rism_long_range.cpp
  src/rism_phases.cpp
  src/rism_reference_phases.cpp
  src/rism_mpi.cpp
  src/rism_io.cpp
  src/rism_xvv.cpp
  src/rism_xvv_mpi.cpp
  src/solvent.cpp
  src/validation.cpp
)
if(LIBSOLVENT_CUDA_RISM_ONLY)
  list(APPEND _LIBSOLVENT_SOURCES src/cuda_rism_only_stubs.cpp)
else()
  list(APPEND _LIBSOLVENT_SOURCES
       src/continuum_matrix_free.cpp
       src/swig_matrix_free.cpp
       src/swig_sphere_inverse.cpp
       src/swig_cosmo_energy_bound.cpp
       src/cosmo_response_family.cpp
       src/kh_charging_path.cpp
       src/oz_linear_response.cpp
       src/rism_oz.cpp
       src/rism_oz_mpi.cpp)
endif()
add_library(SolventKernals ${_LIBSOLVENT_SOURCES})
add_library(SolventKernals::SolventKernals ALIAS SolventKernals)
add_library(libsolvent::libsolvent ALIAS SolventKernals)
add_library(libsolvent ALIAS SolventKernals)
if(LIBSOLVENT_CUDA_RISM_ONLY)
  target_compile_definitions(SolventKernals PRIVATE LIBSOLVENT_CUDA_RISM_ONLY=1)
endif()

target_include_directories(SolventKernals PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
# Public kernel headers belong to the selected package prefix. Treat them
# as ordinary includes when imported so a user's generic -I search directory
# cannot take precedence merely because imported targets default to SYSTEM.
# IMPORTED_NO_SYSTEM keeps exports usable by the supported CMake 3.24 clients;
# EXPORT_NO_SYSTEM also declares the modern equivalent when available.
set_target_properties(SolventKernals PROPERTIES
  NO_SYSTEM_FROM_IMPORTED ON IMPORTED_NO_SYSTEM ON)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
  set_target_properties(SolventKernals PROPERTIES EXPORT_NO_SYSTEM ON)
endif()
target_compile_features(SolventKernals PUBLIC cxx_std_20)
target_compile_options(SolventKernals PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>)

target_link_libraries(SolventKernals
  PUBLIC Kokkos::kokkos
  PRIVATE Kokkos::kokkoskernels KokkosFFT::fft)
target_compile_definitions(SolventKernals PUBLIC
  LIBSOLVENT_HAS_KOKKOS=1 LIBSOLVENT_HAS_KOKKOS_KERNELS=1 LIBSOLVENT_HAS_KOKKOS_FFT=1)

if(LIBSOLVENT_BUILD_PYTHON)
  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  set(PYBIND11_FINDPYTHON ON)  # use the same selected interpreter for the extension ABI
  # Immutable pybind11 v2.13.6 commit. The declaration is mirrored in the
  # source-controlled CPM lock so enabling Python cannot silently select a
  # moving dependency.
  CPMAddPackage(NAME pybind11 GITHUB_REPOSITORY pybind/pybind11
                GIT_TAG a2e59f0e7065404b44dfe92a28aca47ba1378dc4
                OPTIONS "PYBIND11_TEST OFF")
  pybind11_add_module(_libsolvent MODULE python/libsolvent_bindings.cpp
                                         python/hessian_work_bindings.cpp
                                         python/surface_cpcm_bindings.cpp)
  target_compile_definitions(_libsolvent PRIVATE SOLVENTKERNALS_VERSION="${PROJECT_VERSION}")
  target_link_libraries(_libsolvent PRIVATE libsolvent::libsolvent)
  target_compile_features(_libsolvent PRIVATE cxx_std_20)
  set(_LIBSOLVENT_PYTHON_BUILD_DIR
      "${CMAKE_CURRENT_BINARY_DIR}/python/libsolvent")
  file(MAKE_DIRECTORY "${_LIBSOLVENT_PYTHON_BUILD_DIR}")
  set_target_properties(_libsolvent PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${_LIBSOLVENT_PYTHON_BUILD_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${_LIBSOLVENT_PYTHON_BUILD_DIR}")
  foreach(_module __init__.py pyscf_pcm.py pyscf_surface.py)
    configure_file("python/solventkernals/${_module}"
                   "${CMAKE_CURRENT_BINARY_DIR}/python/solventkernals/${_module}" COPYONLY)
  endforeach()
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/python/libsolvent/__init__.py"
                 "${_LIBSOLVENT_PYTHON_BUILD_DIR}/__init__.py" COPYONLY)
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/python/libsolvent/pyscf_pcm.py"
                 "${_LIBSOLVENT_PYTHON_BUILD_DIR}/pyscf_pcm.py" COPYONLY)
endif()

if(LIBSOLVENT_BUILD_TESTS AND BUILD_TESTING)
  foreach(contract IN ITEMS cpu_api hessian_work)
    add_executable(SolventKernals_${contract} tests/${contract}.cpp)
    target_link_libraries(SolventKernals_${contract} PRIVATE SolventKernals::SolventKernals)
    add_test(NAME SolventKernals.${contract} COMMAND SolventKernals_${contract})
  endforeach()
  if(NOT LIBSOLVENT_CUDA_RISM_ONLY)
    foreach(contract IN ITEMS swig_operator oz_real_fft swig_reciprocal oz_stencil_transport swig_cosmo_energy_bound surface_cpcm cosmo_response_family cosmo_charge_equilibrium oz_linear_response kh_charging_path)
      add_executable(SolventKernals_${contract} tests/${contract}.cpp)
      target_link_libraries(SolventKernals_${contract} PRIVATE SolventKernals::SolventKernals)
      add_test(NAME SolventKernals.${contract} COMMAND SolventKernals_${contract})
      set_tests_properties(SolventKernals.${contract} PROPERTIES LABELS "regression;physics")
    endforeach()
    target_include_directories(SolventKernals_kh_charging_path PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_include_directories(SolventKernals_swig_reciprocal PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_include_directories(SolventKernals_swig_operator PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  endif()
  if(LIBSOLVENT_BUILD_PYTHON)
    foreach(contract IN ITEMS cpu_api hessian_work)
      add_test(NAME SolventKernals.python.${contract}
        COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/python"
                "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/${contract}.py")
    endforeach()
    add_test(NAME SolventKernals.python.pyscf_surface
      COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/python"
              "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/pyscf_surface.py")
    set_tests_properties(SolventKernals.python.pyscf_surface PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  add_executable(SolventKernals_contract tests/kernel_contract.cpp)
  target_link_libraries(SolventKernals_contract PRIVATE SolventKernals::SolventKernals)
  add_test(NAME SolventKernals.host_contract COMMAND SolventKernals_contract)
  add_executable(libsolvent_api_contract_test tests/api_contract.cpp)
  target_link_libraries(libsolvent_api_contract_test PRIVATE libsolvent::libsolvent)
  add_test(NAME libsolvent.api_contract COMMAND libsolvent_api_contract_test)
  set_tests_properties(libsolvent.api_contract PROPERTIES LABELS "regression;api")
  add_executable(libsolvent_hessian_reference_contract_test
                 tests/hessian_reference_contract.cpp)
  target_link_libraries(libsolvent_hessian_reference_contract_test
                        PRIVATE libsolvent::libsolvent)
  add_test(NAME libsolvent.hessian_reference_contract
           COMMAND libsolvent_hessian_reference_contract_test)
  set_tests_properties(libsolvent.hessian_reference_contract PROPERTIES
                       LABELS "regression;derivatives;hessian"
                       TIMEOUT 120)
  add_executable(libsolvent_rism_long_range_contract_test
                 tests/rism_long_range_contract.cpp)
  target_include_directories(libsolvent_rism_long_range_contract_test
                             PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(libsolvent_rism_long_range_contract_test
                        PRIVATE libsolvent::libsolvent)
  add_test(NAME libsolvent.rism_long_range_contract
           COMMAND libsolvent_rism_long_range_contract_test)
  set_tests_properties(libsolvent.rism_long_range_contract PROPERTIES
                       LABELS "regression;rism;long-range"
                       TIMEOUT 120)
endif()

if(LIBSOLVENT_BUILD_PYTHON)
  install(FILES python/solventkernals/__init__.py python/solventkernals/pyscf_pcm.py
                python/solventkernals/pyscf_surface.py
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/python/solventkernals")
  install(TARGETS _libsolvent
          LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/python/libsolvent"
          RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}/python/libsolvent")
  install(FILES python/libsolvent/__init__.py
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/python/libsolvent")
  install(FILES python/libsolvent/pyscf_pcm.py
          DESTINATION "${CMAKE_INSTALL_LIBDIR}/python/libsolvent")
endif()

if(LIBSOLVENT_BUILD_EXAMPLES)
  if(NOT LIBSOLVENT_CUDA_RISM_ONLY)
    add_executable(SolventKernals_charge_stability examples/cosmo_charge_stability.cpp)
    target_link_libraries(SolventKernals_charge_stability PRIVATE SolventKernals::SolventKernals)
  endif()
  add_executable(SolventKernals_example examples/kernel.cpp)
  target_link_libraries(SolventKernals_example PRIVATE SolventKernals::SolventKernals)
  add_executable(libsolvent_demo examples/demo.cpp)
  target_link_libraries(libsolvent_demo PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_electrostatic_source_demo examples/electrostatic_source_demo.cpp)
  target_link_libraries(libsolvent_electrostatic_source_demo PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_performance_demo examples/performance_demo.cpp)
  target_link_libraries(libsolvent_performance_demo PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_continuum_performance_demo examples/continuum_performance_demo.cpp)
  target_link_libraries(libsolvent_continuum_performance_demo PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_validation_demo examples/validation_demo.cpp)
  target_link_libraries(libsolvent_validation_demo PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_sasa_validation_demo examples/sasa_validation_demo.cpp)
  target_link_libraries(libsolvent_sasa_validation_demo PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_standard_validation_demo examples/standard_validation_demo.cpp)
  target_link_libraries(libsolvent_standard_validation_demo PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_smd_crosscheck examples/smd_crosscheck.cpp)
  target_link_libraries(libsolvent_smd_crosscheck PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_pcm_crosscheck examples/pcm_crosscheck.cpp)
  target_link_libraries(libsolvent_pcm_crosscheck PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_multisite_rism_demo examples/multisite_rism_demo.cpp)
  target_link_libraries(libsolvent_multisite_rism_demo PRIVATE libsolvent::libsolvent)
  add_executable(libsolvent_rism_oz_demo examples/rism_oz_demo.cpp)
  target_link_libraries(libsolvent_rism_oz_demo PRIVATE libsolvent::libsolvent)
  if(LIBSOLVENT_BUILD_TESTS AND BUILD_TESTING)
    add_test(NAME libsolvent.validation.standard_continuum
             COMMAND libsolvent_standard_validation_demo --serial)
    set_tests_properties(libsolvent.validation.standard_continuum
                         PROPERTIES LABELS "regression;physics;derivatives" TIMEOUT 120)
    add_test(NAME libsolvent.validation.sasa COMMAND libsolvent_sasa_validation_demo)
    set_tests_properties(libsolvent.validation.sasa PROPERTIES LABELS "regression;geometry;derivatives")
    add_test(NAME libsolvent.validation.cpu
             COMMAND libsolvent_validation_demo --serial --grid 8 --surface 12)
    set_tests_properties(libsolvent.validation.cpu PROPERTIES
      LABELS "regression;cpu")
    add_test(NAME libsolvent.validation.hessian.cpu
             COMMAND libsolvent_validation_demo --serial --grid 6 --surface 8 --hessian)
    set_tests_properties(libsolvent.validation.hessian.cpu PROPERTIES
      LABELS "regression;cpu;derivatives"
      TIMEOUT 120)
    add_test(NAME libsolvent.validation.kokkos
             COMMAND libsolvent_validation_demo --grid 8 --surface 12)
    set_tests_properties(libsolvent.validation.kokkos PROPERTIES
      LABELS "regression;kokkos"
      ENVIRONMENT "OMP_PROC_BIND=spread;OMP_PLACES=threads")
    add_test(NAME libsolvent.validation.hessian.kokkos
             COMMAND libsolvent_validation_demo --grid 6 --surface 8 --hessian)
    set_tests_properties(libsolvent.validation.hessian.kokkos PROPERTIES
      LABELS "regression;kokkos;derivatives"
      ENVIRONMENT "OMP_PROC_BIND=spread;OMP_PLACES=threads"
      TIMEOUT 120)
  endif()
endif()

install(TARGETS SolventKernals EXPORT SolventKernalsTargets)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES src/data/IntegratorXX-LICENSE.txt
        DESTINATION "${CMAKE_INSTALL_DATADIR}/SolventKernals/licenses")
include(CMakePackageConfigHelpers)
set(_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/SolventKernals")
configure_package_config_file(cmake/SolventKernalsConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/SolventKernalsConfig.cmake" INSTALL_DESTINATION "${_package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/SolventKernalsConfigVersion.cmake"
  COMPATIBILITY SameMajorVersion)
install(EXPORT SolventKernalsTargets NAMESPACE SolventKernals:: DESTINATION "${_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/SolventKernalsConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/SolventKernalsConfigVersion.cmake"
        DESTINATION "${_package_dir}")
# Forward existing find_package(libsolvent) clients to the same kernel target.
install(FILES cmake/libsolventConfig.cmake DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libsolvent")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/SolventKernalsConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libsolvent" RENAME libsolventConfigVersion.cmake)
