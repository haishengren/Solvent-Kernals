cmake_minimum_required(VERSION 3.24)
project(solventkernals_mpi_host LANGUAGES CXX)
set(CMAKE_CXX_EXTENSIONS OFF)

# MPI belongs to the application; installing SolventKernals does not require it.
find_package(SolventKernals 0.2 CONFIG REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)
add_executable(host_hessian main.cpp)
set_property(TARGET host_hessian PROPERTY NO_SYSTEM_FROM_IMPORTED ON)
target_link_libraries(host_hessian PRIVATE SolventKernals::SolventKernals MPI::MPI_CXX)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME host_mpi.multiple_senders COMMAND
    ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
    $<TARGET_FILE:host_hessian> ${MPIEXEC_POSTFLAGS} --worker cpu --check)
  set_tests_properties(host_mpi.multiple_senders PROPERTIES PROCESSORS 3 TIMEOUT 60)

  option(TEST_MPMD_CPU "Test a CPU-only Kokkos build with an MPI launcher supporting ':'" OFF)
  if(TEST_MPMD_CPU)
    # Rank 0 does not start Kokkos. Rank 1 uses the installed Kokkos host space.
    foreach(second_worker IN ITEMS kokkos-cpu cuda)
      add_test(NAME host_mpi.mixed_${second_worker} COMMAND
        ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:host_hessian> ${MPIEXEC_POSTFLAGS} --worker cpu --check
        : ${MPIEXEC_NUMPROC_FLAG} 1
        $<TARGET_FILE:host_hessian> ${MPIEXEC_POSTFLAGS} --worker ${second_worker})
      set_tests_properties(host_mpi.mixed_${second_worker} PROPERTIES PROCESSORS 2 TIMEOUT 60)
    endforeach()
    # An unavailable CUDA backend on rank 1 must terminate the whole job, even
    # while rank 0 is waiting for a column. A timeout is always a test failure.
    set_tests_properties(host_mpi.mixed_cuda PROPERTIES WILL_FAIL TRUE)
  endif()
endif()
