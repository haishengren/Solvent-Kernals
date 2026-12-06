#pragma once

#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>

#include <cstdio>

namespace libsolvent::examples {

namespace detail {
inline int example_mpi_thread_level = MPI_THREAD_SINGLE;
} // namespace detail

inline int mpi_thread_level_provided() {
  return detail::example_mpi_thread_level;
}

// All MPI calls remain on the main thread. Request the matching protocol
// before Kokkos initialization or any CDS/RISM host worker can start.
inline bool initialize_mpi_example(int* argc, char*** argv) {
  int provided = MPI_THREAD_SINGLE;
  MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided);
  detail::example_mpi_thread_level = provided;
  int minimum_provided = provided;
  MPI_Allreduce(MPI_IN_PLACE, &minimum_provided, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (minimum_provided < MPI_THREAD_FUNNELED) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
      std::fprintf(stderr,
                   "MPI examples require MPI_THREAD_FUNNELED; minimum provided level is %d\n",
                   minimum_provided);
    MPI_Finalize();
    return false;
  }
  return true;
}

} // namespace libsolvent::examples
#endif // LIBSOLVENT_HAS_MPI
