#include "libsolvent/derivatives.hpp"

#include "hessian.hpp"
#include "hessian_displacement.hpp"
#include "libsolvent/model.hpp"
#include "libsolvent/validation.hpp"
#include "reaction_potential.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent {
namespace {

// Match the collective status protocol used by the solver. In serial mode
// retain the original exception; in MPI mode no rank can enter the next
// displaced solve until every rank has completed this local phase.
template <class Function>
void hessian_local_phase(bool distributed, const char *message,
                         Function &&function) {
  if (!distributed) {
    std::forward<Function>(function)();
    return;
  }
  bool valid = true;
  try {
    std::forward<Function>(function)();
  } catch (...) {
    valid = false;
  }
  detail::reaction_collective_status(valid, true, message);
}

} // namespace

std::vector<double> finite_difference_hessian_reference(
    const SolvationRequest &request, double displacement) {
  const bool distributed = mpi_runtime_initialized() &&
      (request.parallel.backend == ParallelBackend::MPI ||
       request.parallel.backend == ParallelBackend::Auto);
  std::optional<SolvationRequest> displaced;
  std::size_t atom_count = 0, degrees = 0;
  hessian_local_phase(distributed,
      "MPI finite-difference Hessian input validation or request copy failed on a rank",
      [&] {
        if (!std::isfinite(displacement) || displacement <= 0.0)
          throw std::invalid_argument(
              "finite-difference Hessian displacement must be finite and positive");

        // Validate as a Hessian request even when the caller asks for an
        // energy or gradient, including the (3N)^2 output size.
        displaced.emplace(request);
        displaced->derivatives = DerivativeLevel::Hessian;
        validate_request(*displaced);
        validate_parallel_backend(request.parallel);
        atom_count = request.molecule.atoms.size();
        if (atom_count > std::numeric_limits<std::size_t>::max() / 3)
          throw std::length_error(
              "finite-difference Hessian dimension exceeds the addressable range");
        degrees = atom_count * 3;
        if (degrees != 0 &&
            degrees > std::numeric_limits<std::size_t>::max() / degrees)
          throw std::length_error(
              "finite-difference Hessian storage exceeds the addressable range");
        displaced->derivatives = DerivativeLevel::Gradient;
        displaced->reaction_potential_points.clear();
      });

#ifdef LIBSOLVENT_HAS_MPI
  if (distributed) {
    // Agree on the loop count and solver branch before any rank can skip a
    // column or enter a different model's startup collective. Physical input
    // and execution-space agreement remains owned by each public solve().
    const unsigned long long controls[4] = {
        static_cast<unsigned long long>(atom_count),
        static_cast<unsigned long long>(request.model),
        static_cast<unsigned long long>(request.parallel.backend),
        request.model == ModelKind::RISM3D
            ? static_cast<unsigned long long>(request.rism_equation) : 0ULL};
    unsigned long long minimum[4]{}, maximum[4]{};
    MPI_Allreduce(controls, minimum, 4, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(controls, maximum, 4, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                  MPI_COMM_WORLD);
    for (std::size_t i = 0; i < 4; ++i) {
      if (minimum[i] != maximum[i])
        throw std::invalid_argument(
            "MPI finite-difference Hessian ranks disagree on dimensions or solver dispatch");
    }
    double smallest_step = 0.0, largest_step = 0.0;
    MPI_Allreduce(&displacement, &smallest_step, 1, MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&displacement, &largest_step, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    if (smallest_step != largest_step)
      throw std::invalid_argument(
          "MPI finite-difference Hessian ranks disagree on displacement");
  }
#endif

  std::vector<double> hessian;
  hessian_local_phase(distributed,
      "MPI finite-difference Hessian output allocation failed on a rank",
      [&] { hessian.resize(degrees * degrees, 0.0); });

  for (std::size_t column = 0; column < degrees; ++column) {
    const std::size_t atom = column / 3;
    const std::size_t axis = column % 3;
    double &position = detail::cartesian_coordinate(displaced->molecule.atoms[atom].position, axis);
    const double original = position;
    double negative = 0.0;
    hessian_local_phase(distributed,
        "MPI finite-difference Hessian displacement is not representable on a rank",
        [&] {
          const auto positions = detail::displaced_coordinates(original, displacement);
          position = positions.first;
          negative = positions.second;
        });

    const SolvationResult plus_result = solve(*displaced);
    hessian_local_phase(distributed,
        "MPI finite-difference Hessian positive gradient is invalid on a rank",
        [&] {
          detail::validate_reference_gradient(plus_result, atom_count);
          position = negative;
        });
    const SolvationResult minus_result = solve(*displaced);
    hessian_local_phase(distributed,
        "MPI finite-difference Hessian column is invalid on a rank",
        [&] {
          detail::validate_reference_gradient(minus_result, atom_count);
          for (std::size_t row = 0; row < degrees; ++row) {
            hessian[row * degrees + column] = detail::hessian_entry(
                plus_result.gradient[row / 3], minus_result.gradient[row / 3],
                row % 3, displacement);
          }
          position = original;
        });
  }

  hessian_local_phase(distributed,
      "MPI finite-difference Hessian symmetrization failed on a rank",
      [&] {
        detail::symmetrize_hessian(hessian, degrees);
        for (double value : hessian) {
          if (!std::isfinite(value))
            throw std::runtime_error(
                "finite-difference Hessian symmetrization contains a non-finite entry");
        }
      });
  return hessian;
}

} // namespace libsolvent
