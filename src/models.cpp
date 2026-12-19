#include "SolventKernals/SolventKernals.hpp"
#include "rism_local.hpp"
#include "libsolvent/model.hpp"
#include "libsolvent/geometry.hpp"
#include "libsolvent/sasa.hpp"
#include "libsolvent/parallel.hpp"
#include "libsolvent/partition.hpp"
#include "libsolvent/rism.hpp"
#include "libsolvent/validation.hpp"
#include "libsolvent/continuum_calibration.hpp"
#include "libsolvent/smd_cds_calibration.hpp"
#include "continuum_boundary.hpp"
#include "swig_pcm.hpp"
#include "swig_matrix_free.hpp"
#include "hessian.hpp"
#include "mpi_surface.hpp"
#include "reaction_potential.hpp"
#include "continuum_calibration_internal.hpp"
#include "sasa_internal.hpp"
#include "host_work.hpp"
#include "solvation_operation.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#ifdef LIBSOLVENT_HAS_KOKKOS_KERNELS
#include <KokkosSparse_CrsMatrix.hpp>
#include <KokkosSparse_gmres.hpp>
#endif
#endif
#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent::detail {
thread_local bool solvation_operation_agreed = false;

void agree_solvation_operation(const SolvationRequest& request, unsigned operation) {
#ifdef LIBSOLVENT_HAS_MPI
  if (solvation_operation_agreed || !mpi_runtime_initialized()) return;
  // Every collective solve starts with the same datatype and count before
  // entering model-specific protocols (which have different message shapes).
  const unsigned long long controls[5] = {
      static_cast<unsigned long long>(request.model),
      static_cast<unsigned long long>(request.parallel.backend),
      request.model == ModelKind::RISM3D
          ? static_cast<unsigned long long>(request.rism_equation) : 0ULL,
      static_cast<unsigned long long>(request.continuum_cavity), operation};
  unsigned long long smallest[5]{}, largest[5]{};
  MPI_Allreduce(controls, smallest, 5, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(controls, largest, 5, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  for (std::size_t i = 0; i < 5; ++i)
    if (smallest[i] != largest[i])
      throw std::invalid_argument("MPI ranks disagree on public operation, model, equation or cavity dispatch");
#else
  (void)request;
  (void)operation;
#endif
}
} // namespace libsolvent::detail

namespace libsolvent {
namespace {
constexpr double pi = 3.1415926535897932384626433832795;
constexpr double coulomb_prefactor = 14.3996454784255; // eV Å / e^2
constexpr double kcal_to_ev = 0.0433641042418; // eV per kcal/mol

// solve() performs collective agreement before local validation.  Keep that
// fact in the calling thread so the direct model-object API can perform the
// same check without doubling solve()'s collectives.
thread_local bool continuum_request_agreed = false;

class ContinuumAgreementScope final {
  bool previous_;

public:
  explicit ContinuumAgreementScope(bool agreed)
      : previous_(continuum_request_agreed) {
    continuum_request_agreed = agreed;
  }
  ~ContinuumAgreementScope() { continuum_request_agreed = previous_; }
};

double distance(const Vec3& a, const Vec3& b) { return std::max(norm(a-b), 1e-8); }

// SolventParameters is a public value type, so callers may construct one
// directly instead of going through solvent_parameters().  Keep the SMD water
// branch consistent for those requests too: the generated table lookup is
// case-insensitive and ignores surrounding whitespace, and the model must
// apply the same rule when deciding whether the aqueous special coefficients
// are active.
std::string normalized_solvent_name(std::string_view value) {
  std::string normalized;
  normalized.reserve(value.size());
  bool pending_space = false;
  for (const unsigned char character : value) {
    if (std::isspace(character)) {
      if (!normalized.empty()) pending_space = true;
      continue;
    }
    if (pending_space) {
      normalized.push_back(' ');
      pending_space = false;
    }
    normalized.push_back(static_cast<char>(std::tolower(character)));
  }
  return normalized;
}

bool is_water_solvent(const SolventParameters& solvent) {
  const auto name = normalized_solvent_name(solvent.name);
  return name == "water" || name == "h2o";
}

#ifdef LIBSOLVENT_HAS_MPI

void agree_continuum_control(const SolvationRequest& request) {
  const unsigned long long controls[25] = {
      static_cast<unsigned long long>(request.model),
      static_cast<unsigned long long>(request.derivatives),
      static_cast<unsigned long long>(request.surface_points_per_atom),
      static_cast<unsigned long long>(request.molecule.atoms.size()),
      static_cast<unsigned long long>(request.molecule.bonds.size()),
      static_cast<unsigned long long>(electrostatic_source_count(request)),
      static_cast<unsigned long long>(request.electron_density.size()),
      static_cast<unsigned long long>(request.electrostatic_sources.size()),
      static_cast<unsigned long long>(request.continuum_solver),
      static_cast<unsigned long long>(request.continuum_iteration.max_iterations),
      static_cast<unsigned long long>(request.continuum_iteration.restart),
      static_cast<unsigned long long>(request.parallel.backend),
      static_cast<unsigned long long>(request.parallel.accelerator),
      static_cast<unsigned long long>(request.parallel.halo_transport),
      request.parallel.deterministic ? 1ULL : 0ULL,
      request.parallel.distributed_fft ? 1ULL : 0ULL,
      static_cast<unsigned long long>(request.parallel.tile_size),
      static_cast<unsigned long long>(request.smd_radii_mode),
      request.use_density_cavity ? 1ULL : 0ULL,
      request.use_density_isosurface ? 1ULL : 0ULL,
      static_cast<unsigned long long>(request.density_isosurface_samples),
      request.solvent.smd_parameterized ? 1ULL : 0ULL,
      static_cast<unsigned long long>(request.continuum_cavity),
      static_cast<unsigned long long>(request.swig.lebedev_points),
      static_cast<unsigned long long>(request.parallel.smd_cds_partition)};
  unsigned long long smallest[25]{}, largest[25]{};
  MPI_Allreduce(controls, smallest, 25, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(controls, largest, 25, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  for (int i = 0; i < 25; ++i) {
    if (smallest[i] != largest[i])
      throw std::invalid_argument(
          "MPI continuum ranks disagree on dimensions or dispatch controls");
  }

  const double parameters[17] = {
      request.solvent.dielectric,
      request.solvent.probe_radius,
      request.solvent.smd_probe_radius,
      request.solvent.temperature,
      request.solvent.surface_tension,
      request.solvent.dispersion_surface_coefficient,
      request.solvent.repulsion_surface_coefficient,
      request.solvent.smd_refractive_index,
      request.solvent.smd_hbond_acidity,
      request.solvent.smd_hbond_basicity,
      request.solvent.smd_aromaticity,
      request.solvent.smd_halogenicity,
      request.solvent.smd_macroscopic_surface_tension,
      request.solvent.cosmo_dielectric_offset,
      request.cavity_density_threshold,
      request.cavity_density_width,
      request.continuum_iteration.relative_tolerance};
  bool finite = true;
  for (double value : parameters) finite = finite && std::isfinite(value);
  for (const auto &atom : request.molecule.atoms) {
    finite = finite && std::isfinite(atom.charge) && std::isfinite(atom.radius) &&
             std::isfinite(atom.position.x) && std::isfinite(atom.position.y) &&
             std::isfinite(atom.position.z) && std::isfinite(atom.rism_lj_sigma) &&
             std::isfinite(atom.rism_lj_epsilon);
  }
  for_each_electrostatic_source(
      request, [&](const Vec3 &position, double charge) {
        finite = finite && std::isfinite(position.x) &&
                 std::isfinite(position.y) && std::isfinite(position.z) &&
                 std::isfinite(charge);
      });
  for (const auto &point : request.electron_density) {
    finite = finite && std::isfinite(point.position.x) &&
             std::isfinite(point.position.y) && std::isfinite(point.position.z) &&
             std::isfinite(point.density) && std::isfinite(point.weight);
  }
  int finite_status = finite ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &finite_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!finite_status)
    throw std::invalid_argument(
        "MPI continuum request contains non-finite physical data on a rank");
  double minimum[17]{}, maximum[17]{};
  MPI_Allreduce(parameters, minimum, 17, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(parameters, maximum, 17, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  for (int i = 0; i < 17; ++i) {
    if (minimum[i] != maximum[i])
      throw std::invalid_argument(
          "MPI continuum ranks disagree on physical or solver settings");
  }

  const int local_kokkos = use_kokkos(request.parallel) ? 1 : 0;
  int smallest_kokkos = 0, largest_kokkos = 0;
  MPI_Allreduce(&local_kokkos, &smallest_kokkos, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local_kokkos, &largest_kokkos, 1, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  // MatrixFree uses the same Krylov, matvec and output collective protocol
  // for host and device policies. Other continuum implementations still
  // require a uniform initialized execution space.
  if (smallest_kokkos != largest_kokkos &&
      request.continuum_solver != ContinuumSolver::MatrixFree)
    throw std::invalid_argument(
        "MPI continuum ranks disagree on the initialized execution space");

  static_assert(sizeof(double) == sizeof(std::uint64_t) &&
                std::numeric_limits<double>::is_iec559);
  std::uint64_t fingerprint = UINT64_C(14695981039346656037);
  auto word = [&](std::uint64_t value) {
    fingerprint = (fingerprint ^ value) * UINT64_C(1099511628211);
  };
  auto scalar = [&](double value) {
    word(value == 0.0 ? 0 : std::bit_cast<std::uint64_t>(value));
  };
  auto size = [&](std::size_t value) {
    word(static_cast<std::uint64_t>(value));
  };
  word(!request.electrostatic_sources.empty() ? 2
       : !request.electron_density.empty()    ? 1
                                              : 0);
  for (const auto& atom : request.molecule.atoms) {
    word(static_cast<std::uint64_t>(atom.atomic_number));
    scalar(atom.charge);
    scalar(atom.radius);
    scalar(atom.position.x);
    scalar(atom.position.y);
    scalar(atom.position.z);
    scalar(atom.rism_lj_sigma);
    scalar(atom.rism_lj_epsilon);
  }
  for (const auto& bond : request.molecule.bonds) {
    size(bond.first);
    size(bond.second);
    word(static_cast<std::uint64_t>(bond.order));
  }
  for_each_electrostatic_source(request,
                                [&](const Vec3& position, double charge) {
                                  scalar(position.x);
                                  scalar(position.y);
                                  scalar(position.z);
                                  scalar(charge);
                                });
  for (const auto& point : request.electron_density) {
    scalar(point.position.x);
    scalar(point.position.y);
    scalar(point.position.z);
    scalar(point.density);
    scalar(point.weight);
  }
  word(static_cast<std::uint64_t>(request.solvent.name.size()));
  for (unsigned char character : request.solvent.name) word(character);
  std::uint64_t smallest_fingerprint = 0, largest_fingerprint = 0;
  MPI_Allreduce(&fingerprint, &smallest_fingerprint, 1, MPI_UINT64_T, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&fingerprint, &largest_fingerprint, 1, MPI_UINT64_T, MPI_MAX,
                MPI_COMM_WORLD);
  if (smallest_fingerprint != largest_fingerprint)
    throw std::invalid_argument(
        "MPI continuum ranks disagree on molecular or electrostatic source data");

  // Validation normally happens after this agreement phase.  Perform a
  // collective pre-validation as well, so a range/shape error on one rank
  // cannot leave the other ranks entering a later collective by themselves.
  int rank = 0, world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  std::array<char, 4097> message{};
  int valid = 1;
  try {
    validate_request(request);
    validate_parallel_backend(request.parallel);
  } catch (const std::exception& exception) {
    valid = 0;
    std::strncpy(message.data(), exception.what(), message.size() - 1);
  } catch (...) {
    valid = 0;
    std::strcpy(message.data(), "unknown continuum request validation error");
  }
  const int candidate = valid ? world : rank;
  int first_failure = world;
  MPI_Allreduce(&candidate, &first_failure, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (first_failure != world) {
    int length = rank == first_failure
                     ? static_cast<int>(std::strlen(message.data()))
                     : 0;
    MPI_Bcast(&length, 1, MPI_INT, first_failure, MPI_COMM_WORLD);
    MPI_Bcast(message.data(), length, MPI_CHAR, first_failure,
              MPI_COMM_WORLD);
    throw std::invalid_argument(std::string("MPI continuum request validation failed: ") +
                                message.data());
  }
}
#endif

void validate_continuum_calibration_input(
    const SolvationRequest& request, const ContinuumCalibrationOptions& options) {
  if (request.model != ModelKind::IEFPCM && request.model != ModelKind::COSMO &&
      request.model != ModelKind::SMD)
    throw std::invalid_argument("continuum capacity calibration requires IEFPCM, COSMO or SMD");
  if (request.continuum_solver != ContinuumSolver::MatrixFree)
    throw std::invalid_argument("continuum capacity calibration requires MatrixFree");
  if (request.continuum_cavity != ContinuumCavity::HardSphere &&
      request.continuum_cavity != ContinuumCavity::SWIG)
    throw std::invalid_argument("continuum capacity calibration requires HardSphere or SWIG");
  if (request.parallel.continuum_rank_weight != 1.0)
    throw std::invalid_argument("continuum capacity calibration requires continuum_rank_weight == 1");
  if (options.sample_rows == 0 || options.repeats == 0 || options.max_iterations_per_sample == 0)
    throw std::invalid_argument("continuum calibration sample_rows, repeats and max_iterations_per_sample must be positive");
  if (!std::isfinite(options.minimum_seconds) || options.minimum_seconds <= 0.0)
    throw std::invalid_argument("continuum calibration minimum_seconds must be finite and positive");
}

#ifdef LIBSOLVENT_HAS_MPI
void agree_continuum_calibration_options(
    const SolvationRequest& request, const ContinuumCalibrationOptions& options) {
  // Every local failure is resolved before the following options collectives.
  int rank = 0, world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  std::array<char, 4097> message{};
  int valid = 1;
  try { validate_continuum_calibration_input(request, options); }
  catch (const std::exception& error) {
    valid = 0; std::strncpy(message.data(), error.what(), message.size() - 1);
  } catch (...) {
    valid = 0; std::strcpy(message.data(), "unknown continuum calibration validation error");
  }
  const int candidate = valid ? world : rank;
  int first_failure = world;
  MPI_Allreduce(&candidate, &first_failure, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (first_failure != world) {
    int length = rank == first_failure ? static_cast<int>(std::strlen(message.data())) : 0;
    MPI_Bcast(&length, 1, MPI_INT, first_failure, MPI_COMM_WORLD);
    MPI_Bcast(message.data(), length, MPI_CHAR, first_failure, MPI_COMM_WORLD);
    throw std::invalid_argument(std::string("MPI continuum calibration validation failed: ") + message.data());
  }
  static_assert(sizeof(std::size_t) <= sizeof(unsigned long long));
  const unsigned long long controls[4] = {
      static_cast<unsigned long long>(options.sample_rows),
      static_cast<unsigned long long>(options.warmup),
      static_cast<unsigned long long>(options.repeats),
      static_cast<unsigned long long>(options.max_iterations_per_sample)};
  unsigned long long minimum[4]{}, maximum[4]{};
  MPI_Allreduce(controls, minimum, 4, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(controls, maximum, 4, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  for (std::size_t i = 0; i < 4; ++i)
    if (minimum[i] != maximum[i])
      throw std::invalid_argument("MPI continuum calibration ranks disagree on sampling controls");
  double min_seconds = options.minimum_seconds, max_seconds = options.minimum_seconds;
  MPI_Allreduce(MPI_IN_PLACE, &min_seconds, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &max_seconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (min_seconds != max_seconds)
    throw std::invalid_argument("MPI continuum calibration ranks disagree on minimum_seconds");
}
#endif

void preflight_model_object(const SolvationRequest& request, ModelKind expected,
                            const char* mismatch_message) {
#ifdef LIBSOLVENT_HAS_MPI
  const bool mpi_requested = request.parallel.backend == ParallelBackend::MPI ||
      (request.parallel.backend == ParallelBackend::Auto && mpi_runtime_initialized());
  if (!continuum_request_agreed && mpi_requested && mpi_runtime_initialized()) {
    // All direct model objects start with solve()'s common dispatch packet,
    // before a local mismatch can split continuum and RISM protocols.
    detail::agree_solvation_operation(request, 3);
    const unsigned long long control[2] = {
        static_cast<unsigned long long>(expected),
        request.model == expected ? 1ULL : 0ULL};
    unsigned long long minimum[2]{}, maximum[2]{};
    MPI_Allreduce(control, minimum, 2, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(control, maximum, 2, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                  MPI_COMM_WORLD);
    if (minimum[0] != maximum[0])
      throw std::invalid_argument("MPI ranks disagree on the direct model object kind");
    if (!minimum[1]) throw std::invalid_argument(mismatch_message);
    return;
  }
#endif
  if (request.model != expected) throw std::invalid_argument(mismatch_message);
}

double cosmo_dielectric_scale(const SolventParameters& solvent) {
  const double eps = std::max(solvent.dielectric, 1.0);
  // Division before addition avoids overflow for finite, very large inputs.
  return (1.0 - 1.0 / eps) / (1.0 + solvent.cosmo_dielectric_offset / eps);
}

std::vector<double> point_charge_surface_approximation(const SolvationRequest& request,
                                                       const std::vector<SurfacePoint>& surface,
                                                       bool conductor,
                                                       double* energy = nullptr) {
  constexpr double pi = 3.1415926535897932384626433832795;
  const double eps = std::max(request.solvent.dielectric, 1.0);
  const double screening = conductor ? 1.0 : (1.0 - 1.0/eps);
  std::vector<double> charges(surface.size(), 0.0);
  double accumulated_energy = 0.0;
  for (std::size_t s = 0; s < surface.size(); ++s) {
    double potential = 0.0;
    for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
      potential += charge / distance(surface[s].position, position);
    });
    const double local_radius = std::max(
        norm(surface[s].position - request.molecule.atoms[surface[s].atom_index].position),
        1.0e-12);
    charges[s] = -screening * potential * surface[s].area /
                 (4.0 * pi * local_radius);
    accumulated_energy += 0.5 * coulomb_prefactor * charges[s] * potential;
  }
  if (energy) *energy = accumulated_energy;
  return charges;
}

std::vector<double> gaussian_solve(std::vector<double> matrix, std::vector<double> rhs) {
  const std::size_t n = rhs.size();
  for (std::size_t column = 0; column < n; ++column) {
    std::size_t pivot = column;
    for (std::size_t row = column + 1; row < n; ++row) {
      if (std::abs(matrix[row*n+column]) > std::abs(matrix[pivot*n+column])) pivot = row;
    }
    const double pivot_value = std::abs(matrix[pivot*n+column]);
    if (pivot_value <= std::numeric_limits<double>::epsilon()) {
      throw std::runtime_error("PCM collocation matrix is singular; increase surface resolution or use the approximation solver");
    }
    if (pivot != column) {
      for (std::size_t j = column; j < n; ++j) std::swap(matrix[column*n+j], matrix[pivot*n+j]);
      std::swap(rhs[column], rhs[pivot]);
    }
    for (std::size_t row = column + 1; row < n; ++row) {
      const double factor = matrix[row*n+column] / matrix[column*n+column];
      matrix[row*n+column] = 0.0;
      for (std::size_t j = column + 1; j < n; ++j) matrix[row*n+j] -= factor * matrix[column*n+j];
      rhs[row] -= factor * rhs[column];
    }
  }
  std::vector<double> solution(n, 0.0);
  for (std::size_t i = n; i-- > 0;) {
    double value = rhs[i];
    for (std::size_t j = i + 1; j < n; ++j) value -= matrix[i*n+j] * solution[j];
    solution[i] = value / matrix[i*n+i];
  }
  return solution;
}

#ifdef LIBSOLVENT_HAS_KOKKOS_KERNELS
std::vector<double> kokkos_gmres_solve(const std::vector<double>& matrix,
                                       const std::vector<double>& rhs,
                                       bool& converged) {
  using ExecutionSpace = Kokkos::DefaultExecutionSpace;
  using MemorySpace = typename ExecutionSpace::memory_space;
  using Device = Kokkos::Device<ExecutionSpace, MemorySpace>;
  using Ordinal = int;
  using SizeType = std::size_t;
  using Crs = KokkosSparse::CrsMatrix<double, Ordinal, Device, void, SizeType>;
  using KernelHandle = KokkosKernels::Experimental::KokkosKernelsHandle<SizeType, Ordinal, double,
                                                                         ExecutionSpace, MemorySpace, MemorySpace>;
  const std::size_t n = rhs.size();
  if (n > static_cast<std::size_t>(std::numeric_limits<Ordinal>::max()))
    throw std::length_error("PCM GMRES dimension exceeds its ordinal range");
  if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n)
    throw std::length_error("PCM GMRES dense input exceeds the addressable range");
  const std::size_t nnz = n*n;
  if (matrix.size() != nnz || nnz > std::vector<double>().max_size())
    throw std::invalid_argument("PCM GMRES matrix dimensions are inconsistent");
  Kokkos::View<SizeType*, Device> row_map("pcm_row_map", n+1);
  Kokkos::View<Ordinal*, Device> entries("pcm_entries", nnz);
  Kokkos::View<double*, Device> values("pcm_values", nnz);
  Kokkos::View<double*, Device> b("pcm_rhs", n), x("pcm_solution", n);
  auto h_row_map = Kokkos::create_mirror_view(row_map);
  auto h_entries = Kokkos::create_mirror_view(entries);
  auto h_values = Kokkos::create_mirror_view(values);
  auto h_b = Kokkos::create_mirror_view(b);
  for (std::size_t i = 0; i <= n; ++i) h_row_map(i) = i*n;
  for (std::size_t i = 0; i < n; ++i) {
    h_b(i) = rhs[i];
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t k = i*n+j;
      h_entries(k) = static_cast<Ordinal>(j);
      h_values(k) = matrix[k];
    }
  }
  Kokkos::deep_copy(row_map, h_row_map); Kokkos::deep_copy(entries, h_entries);
  Kokkos::deep_copy(values, h_values); Kokkos::deep_copy(b, h_b); Kokkos::deep_copy(x, 0.0);
  using Graph = KokkosSparse::StaticCrsGraph<Ordinal, Kokkos::LayoutLeft, Device, void, SizeType>;
  Graph graph(entries, row_map);
  Crs sparse_matrix("pcm_boundary", static_cast<Ordinal>(n), values, graph);
  KernelHandle handle;
  const std::size_t restart = std::min<std::size_t>(50, std::max<std::size_t>(1, n));
  handle.create_gmres_handle(restart, 1e-10, 50);
  KokkosSparse::Experimental::gmres(&handle, sparse_matrix, b, x);
  Kokkos::fence();
  const auto gmres_handle = handle.get_gmres_handle();
  using GMRESHandle = std::remove_reference_t<decltype(*gmres_handle)>;
  converged = gmres_handle->get_conv_flag_val() == GMRESHandle::Flag::Conv;
  auto h_x = Kokkos::create_mirror_view(x);
  Kokkos::deep_copy(h_x, x);
  std::vector<double> solution(n);
  for (std::size_t i = 0; i < n; ++i) solution[i] = h_x(i);
  return solution;
}
#endif

bool boundary_residual_acceptable(const std::vector<double>& matrix,
                                  const std::vector<double>& rhs,
                                  const std::vector<double>& solution) {
  const std::size_t n = rhs.size();
  double residual_norm = 0.0, rhs_norm = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    double value = -rhs[i];
    for (std::size_t j = 0; j < n; ++j) value += matrix[i*n+j] * solution[j];
    if (!std::isfinite(value)) return false;
    residual_norm = std::hypot(residual_norm, value);
    rhs_norm = std::hypot(rhs_norm, rhs[i]);
  }
  return std::isfinite(residual_norm) && std::isfinite(rhs_norm) &&
         residual_norm <= 1.0e-8 * std::max(rhs_norm, 1.0e-14);
}

std::vector<double> solve_boundary_system(const SolvationRequest& request,
                                           std::vector<double> matrix,
                                           std::vector<double> rhs) {
#ifdef LIBSOLVENT_HAS_KOKKOS_KERNELS
  if (use_kokkos(request.parallel)) {
    bool converged = false;
    try {
      auto solution = kokkos_gmres_solve(matrix, rhs, converged);
      if (converged && boundary_residual_acceptable(matrix, rhs, solution)) return solution;
    } catch (const std::exception&) {
      // Retain the host reference when GMRES is unavailable or fails.
    }
  }
#else
  (void)request;
#endif
  auto solution = gaussian_solve(matrix, rhs);
  if (!boundary_residual_acceptable(matrix, rhs, solution))
    throw std::runtime_error("continuum boundary solve failed its relative residual check");
  return solution;
}

struct DenseBoundaryState {
  std::vector<double> single_layer;
  std::vector<double> dielectric_matrix;
  std::vector<double> potential;
  std::vector<double> boundary_potential; // t = S*q
  std::vector<double> charges;
};

// IEFPCM: (I - f*B/(2*pi))*S*q = -f*(I - B/(2*pi))*V,
// where B = D*A and f = (eps-1)/(eps+1). Solve first for S*q, then
// for q to avoid constructing B*S. COSMO solves S*q=-V here; its finite
// dielectric correction is applied once by continuum_energy().
DenseBoundaryState solve_dense_boundary(const SolvationRequest& request,
                                        const std::vector<SurfacePoint>& surface,
                                        bool conductor) {
  const double eps = std::max(request.solvent.dielectric, 1.0);
  const std::size_t n = surface.size();
  if (n == 0 || eps == 1.0) {
    DenseBoundaryState state;
    state.charges.resize(n);
    return state;
  }
  auto operators = detail::assemble_continuum_boundary(request, surface, !conductor);
  DenseBoundaryState state{std::move(operators.single_layer),
                           std::move(operators.double_layer_area),
                           std::move(operators.potential), {}, {}};
  std::vector<double> rhs(n);
  if (conductor) {
    for (std::size_t i = 0; i < n; ++i) rhs[i] = -state.potential[i];
  } else {
    const double f = (1.0 - 1.0 / eps) / (1.0 + 1.0 / eps);
    auto& dielectric_matrix = state.dielectric_matrix;
    for (std::size_t i = 0; i < n; ++i) {
      double double_layer_potential = 0.0;
      for (std::size_t j = 0; j < n; ++j) {
        const double b = dielectric_matrix[i*n+j] / (2.0 * pi);
        double_layer_potential += b * state.potential[j];
        dielectric_matrix[i*n+j] = (i == j ? 1.0 : 0.0) - f * b;
      }
      rhs[i] = -f * (state.potential[i] - double_layer_potential);
    }
    rhs = solve_boundary_system(request, dielectric_matrix, std::move(rhs));
  }
  state.boundary_potential = rhs;
  state.charges = solve_boundary_system(request, state.single_layer, std::move(rhs));
  return state;
}

std::vector<double> dense_collocation_surface_charges(const SolvationRequest& request,
                                                      const std::vector<SurfacePoint>& surface,
                                                      bool conductor) {
  return solve_dense_boundary(request, surface, conductor).charges;
}

std::vector<Vec3> dense_boundary_gradient(const SolvationRequest& request,
                                         const std::vector<SurfacePoint>& surface,
                                         bool conductor, DenseBoundaryState state,
                                         std::vector<double>* reaction = nullptr, bool with_gradient = true) {
  const double eps = std::max(request.solvent.dielectric, 1.0);
  const std::size_t n = surface.size();
  if (n == 0 || eps == 1.0) {
    if (reaction) *reaction = detail::sample_continuum_reaction_potential(
        request, surface, state.charges, 0, 0.0, false);
    return with_gradient ? std::vector<Vec3>(request.molecule.atoms.size()) : std::vector<Vec3>{};
  }
  detail::ContinuumBoundaryGradientWeights weights;
  weights.charges = state.charges;
  weights.potential_response.resize(n);
  if (conductor) {
    // S is symmetric, S*q=-V, so S^-T*V=-q. No adjoint solve is needed.
    weights.single_layer_left.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      weights.single_layer_left[i] = -state.charges[i];
      weights.potential_response[i] = 2.0 * state.charges[i];
    }
  } else {
    const double f = (1.0 - 1.0 / eps) / (1.0 + 1.0 / eps);
    // K=M*S. First u=S^-T*V, then lambda=M^-T*u.
    // Since R=(1-f)*I-M, q+R^T*lambda=q+(1-f)*lambda-u.
    weights.single_layer_left = solve_boundary_system(
        request, std::move(state.single_layer), state.potential);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < i; ++j)
        std::swap(state.dielectric_matrix[i*n+j], state.dielectric_matrix[j*n+i]);
    const auto lambda = solve_boundary_system(request, std::move(state.dielectric_matrix),
                                              weights.single_layer_left);
    weights.double_layer_left.resize(n);
    weights.double_layer_right.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      weights.potential_response[i] = state.charges[i] + (1.0 - f) * lambda[i] -
                                      weights.single_layer_left[i];
      weights.double_layer_left[i] = f * lambda[i] / (2.0 * pi);
      weights.double_layer_right[i] = state.potential[i] + state.boundary_potential[i];
    }
  }
  if (reaction) *reaction = detail::sample_continuum_reaction_potential(
      request, surface, weights.potential_response, 0,
      0.5 * (conductor ? cosmo_dielectric_scale(request.solvent) : 1.0), false);
  if (!with_gradient) return {};
  auto gradient = detail::contract_continuum_boundary_gradient(request, surface, weights);
  const double scale = 0.5 * coulomb_prefactor *
                       (conductor ? cosmo_dielectric_scale(request.solvent) : 1.0);
  for (auto& value : gradient) value = value * scale;
  return gradient;
}

std::vector<Vec3> dense_collocation_gradient(const SolvationRequest& request, bool conductor) {
  const auto surface = density_cavity_surface(request);
  return dense_boundary_gradient(request, surface, conductor,
                                 solve_dense_boundary(request, surface, conductor));
}

std::vector<double> reaction_charges(const SolvationRequest& request,
                                     const std::vector<SurfacePoint>& surface,
                                     bool conductor, double* energy = nullptr) {
  if (energy) *energy = 0.0;
  if (request.continuum_solver == ContinuumSolver::DenseCollocation) {
    return dense_collocation_surface_charges(request, surface, conductor);
  }
  std::vector<double> charges(surface.size(), 0.0);
  // A unit dielectric has no reaction field, including the COSMO limit
  // after its dielectric scaling. Avoid evaluating singular source sums
  // only to multiply them by a zero screening coefficient afterwards.
  if (request.solvent.dielectric == 1.0) return charges;
#ifdef LIBSOLVENT_HAS_KOKKOS
  if (use_kokkos(request.parallel)) {
    const double eps = std::max(request.solvent.dielectric, 1.0);
    const double screening = conductor ? 1.0 : (1.0 - 1.0/eps);
    const std::size_t nsource = electrostatic_source_count(request);
    Kokkos::View<double*> atom_x("atom_x", nsource);
    Kokkos::View<double*> atom_y("atom_y", nsource);
    Kokkos::View<double*> atom_z("atom_z", nsource);
    Kokkos::View<double*> atom_q("atom_q", nsource);
    Kokkos::View<double*> point_x("surface_x", surface.size());
    Kokkos::View<double*> point_y("surface_y", surface.size());
    Kokkos::View<double*> point_z("surface_z", surface.size());
    Kokkos::View<double*> point_area("surface_area", surface.size());
    Kokkos::View<double*> point_radius("surface_radius", surface.size());
    auto hx = Kokkos::create_mirror_view(atom_x); auto hy = Kokkos::create_mirror_view(atom_y);
    auto hz = Kokkos::create_mirror_view(atom_z); auto hq = Kokkos::create_mirror_view(atom_q);
    std::size_t source_index = 0;
    for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
      hx(source_index) = position.x; hy(source_index) = position.y;
      hz(source_index) = position.z; hq(source_index) = charge; ++source_index;
    });
    auto spx = Kokkos::create_mirror_view(point_x); auto spy = Kokkos::create_mirror_view(point_y);
    auto spz = Kokkos::create_mirror_view(point_z); auto spa = Kokkos::create_mirror_view(point_area);
    auto spr = Kokkos::create_mirror_view(point_radius);
    for (std::size_t i = 0; i < surface.size(); ++i) {
      spx(i) = surface[i].position.x; spy(i) = surface[i].position.y; spz(i) = surface[i].position.z; spa(i) = surface[i].area;
      spr(i) = std::max(norm(surface[i].position -
                             request.molecule.atoms[surface[i].atom_index].position),
                        1.0e-12);
    }
    Kokkos::deep_copy(atom_x, hx); Kokkos::deep_copy(atom_y, hy); Kokkos::deep_copy(atom_z, hz); Kokkos::deep_copy(atom_q, hq);
    Kokkos::deep_copy(point_x, spx); Kokkos::deep_copy(point_y, spy); Kokkos::deep_copy(point_z, spz); Kokkos::deep_copy(point_area, spa); Kokkos::deep_copy(point_radius, spr);
    Kokkos::View<double*> device_charges("reaction_charge", surface.size());
    double accumulated_energy = 0.0;
    Kokkos::parallel_reduce("libsolvent::pcm_surface_charge", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, surface.size()), KOKKOS_LAMBDA(const std::size_t s, double& energy_sum) {
      double potential = 0.0;
      for (std::size_t a = 0; a < atom_x.extent(0); ++a) {
        const double dx = point_x(s)-atom_x(a), dy = point_y(s)-atom_y(a), dz = point_z(s)-atom_z(a);
        const double r = Kokkos::fmax(Kokkos::sqrt(dx*dx + dy*dy + dz*dz), 1.0e-8);
        potential += atom_q(a) / r;
      }
      const double charge = -screening * potential * point_area(s) /
                            (4.0*pi*point_radius(s));
      device_charges(s) = charge;
      energy_sum += 0.5 * coulomb_prefactor * charge * potential;
    }, accumulated_energy);
    Kokkos::fence();
    auto host_charges = Kokkos::create_mirror_view(device_charges);
    Kokkos::deep_copy(host_charges, device_charges);
    for (std::size_t i = 0; i < surface.size(); ++i) charges[i] = host_charges(i);
    if (energy) *energy = accumulated_energy;
    return charges;
  }
#endif
  return point_charge_surface_approximation(request, surface, conductor, energy);
}

#ifdef LIBSOLVENT_HAS_MPI
// Distributed surface-charge approximation. Each rank owns a contiguous
// tessera range and returns only its local reaction charges, so the expensive
// source-to-surface loop is not replicated across MPI ranks.
std::vector<double> reaction_charges_range(const SolvationRequest& request,
                                           const std::vector<SurfacePoint>& surface,
                                           bool conductor,
                                           std::size_t begin,
                                           std::size_t end,
                                           double* energy = nullptr) {
  begin = std::min(begin, surface.size());
  end = std::min(end, surface.size());
  if (end < begin) end = begin;
  const std::size_t count = end - begin;
  std::vector<double> charges;
  bool charges_allocated = true;
  try {
    charges.resize(count, 0.0);
  } catch (...) {
    charges_allocated = false;
  }
  int charges_status = charges_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &charges_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!charges_status)
    throw std::runtime_error(
        "MPI continuum reaction-charge allocation failed on a rank");
  constexpr double pi = 3.1415926535897932384626433832795;
  const double eps = std::max(request.solvent.dielectric, 1.0);
  const double screening = conductor ? 1.0 : (1.0 - 1.0 / eps);
  if (energy) *energy = 0.0;
  if (eps == 1.0) return charges;
#ifdef LIBSOLVENT_HAS_KOKKOS
  if (use_kokkos(request.parallel)) {
    bool device_success = true;
    double accumulated_energy = 0.0;
    try {
      const std::size_t nsource = electrostatic_source_count(request);
      Kokkos::View<double*> atom_x("mpi_pcm_atom_x", nsource);
      Kokkos::View<double*> atom_y("mpi_pcm_atom_y", nsource);
      Kokkos::View<double*> atom_z("mpi_pcm_atom_z", nsource);
      Kokkos::View<double*> atom_q("mpi_pcm_atom_q", nsource);
      Kokkos::View<double*> point_x("mpi_pcm_surface_x", count);
      Kokkos::View<double*> point_y("mpi_pcm_surface_y", count);
      Kokkos::View<double*> point_z("mpi_pcm_surface_z", count);
      Kokkos::View<double*> point_area("mpi_pcm_surface_area", count);
      Kokkos::View<double*> point_radius("mpi_pcm_surface_radius", count);
      auto hx = Kokkos::create_mirror_view(atom_x);
      auto hy = Kokkos::create_mirror_view(atom_y);
      auto hz = Kokkos::create_mirror_view(atom_z);
      auto hq = Kokkos::create_mirror_view(atom_q);
      std::size_t source_index = 0;
      for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
        hx(source_index) = position.x;
        hy(source_index) = position.y;
        hz(source_index) = position.z;
        hq(source_index) = charge;
        ++source_index;
      });
      auto hpx = Kokkos::create_mirror_view(point_x);
      auto hpy = Kokkos::create_mirror_view(point_y);
      auto hpz = Kokkos::create_mirror_view(point_z);
      auto hpa = Kokkos::create_mirror_view(point_area);
      auto hpr = Kokkos::create_mirror_view(point_radius);
      for (std::size_t local = 0; local < count; ++local) {
        const auto& tessera = surface[begin + local];
        hpx(local) = tessera.position.x;
        hpy(local) = tessera.position.y;
        hpz(local) = tessera.position.z;
        hpa(local) = tessera.area;
        hpr(local) = std::max(
            norm(tessera.position - request.molecule.atoms[tessera.atom_index].position),
            1.0e-12);
      }
      Kokkos::deep_copy(atom_x, hx);
      Kokkos::deep_copy(atom_y, hy);
      Kokkos::deep_copy(atom_z, hz);
      Kokkos::deep_copy(atom_q, hq);
      Kokkos::deep_copy(point_x, hpx);
      Kokkos::deep_copy(point_y, hpy);
      Kokkos::deep_copy(point_z, hpz);
      Kokkos::deep_copy(point_area, hpa);
      Kokkos::deep_copy(point_radius, hpr);
      Kokkos::View<double*> device_charges("mpi_pcm_reaction_charge", count);
      Kokkos::parallel_reduce(
          "libsolvent::mpi_pcm_surface_charge", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, count),
          KOKKOS_LAMBDA(const std::size_t local, double& energy_sum) {
            double potential = 0.0;
            for (std::size_t source = 0; source < atom_x.extent(0); ++source) {
              const double dx = point_x(local) - atom_x(source);
              const double dy = point_y(local) - atom_y(source);
              const double dz = point_z(local) - atom_z(source);
              const double radius = Kokkos::fmax(
                  Kokkos::sqrt(dx * dx + dy * dy + dz * dz), 1.0e-8);
              potential += atom_q(source) / radius;
            }
            const double charge = -screening * potential * point_area(local) /
                                  (4.0 * pi * point_radius(local));
            device_charges(local) = charge;
            energy_sum += 0.5 * coulomb_prefactor * charge * potential;
          }, accumulated_energy);
      Kokkos::fence();
      auto host_charges = Kokkos::create_mirror_view(device_charges);
      Kokkos::deep_copy(host_charges, device_charges);
      for (std::size_t local = 0; local < count; ++local)
        charges[local] = host_charges(local);
    } catch (...) {
      device_success = false;
    }
    int device_status = device_success ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &device_status, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if (!device_status)
      throw std::runtime_error(
          "MPI Kokkos continuum reaction-charge workspace failed on a rank");
    if (energy) *energy = accumulated_energy;
    return charges;
  }
#endif
  for (std::size_t local = 0; local < count; ++local) {
    const auto& tessera = surface[begin + local];
    double potential = 0.0;
    for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
      potential += charge / distance(tessera.position, position);
    });
    const double local_radius = std::max(
        norm(tessera.position - request.molecule.atoms[tessera.atom_index].position),
        1.0e-12);
    charges[local] = -screening * potential * tessera.area /
                    (4.0 * pi * local_radius);
    if (energy) *energy += 0.5 * coulomb_prefactor * charges[local] * potential;
  }
  return charges;
}
#endif

bool mpi_continuum_requested(const SolvationRequest& request) {
  return request.parallel.backend == ParallelBackend::MPI ||
         (request.parallel.backend == ParallelBackend::Auto && mpi_runtime_initialized());
}

#ifdef LIBSOLVENT_HAS_MPI
void require_mpi_continuum_runtime() {
  if (!mpi_runtime_initialized()) {
    throw std::runtime_error("MPI continuum solve requires MPI_Init before solve()");
  }
  int finalized = 0;
  MPI_Finalized(&finalized);
  if (finalized) {
    throw std::runtime_error("MPI continuum solve cannot run after MPI_Finalize()");
  }
}

double pcm_energy_mpi(const SolvationRequest& request, bool conductor,
                      std::vector<double>* reaction = nullptr) {
  require_mpi_continuum_runtime();
  if (request.continuum_solver != ContinuumSolver::SurfaceChargeApproximation) {
    throw std::invalid_argument(
        "MPI continuum solve currently supports SurfaceChargeApproximation only");
  }
  const auto shared = detail::build_shared_surface_range(
      true, [&] { return density_cavity_surface(request); });
  const auto& surface = shared.points;
  double local_energy = 0.0;
  const auto charges = reaction_charges_range(
      request, surface, conductor, 0, surface.size(), &local_energy);
  if (reaction) *reaction = detail::sample_continuum_reaction_potential(
      request, surface, charges, 0,
      conductor ? cosmo_dielectric_scale(request.solvent) : 1.0, true);
  double energy = 0.0;
  MPI_Allreduce(&local_energy, &energy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return energy;
}
#endif

double pcm_energy(const SolvationRequest& request, bool conductor,
                  std::vector<double>* reaction = nullptr) {
  const auto surface = density_cavity_surface(request);
  double approximation_energy = 0.0;
  const auto charges = reaction_charges(
      request, surface, conductor,
      request.continuum_solver == ContinuumSolver::SurfaceChargeApproximation
          ? &approximation_energy : nullptr);
  if (reaction) *reaction = detail::sample_continuum_reaction_potential(
      request, surface, charges, 0,
      conductor ? cosmo_dielectric_scale(request.solvent) : 1.0, false);
  if (request.continuum_solver == ContinuumSolver::SurfaceChargeApproximation)
    return approximation_energy;
  double energy = 0.0;
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    double reaction_potential = 0.0;
    for (std::size_t s = 0; s < surface.size(); ++s) reaction_potential += charges[s] / distance(position, surface[s].position);
    energy += 0.5 * coulomb_prefactor * charge * reaction_potential;
  });
  return energy;
}

// Analytic gradient for the point-charge surface approximation.  The radial
// tessellation is fixed in each atom's local frame, so translating an atom
// translates its owned tesserae without changing their areas or normals.  The
// dense collocation path accounts for its charge-response term with the
// separate adjoint boundary gradient above.
std::vector<Vec3> pcm_surface_approximation_gradient(const SolvationRequest& request,
                                                     bool conductor,
                                                     std::size_t begin = 0,
                                                     std::size_t end = std::numeric_limits<std::size_t>::max(),
                                                     const std::vector<SurfacePoint>* surface_override = nullptr) {
  std::vector<SurfacePoint> generated_surface;
  if (!surface_override) generated_surface = density_cavity_surface(request);
  const auto& surface = surface_override ? *surface_override : generated_surface;
  std::vector<Vec3> gradient(request.molecule.atoms.size());
  if (surface.empty() || request.molecule.atoms.empty() ||
      request.solvent.dielectric == 1.0) return gradient;
  begin = std::min(begin, surface.size());
  end = std::min(end, surface.size());
  if (end < begin) end = begin;

  std::vector<ChargeSource> sources;
  // Explicit ESP points are independent inputs.  When the adapter combines
  // an electron-density quadrature with the automatically generated nuclear
  // sources, the nuclear prefix still follows atom coordinates while the
  // quadrature points remain fixed.  Keep the two cases separate so the
  // source-response term has the correct charge and never treats density
  // points as moving atoms.
  const bool moving_nuclear_sources = request.electrostatic_sources.empty();
  const bool atom_only_sources = moving_nuclear_sources && request.electron_density.empty();
  if (atom_only_sources) {
    sources.reserve(request.molecule.atoms.size());
    for (const auto& atom : request.molecule.atoms) sources.push_back({atom.position, atom.charge});
  } else {
    sources = request.electrostatic_sources;
    if (request.electrostatic_sources.empty()) {
      sources.reserve(electrostatic_source_count(request));
      for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
        sources.push_back({position, charge});
      });
    }
  }

  constexpr double pi = 3.1415926535897932384626433832795;
  const double eps = std::max(request.solvent.dielectric, 1.0);
  const double screening = conductor ? 1.0 : (1.0 - 1.0 / eps);
  const double model_scale = conductor ? cosmo_dielectric_scale(request.solvent) : 1.0;
  const double prefactor = -coulomb_prefactor * model_scale;

  for (std::size_t surface_index = begin; surface_index < end; ++surface_index) {
    const auto& tessera = surface[surface_index];
    double potential = 0.0;
    for (const auto& source : sources) {
      potential += source.charge / distance(tessera.position, source.position);
    }
    const double local_radius = std::max(
        norm(tessera.position - request.molecule.atoms[tessera.atom_index].position),
        1.0e-12);
    const double alpha = screening * tessera.area / (4.0 * pi * local_radius);
    const double energy_derivative_scale = prefactor * alpha * potential;

    // A tessera translates with its owner atom.  Its contribution to the
    // derivative of 1/r is -(surface-source)/r^3.
    if (tessera.atom_index < gradient.size()) {
      Vec3 dpotential{};
      for (const auto& source : sources) {
        const Vec3 displacement = tessera.position - source.position;
        const double radius = norm(displacement);
        // The energy kernel is constant inside its distance cutoff.
        if (radius <= 1.0e-8) continue;
        const double inverse_cube = 1.0 / (radius * radius * radius);
        dpotential += displacement * (-source.charge * inverse_cube);
      }
      gradient[tessera.atom_index] += dpotential * energy_derivative_scale;
    }

    // When the electrostatic representation follows atom coordinates, moving
    // a source also changes the potential on every tessera.  Auxiliary ESP
    // sources are treated as independent inputs and therefore do not receive
    // an atom-coordinate derivative here.
    if (moving_nuclear_sources) {
      for (std::size_t atom = 0; atom < request.molecule.atoms.size(); ++atom) {
        const Vec3 displacement = tessera.position - request.molecule.atoms[atom].position;
        const double radius = norm(displacement);
        if (radius <= 1.0e-8) continue;
        const double inverse_cube = 1.0 / (radius * radius * radius);
        const double charge = request.electron_density.empty()
            ? request.molecule.atoms[atom].charge
            : static_cast<double>(request.molecule.atoms[atom].atomic_number);
        gradient[atom] += displacement *
                          (energy_derivative_scale * charge * inverse_cube);
      }
    }
  }
  return gradient;
}

int smd_atom_type(int atomic_number) {
  switch (atomic_number) {
    case 1: return 1;   // H
    case 6: return 2;   // C
    case 7: return 3;   // N
    case 8: return 4;   // O
    case 9: return 5;   // F
    case 16: return 6;  // S
    case 17: return 7;  // Cl
    case 35: return 8;  // Br
    case 15: return 9;  // P
    case 53: return 10; // I
    case 14: return 11; // Si
    default: return 0;
  }
}

// Largest generic RKKVAL plus its smoothing interval. Special cutoffs
// and the N-C triple-bond term have shorter support.
constexpr double smd_contact_range = 2.75 + 0.30;

double smd_cot_impl(const Atom& first, const Atom& second,
                    bool smd_special_cutoffs,
                    double* radial_derivative = nullptr) {
  // RKKVAL and the smoothing intervals are the COT definition used by the
  // public NWChem Minnesota implementation.  SMXCDS uses the SMD-specific
  // O-C (1.330/0.10 A) and O-O (1.80/0.30 A) cutoffs; the higher-order N-C
  // RTKKS branch intentionally uses the generic RKKVAL/0.30 A form.
  static constexpr std::array<std::array<double, 11>, 11> rkk = {{
      {{0.00, 1.55, 1.55, 1.55, 0.00, 2.14, 0.00, 0.00, 0.00, 0.00, 0.00}},
      {{1.55, 1.84, 1.84, 1.84, 1.84, 2.20, 2.10, 2.30, 2.20, 2.60, 0.00}},
      {{1.55, 1.84, 1.85, 1.50, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
      {{1.55, 1.84, 1.50, 2.75, 0.00, 1.71, 0.00, 0.00, 2.10, 0.00, 2.10}},
      {{0.00, 1.84, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
      {{2.14, 2.20, 0.00, 1.71, 0.00, 2.75, 0.00, 0.00, 2.50, 0.00, 0.00}},
      {{0.00, 2.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
      {{0.00, 2.30, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
      {{0.00, 2.20, 0.00, 2.10, 0.00, 2.50, 0.00, 0.00, 0.00, 0.00, 0.00}},
      {{0.00, 2.60, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
      {{0.00, 0.00, 0.00, 2.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}}
  }};
  static_assert([] {
    for (const auto& row : rkk)
      for (double value : row)
        if (value + 0.30 > smd_contact_range) return false;
    return true;
  }());
  const int type_first = smd_atom_type(first.atomic_number);
  const int type_second = smd_atom_type(second.atomic_number);
  if (radial_derivative) *radial_derivative = 0.0;
  if (type_first == 0 || type_second == 0) return 0.0;
  double reference = rkk[static_cast<std::size_t>(type_first - 1)]
                         [static_cast<std::size_t>(type_second - 1)];
  if (reference <= 0.0) return 0.0;
  double delta = 0.30;
  if (smd_special_cutoffs &&
      ((first.atomic_number == 8 && second.atomic_number == 6) ||
       (first.atomic_number == 6 && second.atomic_number == 8))) {
    delta = 0.10;
    reference = 1.330;
  } else if (smd_special_cutoffs && first.atomic_number == 8 &&
             second.atomic_number == 8) {
    reference = 1.80;
  }
  const double cutoff = reference + delta;
  const double radius = distance(first.position, second.position);
  if (radius >= cutoff) return 0.0;
  const double value = std::exp(delta / (radius - cutoff));
  // distance() holds the energy constant inside its 1e-8 A floor. The
  // derivative must use the same branch rather than the derivative at the
  // clamped endpoint, which would give a spurious force for near-coincident
  // atoms. At the floor itself select the constant-side derivative.
  if (radial_derivative && radius > 1e-8) {
    *radial_derivative = -value * delta / ((radius - cutoff) * (radius - cutoff));
  }
  return value;
}

double smd_cot(const Atom& first, const Atom& second,
               double* radial_derivative = nullptr) {
  return smd_cot_impl(first, second, true, radial_derivative);
}

double smd_cot_generic(const Atom& first, const Atom& second,
                       double* radial_derivative = nullptr) {
  return smd_cot_impl(first, second, false, radial_derivative);
}

double smd_pair_surface_tension_cal(const SolvationRequest& request,
                                    int first_atomic_number,
                                    int second_atomic_number) {
  const bool water = is_water_solvent(request.solvent);
  const int first = first_atomic_number;
  const int second = second_atomic_number;
  if (first == 6 && second == 6)
    return water ? -72.95 : -62.05 * request.solvent.smd_refractive_index;
  if (first == 1 && second == 6) return water ? -60.77 : -36.37 * request.solvent.smd_refractive_index;
  if (first == 1 && second == 8) return water ? 0.0 : -19.39 * request.solvent.smd_refractive_index;
  if (first == 8 && second == 6) {
    return water ? 68.69 : -15.70 * request.solvent.smd_refractive_index +
                              95.99 * request.solvent.smd_hbond_acidity;
  }
  if (first == 8 && second == 7) {
    return water ? 121.98 : 79.13 * request.solvent.smd_hbond_basicity;
  }
  if (first == 8 && second == 8) {
    return water ? 0.0 : -128.16 * request.solvent.smd_hbond_basicity;
  }
  if (first == 7 && second == 6) {
    return water ? -48.22 : -41.00 * request.solvent.smd_hbond_acidity;
  }
  if (first == 8 && second == 15) return water ? 68.85 : 0.0;
  return 0.0;
}

bool smd_connected(const Molecule& molecule, std::size_t first, std::size_t second) {
  if (molecule.bonds.empty()) return true;
  return std::any_of(molecule.bonds.begin(), molecule.bonds.end(),
                     [first, second](const Bond& bond) {
                       return (bond.first == first && bond.second == second) ||
                              (bond.first == second && bond.second == first);
                     });
}

// The four CDS descriptor contractions visit the same short-range contacts.
// Keep the original atom order, even for unsorted or repeated explicit bonds.
using SmdContacts = std::vector<std::vector<std::size_t>>;

SmdContacts smd_contacts(const Molecule& molecule) {
  const auto& atoms = molecule.atoms;
  SmdContacts rows(atoms.size());
  auto link = [&](std::size_t i, std::size_t j) {
    rows[i].push_back(j);
    rows[j].push_back(i);
  };
  if (!molecule.bonds.empty()) {
    for (const auto& bond : molecule.bonds) link(bond.first, bond.second);
  } else {
    std::vector<std::size_t> order(atoms.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    auto x = [&](std::size_t i) { return atoms[i].position.x; };
    std::sort(order.begin(), order.end(), [&](auto i, auto j) { return x(i) < x(j); });
    for (std::size_t a = 0; a < order.size(); ++a) {
      const auto i = order[a];
      for (std::size_t b = a + 1; b < order.size(); ++b) {
        const auto j = order[b];
        if (x(j) - x(i) > smd_contact_range) break;
        // Include generic contacts as well as the shorter special O-C/O-O
        // cutoffs: N-C uses the generic contacts of the carbon's neighbours.
        if (distance(atoms[i].position, atoms[j].position) <= smd_contact_range)
          link(i, j);
      }
    }
  }
  for (auto& row : rows) {
    std::sort(row.begin(), row.end());
    row.erase(std::unique(row.begin(), row.end()), row.end());
  }
  return rows;
}

template<class Visit>
void for_smd_neighbour(const Molecule& molecule, std::size_t i,
                       const SmdContacts* contacts, Visit visit) {
  if (contacts) {
    for (auto j : (*contacts)[i]) visit(j);
  } else {
    for (std::size_t j = 0; j < molecule.atoms.size(); ++j)
      if (j != i && smd_connected(molecule, i, j)) visit(j);
  }
}

double smd_nc_neighbours(const SolvationRequest& request, std::size_t nitrogen,
                         std::size_t carbon,
                         const SmdContacts* contacts = nullptr) {
  const auto& atoms = request.molecule.atoms;
  double sum = 0.0;
  for_smd_neighbour(request.molecule, carbon, contacts, [&](std::size_t j) {
    if (j != nitrogen) sum += smd_cot_generic(atoms[carbon], atoms[j]);
  });
  return sum;
}

// SMXCDS SIGMA(105): raise the total over all attached carbons to 1.3
// once per nitrogen. The gradient uses this same total for every branch.
constexpr double smd_nc_exponent = 1.3;
double smd_nc_rtkks(const SolvationRequest& request, std::size_t nitrogen,
                         const SmdContacts* contacts = nullptr) {
  const auto& atoms = request.molecule.atoms;
  double sum = 0.0;
  for_smd_neighbour(request.molecule, nitrogen, contacts, [&](std::size_t j) {
    if (atoms[j].atomic_number != 6) return;
    const double base = smd_cot(atoms[nitrogen], atoms[j]);
    if (base == 0.0) return;
    const double neighbours = smd_nc_neighbours(request, nitrogen, j, contacts);
    sum += base * neighbours * neighbours;
  });
  return sum;
}

// SMXCDS accumulates the C-N correction once for every carbon owner as
// SIGMA(110)*(sum_N COT(C,N))^2.  Keep the raw sum available for the analytic
// derivative instead of hiding the square in the generic pair-weight helper.
double smd_c_n_cot_sum(const SolvationRequest& request, std::size_t carbon,
                         const SmdContacts* contacts = nullptr) {
  if (carbon >= request.molecule.atoms.size() ||
      request.molecule.atoms[carbon].atomic_number != 6) return 0.0;
  double sum = 0.0;
  for_smd_neighbour(request.molecule, carbon, contacts, [&](std::size_t j) {
    if (request.molecule.atoms[j].atomic_number == 7)
      sum += smd_cot_generic(request.molecule.atoms[carbon], request.molecule.atoms[j]);
  });
  return sum;
}

double smd_c_n_surface_tension_cal(const SolvationRequest& request) {
  const bool water = is_water_solvent(request.solvent);
  if (water) return 0.0;  // SIGMA_DATA(110)
  return -99.76 * request.solvent.smd_refractive_index +
         152.20 * request.solvent.smd_hbond_acidity;
}

double smd_nc_triple_cot(const Atom& nitrogen, const Atom& carbon,
                         double* radial_derivative = nullptr) {
  if (radial_derivative) *radial_derivative = 0.0;
  if (nitrogen.atomic_number != 7 || carbon.atomic_number != 6) return 0.0;
  constexpr double reference = 1.225;
  constexpr double delta = 0.065;
  const double cutoff = reference + delta;
  const double radius = distance(nitrogen.position, carbon.position);
  if (radius >= cutoff) return 0.0;
  const double exponent = delta / (radius - cutoff);
  const double value = std::exp(exponent);
  if (radial_derivative && radius > 1e-8)
    *radial_derivative = -value * delta / ((radius - cutoff) * (radius - cutoff));
  return value;
}

double smd_nc_triple_surface_tension_cal(const SolvationRequest& request) {
  const bool water = is_water_solvent(request.solvent);
  return water ? 84.10 : 0.0;  // SIGMA(116)
}

double smd_nc_triple_cot_sum(const SolvationRequest& request, std::size_t nitrogen,
                         const SmdContacts* contacts = nullptr) {
  if (nitrogen >= request.molecule.atoms.size() ||
      request.molecule.atoms[nitrogen].atomic_number != 7) return 0.0;
  double sum = 0.0;
  for_smd_neighbour(request.molecule, nitrogen, contacts, [&](std::size_t j) {
    if (request.molecule.atoms[j].atomic_number == 6)
      sum += smd_nc_triple_cot(request.molecule.atoms[nitrogen], request.molecule.atoms[j]);
  });
  return sum;
}

double smd_atomic_surface_tension_cal(const SolvationRequest& request,
                                       std::size_t atom_index) {
  const auto& atom = request.molecule.atoms[atom_index];
  const int z = atom.atomic_number;
  const bool water = is_water_solvent(request.solvent);

  // Coefficients are the calibrated SMD CDS values distributed in the
  // NWChem implementation of Marenich, Cramer, and Truhlar (JPCB 2009).
  // They are in cal mol^-1 A^-2. Common direct COT pair corrections are added
  // separately in smd_non_electrostatic().
  double sigma = 0.0;
  if (water) {
    switch (z) {
      case 1: sigma = 48.69; break;
      case 6: sigma = 129.74; break;
      case 9: sigma = 38.18; break;
      case 16: sigma = -9.10; break;
      case 17: sigma = 9.82; break;
      case 35: sigma = -8.72; break;
      default: break;
    }
  } else {
    const double n = request.solvent.smd_refractive_index;
    const double alpha = request.solvent.smd_hbond_acidity;
    const double beta = request.solvent.smd_hbond_basicity;
    switch (z) {
      case 6: sigma = 58.10*n + 48.10*alpha + 32.87*beta; break;
      case 7: sigma = 32.62*n; break;
      case 8: sigma = -17.56*n + 193.06*alpha - 43.79*beta; break;
      case 14: sigma = -18.04*n; break;
      case 16: sigma = -33.17*n; break;
      case 17: sigma = -24.31*n; break;
      case 35: sigma = -35.42*n; break;
      default: break;
    }
  }

  return sigma;
}

std::vector<SurfacePoint> smd_surface(const SolvationRequest& request) {
  // CDS has its own VDW radius table and 0.4 A probe; the electrostatic
  // SMD cavity uses intrinsic Coulomb radii with no added PCM probe.
  return smd_cds_surface(request);
}

struct SmdCdsContribution {
  double energy{0.0};
  std::vector<Vec3> gradient;
  SmdCdsExecution execution;
};

bool exact_smd_cds_requested(const SolvationRequest& request) {
  return request.solvent.smd_parameterized &&
      (request.electron_density.empty() ||
       (!request.use_density_cavity && !request.use_density_isosurface));
}

// Local phases finish workers before an error is agreed. No phase body may
// itself enter MPI; the context provides the following status collective.
class SmdCdsCollectives {
public:
  explicit SmdCdsCollectives(bool distributed) : distributed_(distributed) {
#ifdef LIBSOLVENT_HAS_MPI
    if (distributed_) {
      require_mpi_continuum_runtime();
      MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
      MPI_Comm_size(MPI_COMM_WORLD, &world_);
    }
#else
    if (distributed_) throw std::invalid_argument("SMD CDS collective requires MPI support");
#endif
  }
  int rank() const { return rank_; }
  int world() const { return world_; }
  bool distributed() const { return distributed_; }
  template<class Function>
  void phase(const char* name, Function&& function) const {
    if (!distributed_) { std::forward<Function>(function)(); return; }
#ifdef LIBSOLVENT_HAS_MPI
    std::array<char, 4097> error{};
    int valid = 1;
    try { std::forward<Function>(function)(); }
    catch (const std::exception& exception) {
      valid = 0; std::strncpy(error.data(), exception.what(), error.size() - 1);
    } catch (...) { valid = 0; std::strcpy(error.data(), "unknown local CDS error"); }
    const int candidate = valid ? world_ : rank_;
    int first_failure = world_;
    MPI_Allreduce(&candidate, &first_failure, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (first_failure != world_) {
      int length = rank_ == first_failure ? static_cast<int>(std::strlen(error.data())) : 0;
      MPI_Bcast(&length, 1, MPI_INT, first_failure, MPI_COMM_WORLD);
      MPI_Bcast(error.data(), length, MPI_CHAR, first_failure, MPI_COMM_WORLD);
      throw std::runtime_error(std::string(name) + ": " + error.data());
    }
#endif
  }
private:
  bool distributed_;
  int rank_{0}, world_{1};
};

void validate_smd_cds_calibration_input(const SolvationRequest& request,
                                       const SmdCdsCalibrationOptions& options) {
  if (request.model != ModelKind::SMD || !exact_smd_cds_requested(request))
    throw std::invalid_argument("CDS capacity calibration requires parameterized density-independent SMD");
  if (request.parallel.smd_cds_partition != SmdCdsPartition::UniformAtoms ||
      request.parallel.smd_cds_rank_weight != 1.0)
    throw std::invalid_argument("CDS capacity calibration requires UniformAtoms and unit CDS weight");
  if (options.sample_owners == 0 || options.repeats == 0 || options.max_iterations_per_sample == 0)
    throw std::invalid_argument("CDS calibration owners, repeats and max_iterations_per_sample must be positive");
  if (!std::isfinite(options.minimum_seconds) || options.minimum_seconds <= 0)
    throw std::invalid_argument("CDS calibration minimum_seconds must be finite and positive");
}

#ifdef LIBSOLVENT_HAS_MPI
void agree_smd_cds_calibration_options(const SolvationRequest& request,
                                      const SmdCdsCalibrationOptions& options) {
  const SmdCdsCollectives collective(true);
  collective.phase("MPI CDS calibration validation failed", [&] {
    validate_smd_cds_calibration_input(request, options);
  });
  static_assert(sizeof(std::size_t) <= sizeof(unsigned long long));
  const unsigned long long controls[4] = {options.sample_owners, options.warmup,
                                         options.repeats, options.max_iterations_per_sample};
  unsigned long long low[4]{}, high[4]{};
  MPI_Allreduce(controls, low, 4, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(controls, high, 4, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  for (std::size_t i = 0; i < 4; ++i)
    if (low[i] != high[i]) throw std::invalid_argument("MPI CDS calibration ranks disagree on sampling controls");
  double minimum = options.minimum_seconds, maximum = options.minimum_seconds;
  MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (minimum != maximum) throw std::invalid_argument("MPI CDS calibration ranks disagree on minimum_seconds");
}
#endif

detail::PreparedSasa prepare_smd_cds_geometry(const SolvationRequest& request,
                                             const std::vector<double>& coefficients) {
  std::vector<double> radii;
  radii.reserve(request.molecule.atoms.size());
  for (const auto& atom : request.molecule.atoms)
    radii.push_back(request.smd_radii_mode == SmdRadiiMode::Intrinsic
                       ? smd_vdw_radius(atom.atomic_number) : atom.radius);
  return detail::PreparedSasa(request.molecule, radii,
                             request.solvent.smd_probe_radius, coefficients);
}

std::vector<Vec3> smd_cot_gradient(
    const SolvationRequest& request, const std::vector<double>& atom_area);

// Molecular surface tension terms, cal/(mol Angstrom^2), for nonwater SMD.
std::array<double, 3> organic_surface_terms(const SolventParameters& s) {
  return {0.35 * s.smd_macroscopic_surface_tension,
          -4.19 * s.smd_aromaticity * s.smd_aromaticity,
          -6.68 * s.smd_halogenicity * s.smd_halogenicity};
}

double smd_owner_tension_cal(const SolvationRequest& request, std::size_t i,
                             const SmdContacts* contacts = nullptr) {
  const auto& atoms = request.molecule.atoms;
  const int z = atoms[i].atomic_number;
  double sigma = smd_atomic_surface_tension_cal(request, i);
  if (z == 7) {
    // All N-owned pair terms are N-C (including the separate triple bond).
    return sigma + smd_pair_surface_tension_cal(request, 7, 6) *
                       std::pow(smd_nc_rtkks(request, i, contacts), smd_nc_exponent)
                 + smd_nc_triple_surface_tension_cal(request) *
                       smd_nc_triple_cot_sum(request, i, contacts);
  }
  for_smd_neighbour(request.molecule, i, contacts, [&](std::size_t j) {
    sigma += smd_pair_surface_tension_cal(request, z, atoms[j].atomic_number) *
             smd_cot(atoms[i], atoms[j]);
  });
  if (z == 6) {
    const double sum = smd_c_n_cot_sum(request, i, contacts);
    sigma += smd_c_n_surface_tension_cal(request) * sum * sum;
  }
  return sigma;
}

void fill_smd_cds_coefficients_cal(
    const SolvationRequest& request, std::vector<double>& coefficients, std::size_t atom_begin,
    std::size_t atom_end, const SmdContacts* contacts = nullptr) {
  const bool water = is_water_solvent(request.solvent);
  const auto [tension, aromatic, halogen] = organic_surface_terms(request.solvent);
  const double gamma = water ? 0.0 : tension + aromatic + halogen;
  for (std::size_t atom = atom_begin; atom < atom_end; ++atom)
    coefficients[atom] = gamma + smd_owner_tension_cal(request, atom, contacts);
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
SmdCdsContribution exact_smd_cds_work(const SolvationRequest& request,
                                     bool with_gradient, std::size_t atom_begin,
                                     std::size_t atom_end, const detail::HostWorkBudget& budget) {
  const std::size_t atoms = request.molecule.atoms.size();
  if (atom_begin > atoms || atom_end < atom_begin)
    throw std::invalid_argument("SMD CDS atom ownership range is invalid");
  atom_end = std::min(atom_end, atoms);
  const std::size_t jobs = std::min(budget.capacity, atom_end - atom_begin);
  std::vector<double> coefficients(atoms);
  detail::execute_host_jobs(budget, jobs, [&](std::size_t job) {
    const auto range = partition_range(atom_end - atom_begin, static_cast<int>(job),
                                       static_cast<int>(jobs));
    fill_smd_cds_coefficients_cal(request, coefficients,
        atom_begin + range.begin, atom_begin + range.begin + range.count);
  });
  const auto geometry = prepare_smd_cds_geometry(request, coefficients);
  const auto costs = geometry.owner_work_estimates(atom_begin, atom_end);
  const auto ranges = detail::host_cost_ranges(costs, atom_begin, jobs);
  constexpr double conversion = kcal_to_ev / 1000.0;
  SmdCdsContribution result;
  result.execution.recorded = true;
  result.execution.execution_space = budget.execution_space;
  result.execution.host_thread_capacity = budget.capacity;
  result.execution.owner_begin = atom_begin;
  result.execution.owner_count = atom_end - atom_begin;
  result.execution.owner_jobs = jobs;
  std::vector<SmdCdsContribution> contributions(jobs);
  // Each job gets private area/gradient storage. Peak retained contribution
  // storage is O(host budget * atoms), with no dense atom-pair matrix.
  detail::execute_host_jobs(budget, jobs, [&](std::size_t job) {
    const auto tile = ranges[job];
    const auto area = geometry.evaluate(tile.begin, tile.begin + tile.count, with_gradient);
    auto& contribution = contributions[job];
    contribution.energy = area.weighted_area * conversion;
    if (!std::isfinite(contribution.energy))
      throw std::overflow_error("SMD CDS energy is not representable");
    if (!with_gradient) return;
    if (!area.differentiable)
      throw std::invalid_argument(
          "SMD CDS sphere union cannot guarantee a unique analytic Cartesian derivative at this geometry");
    contribution.gradient = smd_cot_gradient(request, area.areas);
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      contribution.gradient[atom] += area.gradient[atom] * conversion;
      const auto& value = contribution.gradient[atom];
      if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z))
        throw std::overflow_error("SMD CDS gradient is not representable");
    }
  });
  long double energy = 0;
  std::vector<std::array<long double, 3>> gradient(with_gradient ? atoms : 0);
  for (std::size_t job = 0; job < jobs; ++job) {
    energy += static_cast<long double>(contributions[job].energy);
    const auto tile = ranges[job];
    long double work = 0;
    for (std::size_t atom = tile.begin; atom < tile.begin + tile.count; ++atom)
      work += static_cast<long double>(costs[atom - atom_begin]);
    const double represented_work = static_cast<double>(work);
    if (!std::isfinite(represented_work)) throw std::overflow_error("SMD CDS work estimate overflows");
    result.execution.estimated_work += represented_work;
    if (job == 0) result.execution.minimum_job_estimated_work = represented_work;
    result.execution.minimum_job_estimated_work = std::min(
        result.execution.minimum_job_estimated_work, represented_work);
    result.execution.maximum_job_estimated_work = std::max(
        result.execution.maximum_job_estimated_work, represented_work);
    if (with_gradient) for (std::size_t atom = 0; atom < atoms; ++atom) {
      const auto& value = contributions[job].gradient[atom];
      gradient[atom][0] += value.x; gradient[atom][1] += value.y; gradient[atom][2] += value.z;
    }
  }
  result.energy = static_cast<double>(energy);
  if (!std::isfinite(result.energy) || !std::isfinite(result.execution.estimated_work))
    throw std::overflow_error("SMD CDS merged energy or work estimate is not representable");
  if (with_gradient) {
    result.gradient.resize(atoms);
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      result.gradient[atom] = {static_cast<double>(gradient[atom][0]),
                             static_cast<double>(gradient[atom][1]),
                             static_cast<double>(gradient[atom][2])};
      const auto& value = result.gradient[atom];
      if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z))
        throw std::overflow_error("SMD CDS merged gradient is not representable");
    }
  }
  return result;
}

SmdCdsContribution exact_smd_cds(const SolvationRequest& request,
                               bool with_gradient, std::size_t atom_begin = 0,
                               std::size_t atom_end = std::numeric_limits<std::size_t>::max()) {
  return exact_smd_cds_work(request, with_gradient, atom_begin, atom_end,
                             detail::host_work_budget(request.parallel));
}

#ifdef LIBSOLVENT_HAS_MPI
SmdCdsContribution exact_smd_cds_mpi(const SolvationRequest& request,
                                   bool with_gradient) {
  require_mpi_continuum_runtime();
  int rank = 0, world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  const std::size_t atoms = request.molecule.atoms.size();
  RangeTile tile = partition_range(atoms, rank, world);
  std::vector<double> root_costs;
  if (request.parallel.smd_cds_partition == SmdCdsPartition::CapacityWeightedCost) {
    const SmdCdsCollectives collectives(true);
    collectives.phase("MPI CDS cost preparation failed", [&] {
      // Even zero-capacity ranks must honor the selected host thread contract.
      (void)detail::host_work_budget(request.parallel);
      if (rank == 0) {
        const auto geometry = prepare_smd_cds_geometry(request, std::vector<double>(atoms));
        root_costs = geometry.owner_work_estimates(0, atoms);
      }
    });
    const auto partition = partition_mpi_weighted_cost_range(
        atoms, root_costs, request.parallel.smd_cds_rank_weight);
    tile = partition.tiles[static_cast<std::size_t>(rank)];
  }
  SmdCdsContribution result;
  std::vector<double> flat;
  std::array<char, 4097> error{};
  int status = 1;
  try {
    // Each owner evaluates its exact exposed arcs and coefficient response.
    // Area derivatives can affect nonowned neighbours, so only the expensive
    // area work is partitioned; the final gradient is an atom-vector reduction.
    result = exact_smd_cds(request, with_gradient,
                           tile.begin, tile.begin + tile.count);
    result.execution.partition = request.parallel.smd_cds_partition;
    result.execution.rank_weight = request.parallel.smd_cds_rank_weight;
    result.execution.partition_owner_costs = std::move(root_costs);
    if (with_gradient) {
      if (atoms > flat.max_size() / 3)
        throw std::length_error("exact SMD CDS gradient exceeds addressable storage");
      flat.resize(3 * atoms);
      for (std::size_t atom = 0; atom < atoms; ++atom) {
        flat[3 * atom] = result.gradient[atom].x;
        flat[3 * atom + 1] = result.gradient[atom].y;
        flat[3 * atom + 2] = result.gradient[atom].z;
      }
    }
  } catch (const std::exception& exception) {
    status = 0;
    std::strncpy(error.data(), exception.what(), error.size() - 1);
  } catch (...) {
    status = 0;
    std::strcpy(error.data(), "unknown exact SMD CDS error");
  }
  // Every local allocation, arc degeneracy and COT error is agreed before
  // entering result collectives, including ranks with empty ownership ranges.
  const int candidate = status ? world : rank;
  int first_failure = world;
  MPI_Allreduce(&candidate, &first_failure, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (first_failure != world) {
    int length = rank == first_failure
                     ? static_cast<int>(std::strlen(error.data())) : 0;
    MPI_Bcast(&length, 1, MPI_INT, first_failure, MPI_COMM_WORLD);
    MPI_Bcast(error.data(), length, MPI_CHAR, first_failure, MPI_COMM_WORLD);
    throw std::runtime_error(std::string("MPI exact SMD CDS failed: ") +
                             error.data());
  }
  MPI_Allreduce(MPI_IN_PLACE, &result.energy, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  int energy_finite = std::isfinite(result.energy) ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &energy_finite, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!energy_finite)
    throw std::overflow_error("MPI SMD CDS reduced energy is not representable");
  if (with_gradient) {
    for (std::size_t first = 0; first < flat.size();) {
      const int count = static_cast<int>(
          std::min<std::size_t>(65536, flat.size() - first));
      MPI_Allreduce(MPI_IN_PLACE, flat.data() + first, count, MPI_DOUBLE,
                    MPI_SUM, MPI_COMM_WORLD);
      first += static_cast<std::size_t>(count);
    }
    // Reduced finite checks must also be collective: an overflowing reduction
    // must not let one rank escape before the next Hessian displacement.
    int finite = std::all_of(flat.begin(), flat.end(), [](double value) {
      return std::isfinite(value);
    }) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &finite, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!finite)
      throw std::overflow_error("MPI SMD CDS reduced gradient is not representable");
    for (std::size_t atom = 0; atom < atoms; ++atom)
      result.gradient[atom] = {flat[3 * atom], flat[3 * atom + 1],
                               flat[3 * atom + 2]};
  }
  return result;
}
#endif

double smd_non_electrostatic(const SolvationRequest& request) {
  if (exact_smd_cds_requested(request)) return exact_smd_cds(request, false).energy;
  const auto surface = smd_surface(request);
  double area = 0.0;
  double dispersion = 0.0;
  double repulsion = 0.0;
  std::vector<double> atom_area(request.molecule.atoms.size(), 0.0);
  const double repulsion_length = std::max(request.solvent.probe_radius, 1e-3);
  for (const auto& point : surface) {
    area += point.area;
    if (point.atom_index >= request.molecule.atoms.size()) continue;
    atom_area[point.atom_index] += point.area;
    if (request.solvent.smd_parameterized) continue;
    const auto& atom = request.molecule.atoms[point.atom_index];
    const double distance_to_atom = std::max(norm(point.position - atom.position), 1e-8);
    dispersion -= request.solvent.dispersion_surface_coefficient * point.area /
                   (distance_to_atom * distance_to_atom * distance_to_atom);
    repulsion += request.solvent.repulsion_surface_coefficient * point.area *
                 std::exp(-distance_to_atom / repulsion_length);
  }
  if (!request.solvent.smd_parameterized) {
    return request.solvent.surface_tension * area + dispersion + repulsion;
  }

  // SMD's CDS term is accumulated internally in cal mol^-1 A^-2 and converted
  // to the public eV convention at the return boundary.  The molecular
  // surface-tension term is the nonaqueous SMD
  // correction gamma*0.35 - 4.19*phi^2 - 6.68*psi^2 (the water special case
  // uses CSSIGM=0 in the reference implementation).
  double cds_cal = 0.0;
  for (std::size_t i = 0; i < atom_area.size(); ++i)
    cds_cal += smd_owner_tension_cal(request, i) * atom_area[i];
  const bool water = is_water_solvent(request.solvent);
  if (!water) {
    const double gamma = 0.35 * request.solvent.smd_macroscopic_surface_tension
                       - 4.19 * request.solvent.smd_aromaticity * request.solvent.smd_aromaticity
                       - 6.68 * request.solvent.smd_halogenicity * request.solvent.smd_halogenicity;
    cds_cal += gamma * area;
  }
  // Minnesota coefficients are tabulated in cal mol^-1 A^-2. Convert through
  // kcal/mol at the model boundary into the public eV energy convention.
  return cds_cal / 1000.0 * kcal_to_ev;
}

#ifdef LIBSOLVENT_HAS_MPI
double smd_non_electrostatic_mpi(const SolvationRequest& request) {
  require_mpi_continuum_runtime();
  if (exact_smd_cds_requested(request))
    return exact_smd_cds_mpi(request, false).energy;
  if (request.continuum_solver == ContinuumSolver::DenseCollocation) {
    throw std::invalid_argument(
        "MPI continuum solve does not support DenseCollocation");
  }
  const auto shared = detail::build_shared_surface_range(
      true, [&] { return smd_surface(request); });
  const auto& surface = shared.points;
  const auto tile = RangeTile{0, surface.size()};
  double local_area = 0.0;
  double local_dispersion = 0.0;
  double local_repulsion = 0.0;
  std::vector<double> atom_area;
  bool atom_area_allocated = true;
  try {
    atom_area.resize(request.molecule.atoms.size(), 0.0);
  } catch (...) {
    atom_area_allocated = false;
  }
  int atom_area_status = atom_area_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &atom_area_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!atom_area_status)
    throw std::runtime_error(
        "MPI SMD atom-area allocation failed on a rank");
  const double repulsion_length = std::max(request.solvent.probe_radius, 1e-3);
  for (std::size_t index = tile.begin; index < tile.begin + tile.count; ++index) {
    const auto& point = surface[index];
    local_area += point.area;
    if (point.atom_index >= request.molecule.atoms.size()) continue;
    atom_area[point.atom_index] += point.area;
    if (request.solvent.smd_parameterized) continue;
    const auto& atom = request.molecule.atoms[point.atom_index];
    const double distance_to_atom = std::max(norm(point.position - atom.position), 1e-8);
    local_dispersion -= request.solvent.dispersion_surface_coefficient * point.area /
                        (distance_to_atom * distance_to_atom * distance_to_atom);
    local_repulsion += request.solvent.repulsion_surface_coefficient * point.area *
                       std::exp(-distance_to_atom / repulsion_length);
  }
  if (!request.solvent.smd_parameterized) {
    const double local_energy = request.solvent.surface_tension * local_area +
                                local_dispersion + local_repulsion;
    double energy = 0.0;
    MPI_Allreduce(&local_energy, &energy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return energy;
  }

  double local_cds_cal = 0.0;
  for (std::size_t i = 0; i < atom_area.size(); ++i)
    local_cds_cal += smd_owner_tension_cal(request, i) * atom_area[i];
  const bool water = is_water_solvent(request.solvent);
  if (!water) {
    const double gamma = 0.35 * request.solvent.smd_macroscopic_surface_tension
                       - 4.19 * request.solvent.smd_aromaticity * request.solvent.smd_aromaticity
                       - 6.68 * request.solvent.smd_halogenicity * request.solvent.smd_halogenicity;
    local_cds_cal += gamma * local_area;
  }
  double cds_cal = 0.0;
  MPI_Allreduce(&local_cds_cal, &cds_cal, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return cds_cal / 1000.0 * kcal_to_ev;
}
#endif

std::vector<Vec3> smd_cot_gradient(
    const SolvationRequest& request, const std::vector<double>& atom_area) {
  std::vector<Vec3> gradient(request.molecule.atoms.size());
  if (!request.solvent.smd_parameterized || request.molecule.atoms.empty())
    return gradient;
  if (atom_area.size() != request.molecule.atoms.size())
    throw std::invalid_argument("SMD CDS areas must match atom count");
  for (std::size_t i = 0; i < request.molecule.atoms.size(); ++i) {
    if (atom_area[i] == 0.0) continue;
    const double rtkks = request.molecule.atoms[i].atomic_number == 7
                             ? smd_nc_rtkks(request, i) : 0.0;
    for (std::size_t j = 0; j < request.molecule.atoms.size(); ++j) {
      if (i == j) continue;
      if (!smd_connected(request.molecule, i, j)) continue;
      const double coefficient = smd_pair_surface_tension_cal(
          request, request.molecule.atoms[i].atomic_number,
          request.molecule.atoms[j].atomic_number);
      if (coefficient == 0.0) continue;

      // Differentiate each contribution with the common owner-level factor.
      if (request.molecule.atoms[i].atomic_number == 7 &&
          request.molecule.atoms[j].atomic_number == 6) {
        double d_base = 0.0;
        const double base = smd_cot(request.molecule.atoms[i],
                                     request.molecule.atoms[j], &d_base);
        if (rtkks == 0.0 || base == 0.0) continue;
        const double neighbour_sum = smd_nc_neighbours(request, i, j);
        const double prefactor = coefficient * atom_area[i] * smd_nc_exponent *
                                 std::pow(rtkks, smd_nc_exponent - 1.0) / 1000.0 *
                                 kcal_to_ev;
        const Vec3 nc_displacement = request.molecule.atoms[i].position -
                                     request.molecule.atoms[j].position;
        const double nc_radius = std::max(norm(nc_displacement), 1e-12);
        const Vec3 nc_derivative = nc_displacement *
            (prefactor * d_base * neighbour_sum * neighbour_sum / nc_radius);
        gradient[i] += nc_derivative;
        gradient[j] -= nc_derivative;
        if (neighbour_sum != 0.0) {
          for (std::size_t k = 0; k < request.molecule.atoms.size(); ++k) {
            if (k == i || k == j || !smd_connected(request.molecule, j, k)) continue;
            double d_neighbour = 0.0;
            const double neighbour = smd_cot_generic(request.molecule.atoms[j],
                                                      request.molecule.atoms[k],
                                                      &d_neighbour);
            if (neighbour == 0.0 || d_neighbour == 0.0) continue;
            const Vec3 ck_displacement = request.molecule.atoms[j].position -
                                         request.molecule.atoms[k].position;
            const double ck_radius = std::max(norm(ck_displacement), 1e-12);
            const Vec3 ck_derivative = ck_displacement *
                (prefactor * base * 2.0 * neighbour_sum * d_neighbour / ck_radius);
            gradient[j] += ck_derivative;
            gradient[k] -= ck_derivative;
          }
        }
        continue;
      }
      double d_cot_dr = 0.0;
      const double cot = smd_cot(request.molecule.atoms[i], request.molecule.atoms[j], &d_cot_dr);
      if (cot == 0.0 || d_cot_dr == 0.0) continue;
      const Vec3 displacement = request.molecule.atoms[i].position -
                                request.molecule.atoms[j].position;
      const double radius = std::max(norm(displacement), 1e-12);
      const Vec3 derivative = displacement *
          (coefficient * atom_area[i] * d_cot_dr * kcal_to_ev /
           (1000.0 * radius));
      gradient[i] += derivative;
      gradient[j] -= derivative;
    }
    if (request.molecule.atoms[i].atomic_number == 6) {
      const double c_n_sum = smd_c_n_cot_sum(request, i);
      const double coefficient = smd_c_n_surface_tension_cal(request);
      if (coefficient != 0.0 && c_n_sum != 0.0) {
        const double prefactor = coefficient * atom_area[i] * 2.0 * c_n_sum /
                                 1000.0 * kcal_to_ev;
        for (std::size_t j = 0; j < request.molecule.atoms.size(); ++j) {
          if (j == i || request.molecule.atoms[j].atomic_number != 7 ||
              !smd_connected(request.molecule, i, j)) continue;
          double d_cot_dr = 0.0;
          const double cot = smd_cot_generic(request.molecule.atoms[i],
                                              request.molecule.atoms[j],
                                              &d_cot_dr);
          if (cot == 0.0 || d_cot_dr == 0.0) continue;
          const Vec3 displacement = request.molecule.atoms[i].position -
                                    request.molecule.atoms[j].position;
          const double radius = std::max(norm(displacement), 1e-12);
          const Vec3 derivative = displacement *
              (prefactor * d_cot_dr / radius);
          gradient[i] += derivative;
          gradient[j] -= derivative;
        }
      }
    } else if (request.molecule.atoms[i].atomic_number == 7) {
      const double coefficient = smd_nc_triple_surface_tension_cal(request);
      const double triple_sum = smd_nc_triple_cot_sum(request, i);
      if (coefficient != 0.0 && triple_sum != 0.0) {
        const double prefactor = coefficient * atom_area[i] / 1000.0 * kcal_to_ev;
        for (std::size_t j = 0; j < request.molecule.atoms.size(); ++j) {
          if (j == i || request.molecule.atoms[j].atomic_number != 6 ||
              !smd_connected(request.molecule, i, j)) continue;
          double d_cot_dr = 0.0;
          const double cot = smd_nc_triple_cot(
              request.molecule.atoms[i], request.molecule.atoms[j], &d_cot_dr);
          if (cot == 0.0 || d_cot_dr == 0.0) continue;
          const Vec3 displacement = request.molecule.atoms[i].position -
                                    request.molecule.atoms[j].position;
          const double radius = std::max(norm(displacement), 1e-12);
          const Vec3 derivative = displacement *
              (prefactor * d_cot_dr / radius);
          gradient[i] += derivative;
          gradient[j] -= derivative;
        }
      }
    }
  }
  return gradient;
}

#ifdef LIBSOLVENT_HAS_MPI
std::vector<Vec3> mpi_surface_gradient(const SolvationRequest& request, bool conductor) {
  require_mpi_continuum_runtime();
  if (request.continuum_solver != ContinuumSolver::SurfaceChargeApproximation) {
    throw std::invalid_argument(
        "MPI continuum solve currently supports SurfaceChargeApproximation only");
  }
  const auto shared = detail::build_shared_surface_range(
      true, [&] { return density_cavity_surface(request); });
  const auto& surface = shared.points;
  const auto tile = RangeTile{0, surface.size()};
  std::vector<Vec3> local;
  std::vector<double> local_flat;
  std::vector<double> global_flat;
  bool workspace_allocated = true;
  try {
    local = pcm_surface_approximation_gradient(
        request, conductor, tile.begin, tile.begin + tile.count, &surface);
    if (local.size() > std::numeric_limits<std::size_t>::max() / 3 ||
        3 * local.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      workspace_allocated = false;
    } else {
      local_flat.resize(3 * local.size(), 0.0);
      global_flat.resize(3 * local.size(), 0.0);
    }
  } catch (...) {
    workspace_allocated = false;
  }
  int workspace_status = workspace_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &workspace_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!workspace_status)
    throw std::runtime_error(
        "MPI continuum gradient workspace allocation failed on a rank");
  for (std::size_t atom = 0; atom < local.size(); ++atom) {
    local_flat[3 * atom] = local[atom].x;
    local_flat[3 * atom + 1] = local[atom].y;
    local_flat[3 * atom + 2] = local[atom].z;
  }
  MPI_Allreduce(local_flat.data(), global_flat.data(), static_cast<int>(local_flat.size()),
                MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  std::vector<Vec3> gradient;
  bool gradient_allocated = true;
  try {
    gradient.resize(local.size());
  } catch (...) {
    gradient_allocated = false;
  }
  int gradient_status = gradient_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &gradient_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!gradient_status)
    throw std::runtime_error(
        "MPI continuum gradient result allocation failed on a rank");
  for (std::size_t atom = 0; atom < gradient.size(); ++atom) {
    gradient[atom] = {global_flat[3 * atom], global_flat[3 * atom + 1],
                      global_flat[3 * atom + 2]};
  }
  return gradient;
}


#endif

std::vector<Vec3> continuum_surface_gradient(const SolvationRequest& request,
                                             bool conductor) {
#ifdef LIBSOLVENT_HAS_MPI
  if (mpi_continuum_requested(request)) return mpi_surface_gradient(request, conductor);
#endif
  return pcm_surface_approximation_gradient(request, conductor);
}

SmdCdsContribution smd_cds_for_request(const SolvationRequest& request,
                                     bool with_gradient) {
  if (!exact_smd_cds_requested(request)) {
    if (with_gradient)
      throw std::invalid_argument("analytic SMD CDS requires a density-independent parameterized cavity");
#ifdef LIBSOLVENT_HAS_MPI
    const double energy = mpi_continuum_requested(request)
        ? smd_non_electrostatic_mpi(request) : smd_non_electrostatic(request);
#else
    const double energy = smd_non_electrostatic(request);
#endif
    return {energy, {}};
  }
#ifdef LIBSOLVENT_HAS_MPI
  if (mpi_continuum_requested(request))
    return exact_smd_cds_mpi(request, with_gradient);
#endif
  return exact_smd_cds(request, with_gradient);
}

std::vector<Vec3> smd_cds_gradient_for_request(const SolvationRequest& request) {
  return smd_cds_for_request(request, true).gradient;
}

SolvationResult swig_electrostatics_for_request(const SolvationRequest& request,
                                               bool with_gradient = false) {
  if (request.continuum_solver == ContinuumSolver::MatrixFree)
    return detail::solve_swig_matrix_free_electrostatics(request, with_gradient);
  return detail::solve_swig_continuum_electrostatics(request, with_gradient);
}

double continuum_energy(const SolvationRequest& request,
                        std::vector<double>* reaction = nullptr) {
  if (request.continuum_cavity == ContinuumCavity::SWIG) {
    const auto electrostatics = swig_electrostatics_for_request(request);
    if (reaction) *reaction = electrostatics.reaction_potential;
    return electrostatics.energy + (request.model == ModelKind::SMD
        ? smd_cds_for_request(request, false).energy : 0.0);
  }
  if (request.continuum_solver == ContinuumSolver::MatrixFree) {
    const auto electrostatics = detail::solve_matrix_free_continuum_electrostatics(request, false);
    if (reaction) *reaction = electrostatics.reaction_potential;
    double energy = electrostatics.energy;
    if (request.model == ModelKind::SMD) {
#ifdef LIBSOLVENT_HAS_MPI
      energy += mpi_continuum_requested(request) ? smd_non_electrostatic_mpi(request)
                                               : smd_non_electrostatic(request);
#else
      energy += smd_non_electrostatic(request);
#endif
    }
    return energy;
  }
#ifdef LIBSOLVENT_HAS_MPI
  if (mpi_continuum_requested(request)) {
    if (!mpi_runtime_initialized()) {
      throw std::runtime_error("MPI continuum solve requires MPI_Init before solve()");
    }
    switch (request.model) {
      case ModelKind::IEFPCM: return pcm_energy_mpi(request, false, reaction);
      case ModelKind::COSMO:
        return pcm_energy_mpi(request, true, reaction) *
               cosmo_dielectric_scale(request.solvent);
      case ModelKind::SMD:
        return pcm_energy_mpi(request, false, reaction) + smd_non_electrostatic_mpi(request);
      case ModelKind::RISM3D: break;
    }
  }
#else
  if (mpi_continuum_requested(request)) {
    throw std::runtime_error(
        "MPI continuum solve is not supported; distribute complete requests in the host");
  }
#endif
  switch (request.model) {
    case ModelKind::IEFPCM: return pcm_energy(request, false, reaction);
    case ModelKind::COSMO: return pcm_energy(request, true, reaction) * cosmo_dielectric_scale(request.solvent);
    case ModelKind::SMD: return pcm_energy(request, false, reaction) + smd_non_electrostatic(request);
    case ModelKind::RISM3D: break;
  }
  throw std::invalid_argument("RISM3D does not use the continuum energy kernel");
}

std::vector<Vec3> finite_difference_gradient(const SolvationRequest& request, double step = 1e-4) {
  const bool distributed = mpi_continuum_requested(request) && mpi_runtime_initialized();
  auto local_phase = [&](const char* message, auto&& function) {
    if (!distributed) {
      function();
      return;
    }
    bool valid = true;
    try { function(); } catch (...) { valid = false; }
    detail::reaction_collective_status(valid, true, message);
  };
  std::vector<Vec3> gradient;
  std::unique_ptr<SolvationRequest> displaced;
  local_phase("MPI continuum numerical gradient workspace preparation failed on a rank", [&] {
    if (!std::isfinite(step) || step <= 0.0)
      throw std::invalid_argument("continuum gradient step must be finite and positive");
    gradient.resize(request.molecule.atoms.size());
    displaced = std::make_unique<SolvationRequest>(request);
    displaced->reaction_potential_points.clear();
  });
  auto coordinate = [](Vec3& position, int axis) -> double& {
    return axis == 0 ? position.x : axis == 1 ? position.y : position.z;
  };
  for (std::size_t i = 0; i < request.molecule.atoms.size(); ++i) {
    for (int axis = 0; axis < 3; ++axis) {
      double& position = coordinate(displaced->molecule.atoms[i].position, axis);
      const double original = position, positive = original + step, negative = original - step;
      local_phase("MPI continuum numerical gradient displacement is not representable on a rank", [&] {
        if (!std::isfinite(original) || !std::isfinite(positive) ||
            !std::isfinite(negative) || positive <= original || negative >= original)
          throw std::invalid_argument(
              "continuum finite-difference displacement is not representable");
        position = positive;
      });
      const double positive_energy = continuum_energy(*displaced);
      local_phase("MPI continuum numerical gradient positive energy is invalid on a rank", [&] {
        if (!std::isfinite(positive_energy))
          throw std::runtime_error("continuum finite-difference energy is non-finite");
        position = negative;
      });
      const double negative_energy = continuum_energy(*displaced);
      local_phase("MPI continuum numerical gradient contains a non-finite entry on a rank", [&] {
        const double value = (positive_energy - negative_energy) / (2.0 * step);
        if (!std::isfinite(negative_energy) || !std::isfinite(value))
          throw std::runtime_error("continuum finite-difference gradient is non-finite");
        coordinate(gradient[i], axis) = value;
        position = original;
      });
    }
  }
  return gradient;
}

// Both public gradient requests and the Hessian reference use this dispatch.
// Differencing analytic gradients avoids an extra coordinate loop of energy
// solves for every Hessian column. Models without an analytic path retain the
// complete-energy finite-difference reference, including legacy SMD terms.
std::vector<Vec3> continuum_gradient(const SolvationRequest& request) {
  if (request.continuum_cavity == ContinuumCavity::SWIG) {
    // Legacy CDS has no analytic response contract. Keep its entire SMD
    // energy on the numerical reference while exact parameterized CDS shares
    // the independent analytic geometry response with SWIG electrostatics.
    if (request.model == ModelKind::SMD && !request.solvent.smd_parameterized)
      return finite_difference_gradient(request);
    auto gradient = swig_electrostatics_for_request(request, true).gradient;
    if (request.model == ModelKind::SMD) {
      const auto cds = smd_cds_for_request(request, true);
      for (std::size_t atom = 0; atom < gradient.size(); ++atom)
        gradient[atom] += cds.gradient[atom];
    }
    return gradient;
  }
  const bool density_independent_cavity = request.electron_density.empty() ||
      (!request.use_density_cavity && !request.use_density_isosurface);
  if (!density_independent_cavity ||
      (request.model == ModelKind::SMD && !request.solvent.smd_parameterized)) {
    return finite_difference_gradient(request);
  }
  if (request.model == ModelKind::RISM3D)
    throw std::invalid_argument("RISM3D does not use the continuum gradient kernel");
  std::vector<Vec3> gradient;
  if (request.continuum_solver == ContinuumSolver::MatrixFree) {
    gradient = detail::solve_matrix_free_continuum_electrostatics(request, true).gradient;
  } else if (request.continuum_solver == ContinuumSolver::DenseCollocation) {
    gradient = dense_collocation_gradient(request, request.model == ModelKind::COSMO);
  } else {
    gradient = continuum_surface_gradient(request, request.model == ModelKind::COSMO);
  }
  if (request.model == ModelKind::SMD) {
    const auto cds_gradient = smd_cds_gradient_for_request(request);
    for (std::size_t atom = 0; atom < gradient.size(); ++atom)
      gradient[atom] += cds_gradient[atom];
  }
  return gradient;
}

std::vector<double> finite_difference_hessian(const SolvationRequest& request, double step = 2e-4) {
  const bool distributed = mpi_continuum_requested(request) && mpi_runtime_initialized();
  auto local_phase = [&](const char* message, auto&& function) {
    if (!distributed) {
      function();
      return;
    }
    bool valid = true;
    try { function(); } catch (...) { valid = false; }
    detail::reaction_collective_status(valid, true, message);
  };
  const std::size_t atoms = request.molecule.atoms.size();
  std::size_t n = 0;
  std::vector<double> hessian;
  std::unique_ptr<SolvationRequest> displaced;
  local_phase("MPI continuum Hessian workspace preparation failed on a rank", [&] {
    if (!std::isfinite(step) || step <= 0.0)
      throw std::invalid_argument("continuum Hessian step must be finite and positive");
    if (atoms > std::numeric_limits<std::size_t>::max() / 3)
      throw std::length_error("continuum Hessian dimension exceeds the addressable range");
    n = 3 * atoms;
    if (n != 0 && n > hessian.max_size() / n)
      throw std::length_error("continuum Hessian storage exceeds the addressable range");
    hessian.resize(n * n, 0.0);
    displaced = std::make_unique<SolvationRequest>(request);
    displaced->reaction_potential_points.clear();
    displaced->derivatives = DerivativeLevel::Gradient;
  });
  auto coordinate = [](Vec3& position, std::size_t axis) -> double& { return axis == 0 ? position.x : axis == 1 ? position.y : position.z; };
  auto validate_gradient = [&](const std::vector<Vec3>& gradient) {
    if (gradient.size() != atoms)
      throw std::runtime_error("continuum Hessian gradient size does not match the molecule");
    for (const auto& value : gradient) {
      if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z))
        throw std::runtime_error("continuum Hessian gradient is non-finite");
    }
  };
  for (std::size_t column = 0; column < n; ++column) {
    const std::size_t atom = column / 3; const std::size_t axis = column % 3;
    double& position = coordinate(displaced->molecule.atoms[atom].position, axis);
    const double original = position, positive = original + step, negative = original - step;
    local_phase("MPI continuum Hessian displacement is not representable on a rank", [&] {
      if (!std::isfinite(original) || !std::isfinite(positive) ||
          !std::isfinite(negative) || positive <= original || negative >= original)
        throw std::invalid_argument("continuum Hessian displacement is not representable");
      position = positive;
    });
    const auto gp = continuum_gradient(*displaced);
    local_phase("MPI continuum Hessian positive gradient is invalid on a rank", [&] {
      validate_gradient(gp);
      position = negative;
    });
    const auto gm = continuum_gradient(*displaced);
    local_phase("MPI continuum Hessian column is invalid on a rank", [&] {
      validate_gradient(gm);
      for (std::size_t row = 0; row < n; ++row) {
        const std::size_t row_atom = row / 3; const std::size_t row_axis = row % 3;
        const auto component = [row_axis](const Vec3& v) { return row_axis == 0 ? v.x : row_axis == 1 ? v.y : v.z; };
        const double value = (component(gp[row_atom]) - component(gm[row_atom])) / (2.0 * step);
        if (!std::isfinite(value))
          throw std::runtime_error("continuum Hessian contains a non-finite entry");
        hessian[row * n + column] = value;
      }
      position = original;
    });
  }
  local_phase("MPI continuum Hessian symmetrization failed on a rank", [&] {
    detail::symmetrize_hessian(hessian, n);
    for (double value : hessian) {
      if (!std::isfinite(value))
        throw std::runtime_error("continuum Hessian symmetrization contains a non-finite entry");
    }
  });
  return hessian;
}

// Exact second derivative for the explicit surface-charge approximation on a
// fixed, non-overlapping atomic-sphere tessellation.  In this path each
// tessera i contributes
//
//   E_i = -1/2 k f A_i/(4 pi r_i) Phi_i^2,
//   Phi_i = sum_a q_a / |R_o(i)+d_i-R_a|,
//
// where o(i) is the owner atom and d_i, A_i and r_i are fixed in the owner
// atom's local frame.  The first-order response used by
// pcm_surface_approximation_gradient is therefore dPhi, and the only new
// object needed here is the Coulomb kernel Hessian
// q (3 uu^T/r^5 - I/r^3).  A tessera's owner source is omitted from dPhi:
// translating both ends leaves that distance unchanged.  This routine does
// not differentiate exposed-area changes at an intersecting sphere union;
// callers outside this fixed-tessellation domain stay on the finite-difference
// reference path below.
bool analytic_surface_hessian_supported(const SolvationRequest& request) {
  if (request.model != ModelKind::IEFPCM && request.model != ModelKind::COSMO)
    return false;
  if (request.continuum_cavity != ContinuumCavity::HardSphere ||
      request.continuum_solver != ContinuumSolver::SurfaceChargeApproximation ||
      !request.electron_density.empty() || !request.electrostatic_sources.empty())
    return false;
  if (request.molecule.atoms.empty() || request.surface_points_per_atom == 0)
    return false;
  if (!std::isfinite(request.solvent.dielectric) || request.solvent.dielectric <= 1.0)
    return false;
  // The generated union surface changes owner/count when expanded spheres
  // intersect.  Reject that non-smooth geometric regime rather than silently
  // returning the Hessian of a frozen tessellation for a different surface.
  for (std::size_t first = 0; first < request.molecule.atoms.size(); ++first) {
    const double first_radius = request.molecule.atoms[first].radius +
                                request.solvent.probe_radius;
    for (std::size_t second = first + 1;
         second < request.molecule.atoms.size(); ++second) {
      const double second_radius = request.molecule.atoms[second].radius +
                                   request.solvent.probe_radius;
      if (norm(request.molecule.atoms[first].position -
               request.molecule.atoms[second].position) <=
          first_radius + second_radius)
        return false;
    }
  }
  return true;
}

std::vector<double> analytic_surface_approximation_hessian(
    const SolvationRequest& request) {
  if (!analytic_surface_hessian_supported(request))
    throw std::invalid_argument(
        "analytic surface Hessian is unavailable for this cavity, solver, or source layout");
  const std::size_t atom_count = request.molecule.atoms.size();
  if (atom_count > std::numeric_limits<std::size_t>::max() / 3)
    throw std::length_error("analytic continuum Hessian dimension exceeds the addressable range");
  const std::size_t degrees = 3 * atom_count;
  if (degrees != 0 && degrees > std::vector<double>().max_size() / degrees)
    throw std::length_error("analytic continuum Hessian storage exceeds the addressable range");

  const auto surface = density_cavity_surface(request);
  std::vector<double> hessian(degrees * degrees, 0.0);
  if (surface.empty()) return hessian;

  constexpr double pi = 3.1415926535897932384626433832795;
  constexpr double coulomb = 14.3996454784255;
  const double eps = std::max(request.solvent.dielectric, 1.0);
  const double screening = request.model == ModelKind::COSMO
      ? 1.0 : 1.0 - 1.0 / eps;
  const double model_scale = request.model == ModelKind::COSMO
      ? cosmo_dielectric_scale(request.solvent) : 1.0;

  struct KernelHessian {
    double xx{0.0}, xy{0.0}, xz{0.0};
    double yy{0.0}, yz{0.0}, zz{0.0};
  };
  auto kernel_component = [](const KernelHessian& matrix, std::size_t row,
                            std::size_t column) {
    if (row == 0 && column == 0) return matrix.xx;
    if (row == 0 && column == 1) return matrix.xy;
    if (row == 0 && column == 2) return matrix.xz;
    if (row == 1 && column == 0) return matrix.xy;
    if (row == 1 && column == 1) return matrix.yy;
    if (row == 1 && column == 2) return matrix.yz;
    if (row == 2 && column == 0) return matrix.xz;
    if (row == 2 && column == 1) return matrix.yz;
    return matrix.zz;
  };
  auto add_kernel = [](KernelHessian& matrix, const Vec3& u, double q,
                       double inverse_cube, double inverse_five,
                       double scale) {
    matrix.xx += scale * q * (3.0 * u.x * u.x * inverse_five - inverse_cube);
    matrix.xy += scale * q * (3.0 * u.x * u.y * inverse_five);
    matrix.xz += scale * q * (3.0 * u.x * u.z * inverse_five);
    matrix.yy += scale * q * (3.0 * u.y * u.y * inverse_five - inverse_cube);
    matrix.yz += scale * q * (3.0 * u.y * u.z * inverse_five);
    matrix.zz += scale * q * (3.0 * u.z * u.z * inverse_five - inverse_cube);
  };

  for (const auto& tessera : surface) {
    if (tessera.atom_index >= atom_count || !std::isfinite(tessera.area) ||
        tessera.area <= 0.0)
      throw std::runtime_error("analytic continuum Hessian encountered an invalid tessera");
    const auto& owner = request.molecule.atoms[tessera.atom_index];
    const double local_radius = norm(tessera.position - owner.position);
    if (!std::isfinite(local_radius) || local_radius <= 0.0)
      throw std::runtime_error("analytic continuum Hessian encountered an invalid tessera radius");
    double potential = 0.0;
    std::vector<Vec3> first(atom_count);
    std::vector<std::array<KernelHessian, 2>> second(
        atom_count, std::array<KernelHessian, 2>{});
    std::vector<std::array<unsigned char, 2>> active(atom_count);
    for (auto& flags : active) flags = {0, 0};
    for (std::size_t source = 0; source < atom_count; ++source) {
      const double charge = request.molecule.atoms[source].charge;
      const Vec3 displacement = tessera.position -
                                request.molecule.atoms[source].position;
      const double radius = norm(displacement);
      const double inverse_radius = 1.0 / std::max(radius, 1.0e-8);
      potential += charge * inverse_radius;
      if (source == tessera.atom_index || radius <= 1.0e-8) continue;
      const double inverse_cube = inverse_radius * inverse_radius * inverse_radius;
      const double inverse_five = inverse_cube * inverse_radius * inverse_radius;
      // d(q/r)/dR_owner = -q*u/r^3; d(q/r)/dR_source = +q*u/r^3.
      first[tessera.atom_index] += displacement * (-charge * inverse_cube);
      first[source] += displacement * (charge * inverse_cube);
      active[tessera.atom_index][0] = active[source][1] = 1;
      // d2(q/r)/dR_j dR_k = s_j s_k q K(u), with s_owner=+1 and
      // s_source=-1 for the derivative of the relative vector.
      add_kernel(second[tessera.atom_index][0], displacement, charge,
                 inverse_cube, inverse_five, 1.0);
      add_kernel(second[tessera.atom_index][1], displacement, charge,
                 inverse_cube, inverse_five, 1.0);
      add_kernel(second[source][0], displacement, charge, inverse_cube,
                 inverse_five, 1.0);
      add_kernel(second[source][1], displacement, charge, inverse_cube,
                 inverse_five, -1.0);
    }
    const double coefficient = -0.5 * coulomb * model_scale * screening *
                               tessera.area / (4.0 * pi * local_radius);
    for (std::size_t first_atom = 0; first_atom < atom_count; ++first_atom)
      for (std::size_t second_atom = 0; second_atom < atom_count; ++second_atom)
        for (std::size_t axis = 0; axis < 3; ++axis)
          for (std::size_t other_axis = 0; other_axis < 3; ++other_axis) {
            const std::size_t row = 3 * first_atom + axis;
            const std::size_t column = 3 * second_atom + other_axis;
            const double row_first = axis == 0 ? first[first_atom].x
                : axis == 1 ? first[first_atom].y : first[first_atom].z;
            const double column_first = other_axis == 0 ? first[second_atom].x
                : other_axis == 1 ? first[second_atom].y : first[second_atom].z;
            hessian[row * degrees + column] +=
                2.0 * coefficient * row_first * column_first;
          }
    // Add Phi*d2Phi. The owner/source relation is sparse. The owner-owner
    // block accumulates every non-owner source and is added once; each
    // source then contributes its own diagonal and owner-source blocks.
    for (std::size_t row_axis = 0; row_axis < 3; ++row_axis)
      for (std::size_t column_axis = 0; column_axis < 3; ++column_axis) {
        const double owner_owner = kernel_component(
            second[tessera.atom_index][0], row_axis, column_axis);
        const double value = 2.0 * coefficient * potential;
        hessian[(3 * tessera.atom_index + row_axis) * degrees +
                (3 * tessera.atom_index + column_axis)] += value * owner_owner;
      }
    for (std::size_t source = 0; source < atom_count; ++source) {
      if (source == tessera.atom_index || !active[source][1]) continue;
      for (std::size_t row_axis = 0; row_axis < 3; ++row_axis)
        for (std::size_t column_axis = 0; column_axis < 3; ++column_axis) {
          const double source_source = kernel_component(second[source][0], row_axis, column_axis);
          const double cross = kernel_component(second[source][1], row_axis, column_axis);
          const double value = 2.0 * coefficient * potential;
          hessian[(3 * source + row_axis) * degrees + (3 * source + column_axis)] +=
              value * source_source;
          hessian[(3 * tessera.atom_index + row_axis) * degrees +
                  (3 * source + column_axis)] += value * cross;
          hessian[(3 * source + row_axis) * degrees +
                  (3 * tessera.atom_index + column_axis)] += value * cross;
        }
    }
  }
  detail::symmetrize_hessian(hessian, degrees);
  for (double value : hessian)
    if (!std::isfinite(value))
      throw std::runtime_error("analytic continuum Hessian contains a non-finite entry");
  return hessian;
}

SolvationResult compute_continuum_model(const SolvationRequest& request) {
  if (request.model == ModelKind::RISM3D)
    throw std::invalid_argument("RISM3D does not use the continuum model kernel");
  bool collectively_validated = continuum_request_agreed;
#ifdef LIBSOLVENT_HAS_MPI
  if (!continuum_request_agreed && mpi_continuum_requested(request) &&
      mpi_runtime_initialized()) {
    // Keep the model-object API consistent with solve(): callers that invoke
    // make_model(...)->compute() directly must enter the same collective
    // request and reaction-query agreement phase.
    agree_continuum_control(request);
    detail::agree_reaction_queries(request, true);
    collectively_validated = true;
  }
#endif
  // The model-object API is public alongside solve().  Validate here as well
  // so direct compute() calls cannot bypass common size, finite-value, Hessian
  // and backend checks performed by the unified entry point.
  // Collective agreement already includes local request/backend validation
  // with a bounded common error broadcast. Avoid repeating rank-local
  // validation after that guard, particularly for mixed host/device builds.
  if (!collectively_validated) {
    validate_request(request);
    validate_parallel_backend(request.parallel);
  }
  SolvationResult result;
  result.distributed = mpi_continuum_requested(request);
  const bool density_independent_cavity = request.electron_density.empty() ||
      (!request.use_density_cavity && !request.use_density_isosurface);
  const bool analytic = request.continuum_cavity == ContinuumCavity::HardSphere &&
      density_independent_cavity &&
      (request.model != ModelKind::SMD || request.solvent.smd_parameterized);
  const bool needs_gradient = request.derivatives != DerivativeLevel::Energy;
  const bool can_reuse_dense_state =
      request.continuum_solver == ContinuumSolver::DenseCollocation &&
      !mpi_continuum_requested(request);
  if (request.continuum_cavity == ContinuumCavity::SWIG) {
    const bool swig_analytic = request.model != ModelKind::SMD || request.solvent.smd_parameterized;
    result = swig_electrostatics_for_request(request, needs_gradient && swig_analytic);
    if (request.model == ModelKind::SMD) {
      const auto cds = smd_cds_for_request(request, needs_gradient && swig_analytic);
      result.energy += cds.energy;
      result.smd_cds_execution = cds.execution;
      if (needs_gradient && swig_analytic) {
        for (std::size_t atom = 0; atom < result.gradient.size(); ++atom)
          result.gradient[atom] += cds.gradient[atom];
      }
    }
    if (needs_gradient && !swig_analytic) result.gradient = finite_difference_gradient(request);
  } else if (request.continuum_solver == ContinuumSolver::MatrixFree) {
    result = detail::solve_matrix_free_continuum_electrostatics(request, needs_gradient && analytic);
    if (request.model == ModelKind::SMD) {
      // Geometry and COT coefficients are prepared once for both outputs.
      const auto cds = smd_cds_for_request(request, needs_gradient && analytic);
      result.energy += cds.energy;
      result.smd_cds_execution = cds.execution;
      if (needs_gradient && analytic) {
        for (std::size_t atom = 0; atom < result.gradient.size(); ++atom)
          result.gradient[atom] += cds.gradient[atom];
      }
    }
    if (needs_gradient && !analytic) result.gradient = finite_difference_gradient(request);
  } else if (can_reuse_dense_state) {
    const bool conductor = request.model == ModelKind::COSMO;
    const auto surface = density_cavity_surface(request);
    auto state = solve_dense_boundary(request, surface, conductor);
    for (std::size_t i = 0; i < state.potential.size(); ++i)
      result.energy += 0.5 * coulomb_prefactor * state.potential[i] * state.charges[i];
    if (conductor) result.energy *= cosmo_dielectric_scale(request.solvent);
    if ((needs_gradient && analytic) || !request.reaction_potential_points.empty())
      result.gradient = dense_boundary_gradient(request, surface, conductor, std::move(state),
          &result.reaction_potential, needs_gradient && analytic);
    if (request.model == ModelKind::SMD) {
      const auto cds = smd_cds_for_request(request, needs_gradient && analytic);
      result.energy += cds.energy;
      result.smd_cds_execution = cds.execution;
      if (needs_gradient && analytic) {
        for (std::size_t atom = 0; atom < result.gradient.size(); ++atom)
          result.gradient[atom] += cds.gradient[atom];
      }
    }
    if (needs_gradient && !analytic) result.gradient = finite_difference_gradient(request);
  } else {
    result.energy = continuum_energy(request, &result.reaction_potential);
    if (needs_gradient) result.gradient = continuum_gradient(request);
  }
  if (request.derivatives == DerivativeLevel::Hessian) {
    // Use the closed-form second derivative where the surface approximation
    // is a fixed non-overlapping atomic tessellation.  Every other model or
    // geometry keeps the independent central-difference reference path,
    // whose scope includes surface-owner changes and response kernels that do
    // not yet have second-order contractions.
    if (analytic_surface_hessian_supported(request)) {
      result.hessian = analytic_surface_approximation_hessian(request);
      result.hessian_source = HessianSource::AnalyticSurfaceApproximation;
    } else {
      result.hessian = finite_difference_hessian(request);
      result.hessian_source = HessianSource::CentralDifferenceReference;
    }
  }
  return result;
}

class PCM final : public ImplicitSolvationModel {
public:
  std::string name() const override { return "IEFPCM"; }
  SolvationResult compute(const SolvationRequest& request) const override {
    preflight_model_object(request, ModelKind::IEFPCM,
                           "the IEFPCM model object requires request.model=IEFPCM");
    detail::SolvationOperationScope operation_scope(true);
    return compute_continuum_model(request);
  }
};
class COSMO final : public ImplicitSolvationModel {
public:
  std::string name() const override { return "COSMO"; }
  SolvationResult compute(const SolvationRequest& request) const override {
    preflight_model_object(request, ModelKind::COSMO,
                           "the COSMO model object requires request.model=COSMO");
    detail::SolvationOperationScope operation_scope(true);
    return compute_continuum_model(request);
  }
};
class SMD final : public ImplicitSolvationModel {
public:
  std::string name() const override { return "SMD"; }
  SolvationResult compute(const SolvationRequest& request) const override {
    preflight_model_object(request, ModelKind::SMD,
                           "the SMD model object requires request.model=SMD");
    detail::SolvationOperationScope operation_scope(true);
    return compute_continuum_model(request);
  }
};
class RISM3D final : public ImplicitSolvationModel {
public:
  std::string name() const override { return "3D-RISM"; }
  SolvationResult compute(const SolvationRequest& request) const override {
    preflight_model_object(request, ModelKind::RISM3D,
                           "the 3D-RISM model object requires request.model=RISM3D");
    detail::SolvationOperationScope operation_scope(true);
    // solve() owns the MPI equation/preflight dispatch and does not call
    // make_model() for RISM3D, so this adapter provides the same public model
    // object API without recursing through the factory.
    return solve(request);
  }
};
} // namespace

SmdCdsPlan::SmdCdsPlan(const Molecule& molecule, double probe_radius)
    : probe_(probe_radius) {
  SolvationRequest request;
  request.model = ModelKind::SMD;
  request.parallel.backend = ParallelBackend::Serial;
  request.molecule = molecule;
  request.solvent = solvent_parameters("water");
  request.solvent.smd_probe_radius = probe_;
  validate_request(request);

  const auto count = molecule.atoms.size();
  std::vector<double> weights(count, 1.0);
  auto areas = prepare_smd_cds_geometry(request, weights).evaluate(0, count, false);
  const auto contacts = smd_contacts(molecule);
  area_ = areas.weighted_area;
  for (std::size_t i = 0; i < count; ++i) {
    const double radius = smd_vdw_radius(molecule.atoms[i].atomic_number);
    const double ratio = radius / (radius + probe_);
    contact_ += areas.areas[i] * ratio * ratio;
  }
  // At fixed geometry the contact functions are constants. Contract each
  // unit descriptor with the same areas using the *original* coefficient
  // routines, including the nonlinear C-N and N-C connectivity factors.
  auto contract = [&] {
    fill_smd_cds_coefficients_cal(request, weights, 0, count, &contacts);
    long double sum = 0;
    for (std::size_t i = 0; i < count; ++i)
      sum += static_cast<long double>(areas.areas[i]) * weights[i];
    return static_cast<double>(sum * (kcal_to_ev / 1000.0));
  };
  water_ = contract();
  auto& s = request.solvent;
  s.name = "organic";
  s.smd_macroscopic_surface_tension = s.smd_aromaticity = s.smd_halogenicity = 0.0;
  s.smd_refractive_index = 1.0;
  s.smd_hbond_acidity = s.smd_hbond_basicity = 0.0;
  n_ = contract();
  s.smd_refractive_index = 0.0;
  s.smd_hbond_acidity = 1.0;
  alpha_ = contract();
  s.smd_hbond_acidity = 0.0;
  s.smd_hbond_basicity = 1.0;
  beta_ = contract();
  atom_areas_ = std::move(areas.areas);
}

SmdCdsTerms SmdCdsPlan::evaluate(const SolventParameters& solvent) const {
  validate_smd_cds_descriptors(solvent);
  if (solvent.smd_probe_radius != probe_)
    throw std::invalid_argument("Rebuild the CDS plan for a different probe radius");
  SmdCdsTerms terms;
  if (is_water_solvent(solvent)) {
    terms.aqueous = water_;
  } else {
    terms.refractive = n_ * solvent.smd_refractive_index;
    terms.acidity = alpha_ * solvent.smd_hbond_acidity;
    terms.basicity = beta_ * solvent.smd_hbond_basicity;
    const auto [tension, aromatic, halogen] = organic_surface_terms(solvent);
    const double factor = area_ * (kcal_to_ev / 1000.0);
    terms.surface_tension = factor * tension;
    terms.aromaticity = factor * aromatic;
    terms.halogenicity = factor * halogen;
  }
  if (!std::isfinite(terms.energy()))
    throw std::overflow_error("SMD CDS energy is not representable");
  return terms;
}

std::unique_ptr<ImplicitSolvationModel> make_model(ModelKind kind) {
  switch (kind) {
    case ModelKind::IEFPCM: return std::make_unique<PCM>();
    case ModelKind::COSMO: return std::make_unique<COSMO>();
    case ModelKind::SMD: return std::make_unique<SMD>();
    case ModelKind::RISM3D: return std::make_unique<RISM3D>();
  }
  throw std::invalid_argument("unknown implicit-solvation model kind");
}

SmdCdsCapacityCalibration calibrate_smd_cds_capacity(
    const SolvationRequest& request, const SmdCdsCalibrationOptions& options) {
  const auto begin = std::chrono::steady_clock::now();
  const bool distributed = mpi_continuum_requested(request);
  bool agreed = false;
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed && mpi_runtime_initialized()) {
    detail::agree_solvation_operation(request, 2);
    agree_continuum_control(request);
    agree_smd_cds_calibration_options(request, options);
    agreed = true;
  }
#endif
  detail::SolvationOperationScope operation_scope(agreed);
  if (!agreed) {
    validate_request(request);
    validate_parallel_backend(request.parallel);
    validate_smd_cds_calibration_input(request, options);
  }
  if (distributed && !mpi_runtime_initialized())
    throw std::invalid_argument("CDS capacity calibration requires active MPI_Init_thread");
  const SmdCdsCollectives collective(distributed);
  SmdCdsCapacityCalibration result;
  result.atoms = request.molecule.atoms.size();
  result.sample_owners = std::min(result.atoms, options.sample_owners);
  result.sample_begin = (result.atoms - result.sample_owners) / 2;
  result.requested_derivatives = request.derivatives;
  result.with_gradient = request.derivatives != DerivativeLevel::Energy;
  detail::HostWorkBudget budget;
  constexpr std::size_t name_bytes = 64;
  std::array<char, name_bytes> local_name{};
  std::vector<char> names;
  std::vector<unsigned long long> counts, iterations;
  std::vector<std::pair<double, std::pair<double, std::size_t>>> samples;
  collective.phase("CDS capacity diagnostics preparation failed", [&] {
    // Runtime/thread queries are deliberately outside timed local calls.
    budget = detail::host_work_budget(request.parallel);
    const std::string_view space(budget.execution_space);
    if (space.empty() || space.size() >= name_bytes || space.find_first_of(",;\r\n") != std::string_view::npos)
      throw std::invalid_argument("invalid CDS capacity host execution name");
    std::copy(space.begin(), space.end(), local_name.begin());
    const auto world = static_cast<std::size_t>(collective.world());
    if (world > names.max_size() / name_bytes || world > counts.max_size() / 2)
      throw std::length_error("CDS capacity rank diagnostics exceed addressable storage");
    names.resize(world * name_bytes); counts.resize(world * 2); iterations.resize(world);
    samples.resize(options.repeats);
    result.rank_owners_per_second.resize(world); result.rank_seconds.resize(world);
    result.rank_weights.assign(world, 1.0); result.rank_batch_iterations.resize(world);
    result.rank_host_thread_capacity.resize(world); result.rank_owner_jobs.resize(world);
    result.rank_execution_spaces.resize(world);
  });
  const unsigned long long local_counts[2] = {budget.capacity, std::min(budget.capacity, result.sample_owners)};
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed) {
    MPI_Allgather(local_counts, 2, MPI_UNSIGNED_LONG_LONG, counts.data(), 2, MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);
    MPI_Allgather(local_name.data(), static_cast<int>(name_bytes), MPI_CHAR,
                  names.data(), static_cast<int>(name_bytes), MPI_CHAR, MPI_COMM_WORLD);
  } else
#endif
  { std::copy(local_counts, local_counts + 2, counts.begin()); std::copy(local_name.begin(), local_name.end(), names.begin()); }
  collective.phase("CDS capacity host diagnostics failed", [&] {
    for (int rank = 0; rank < collective.world(); ++rank) {
      const auto capacity = counts[2 * static_cast<std::size_t>(rank)];
      const auto jobs = counts[2 * static_cast<std::size_t>(rank) + 1];
      if (capacity == 0 || capacity > std::numeric_limits<std::size_t>::max() ||
          jobs != std::min<unsigned long long>(capacity, result.sample_owners))
        throw std::runtime_error("invalid CDS capacity host budget metadata");
      result.rank_host_thread_capacity[rank] = static_cast<std::size_t>(capacity);
      result.rank_owner_jobs[rank] = static_cast<std::size_t>(jobs);
      const char* start = names.data() + static_cast<std::size_t>(rank) * name_bytes;
      const char* end = std::find(start, start + name_bytes, '\0');
      if (end == start || end == start + name_bytes) throw std::runtime_error("invalid CDS capacity execution name");
      result.rank_execution_spaces[rank].assign(start, end);
    }
  });
  if (result.sample_owners == 0) {
    result.wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    return result;
  }
  double rate = 0, seconds = 0;
  std::size_t selected_iterations = 0;
  collective.phase("CDS capacity local measurement failed", [&] {
    volatile double observed_energy = 0;
    auto compute = [&] {
      std::atomic_signal_fence(std::memory_order_seq_cst);
      const auto value = exact_smd_cds_work(request, result.with_gradient, result.sample_begin,
          result.sample_begin + result.sample_owners, budget);
      observed_energy = value.energy;
      std::atomic_signal_fence(std::memory_order_seq_cst);
    };
    for (std::size_t i = 0; i < options.warmup; ++i) compute();
    std::size_t batch = 1;
    for (std::size_t sample = 0; sample < options.repeats; ++sample) {
      while (true) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < batch; ++i) compute();
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (!std::isfinite(elapsed) || elapsed <= 0) throw std::runtime_error("CDS capacity timer is not positive and finite");
        if (elapsed >= options.minimum_seconds || batch == options.max_iterations_per_sample) {
          const double throughput = static_cast<double>(result.sample_owners) * static_cast<double>(batch) / elapsed;
          if (!std::isfinite(throughput) || throughput <= 0) throw std::overflow_error("CDS capacity rate is not positive and finite");
          samples[sample] = {throughput, {elapsed, batch}};
          break;
        }
        batch = batch > options.max_iterations_per_sample / 2 ? options.max_iterations_per_sample : 2 * batch;
      }
    }
    std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    const auto& median = samples[samples.size() / 2];
    rate = median.first; seconds = median.second.first; selected_iterations = median.second.second;
    (void)observed_energy;
  });
  const unsigned long long local_iterations = selected_iterations;
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed) {
    MPI_Allgather(&rate, 1, MPI_DOUBLE, result.rank_owners_per_second.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgather(&seconds, 1, MPI_DOUBLE, result.rank_seconds.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgather(&local_iterations, 1, MPI_UNSIGNED_LONG_LONG, iterations.data(), 1, MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);
  } else
#endif
  { result.rank_owners_per_second[0] = rate; result.rank_seconds[0] = seconds; iterations[0] = local_iterations; }
  collective.phase("CDS capacity normalization failed", [&] {
    const double maximum = *std::max_element(result.rank_owners_per_second.begin(), result.rank_owners_per_second.end());
    for (int rank = 0; rank < collective.world(); ++rank) {
      const auto value = result.rank_owners_per_second[rank];
      if (!std::isfinite(value) || value <= 0 || !std::isfinite(result.rank_seconds[rank]) ||
          result.rank_seconds[rank] <= 0 || iterations[rank] == 0 ||
          iterations[rank] > options.max_iterations_per_sample || iterations[rank] > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("invalid CDS capacity sample diagnostics");
      result.rank_batch_iterations[rank] = static_cast<std::size_t>(iterations[rank]);
      if (collective.rank() == 0) {
        const double weight = value / maximum;
        if (!std::isfinite(weight) || weight <= 0) throw std::overflow_error("CDS capacity normalization underflows a positive rate");
        result.rank_weights[rank] = weight;
      }
    }
  });
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed) MPI_Bcast(result.rank_weights.data(), collective.world(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
  result.local_weight = result.rank_weights[collective.rank()];
  result.measured = true;
  result.wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  return result;
}

ContinuumCapacityCalibration calibrate_continuum_boundary_capacity(
    const SolvationRequest& request, const ContinuumCalibrationOptions& options) {
  const auto begin = std::chrono::steady_clock::now();
  const bool mpi_requested = mpi_continuum_requested(request);
  bool collectively_validated = false;
#ifdef LIBSOLVENT_HAS_MPI
  if (mpi_requested && mpi_runtime_initialized()) {
    // Use the same full physical/source agreement and guarded request validation
    // as solve() before calibration-specific local checks or model dispatch.
    detail::agree_solvation_operation(request, 1);
    agree_continuum_control(request);
    agree_continuum_calibration_options(request, options);
    collectively_validated = true;
  }
#endif
  detail::SolvationOperationScope operation_scope(collectively_validated);
  if (!collectively_validated) {
    validate_request(request);
    validate_parallel_backend(request.parallel);
    validate_continuum_calibration_input(request, options);
  }
  if (mpi_requested && !mpi_runtime_initialized())
    throw std::invalid_argument("MPI continuum capacity calibration requires active MPI_Init");
  auto result = request.continuum_cavity == ContinuumCavity::SWIG
      ? detail::calibrate_swig_boundary_capacity(request, options)
      : detail::calibrate_hard_sphere_boundary_capacity(request, options);
  result.wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  return result;
}

SolvationResult solve(const SolvationRequest& request) {
  bool continuum_collectively_validated = false;
#ifdef LIBSOLVENT_HAS_MPI
  const bool mpi_requested = mpi_continuum_requested(request);
  if (mpi_requested && mpi_runtime_initialized())
    detail::agree_solvation_operation(request, 0);
#else
  const bool mpi_requested = request.parallel.backend == ParallelBackend::MPI;
#endif
  detail::SolvationOperationScope operation_scope(
      mpi_requested && mpi_runtime_initialized());
  if (mpi_requested && request.model != ModelKind::RISM3D &&
      mpi_runtime_initialized()) {
#ifdef LIBSOLVENT_HAS_MPI
    agree_continuum_control(request);
    continuum_collectively_validated = true;
#endif
  }
  // Enter the MPI RISM adapter before any rank-local validation.  The adapter
  // performs equation/input agreement first, then validates and dispatches;
  // this keeps mixed invalid requests from splitting the communicator.
  if (request.model == ModelKind::RISM3D && mpi_requested)
    return solve_rism3d_mpi(request);
  detail::agree_reaction_queries(request, mpi_continuum_requested(request));
  if (!continuum_collectively_validated) {
    validate_request(request);
    validate_parallel_backend(request.parallel);
  }
  if (mpi_requested && request.model != ModelKind::RISM3D &&
      request.continuum_solver == ContinuumSolver::DenseCollocation) {
    throw std::invalid_argument(
        "MPI continuum solve supports SurfaceChargeApproximation or MatrixFree");
  }
  if (mpi_requested && request.parallel.backend == ParallelBackend::MPI &&
      !mpi_runtime_initialized()) {
    if (request.model != ModelKind::RISM3D) {
      throw std::invalid_argument("MPI continuum solve requires MPI_Init before solve()");
    }
    throw std::runtime_error("MPI backend requires MPI_Init before solve()");
  }
  if (request.model == ModelKind::RISM3D) {
    validate_rism_request(request);
    if (has_rism_convolution_kernel(request.solvent)) {
#if !defined(LIBSOLVENT_HAS_KOKKOS) || !defined(LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED)
      if (mpi_requested) {
        throw std::invalid_argument(
            "MPI rism_convolution_kernel requires the distributed Kokkos-FFT backend");
      }
#else
      if (mpi_requested &&
          (!use_kokkos(request.parallel) || !request.parallel.distributed_fft)) {
        throw std::invalid_argument(
            "MPI rism_convolution_kernel requires initialized Kokkos and distributed_fft=true");
      }
#endif
      const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
      if (n > std::numeric_limits<std::size_t>::max() / n ||
          n * n > std::numeric_limits<std::size_t>::max() / n ||
          request.solvent.rism_convolution_kernel.size() != n * n * n) {
        throw std::invalid_argument(
            "rism_convolution_kernel must contain exactly grid_points^3 values (minimum grid_points is 4)");
      }
    }
    if (has_rism_site_convolution_kernels(request.solvent) && mpi_requested) {
#if !defined(LIBSOLVENT_HAS_KOKKOS) || !defined(LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED)
      throw std::invalid_argument(
          "MPI rism_site_convolution_kernels requires the distributed Kokkos-FFT backend");
#else
      if (!use_kokkos(request.parallel) || !request.parallel.distributed_fft) {
        throw std::invalid_argument(
            "MPI rism_site_convolution_kernels requires initialized Kokkos and distributed_fft=true");
      }
#endif
    }
    if (mpi_requested) return solve_rism3d_mpi(request);
    return solve_rism3d(request);
  }
  ContinuumAgreementScope agreement_scope(continuum_collectively_validated);
  return make_model(request.model)->compute(request);
}
} // namespace libsolvent

SolventKernals::SolvationResult SolventKernals::evaluate(const SolvationRequest& request) {
  const auto& execution = request.parallel;
  if (!libsolvent::kokkos_runtime_initialized())
    throw std::logic_error("SolventKernals::evaluate requires the host to initialize Kokkos");
  if ((execution.backend != ParallelBackend::Auto &&
       execution.backend != ParallelBackend::Kokkos) || execution.deterministic)
    throw std::invalid_argument("SolventKernals::evaluate requires the local Kokkos backend");
  if (execution.rank != 0 || execution.world_size != 1 ||
      execution.continuum_rank_weight != 1.0 ||
      execution.smd_cds_partition != libsolvent::SmdCdsPartition::UniformAtoms ||
      execution.smd_cds_rank_weight != 1.0 ||
      execution.halo_transport == libsolvent::HaloTransport::DeviceDirect)
    throw std::invalid_argument("SolventKernals::evaluate accepts one complete local request, not a rank partition");
  if (request.model == ModelKind::RISM3D)
    return libsolvent::detail::solve_local_kokkos_rism(request);
  return libsolvent::solve(request);
}
