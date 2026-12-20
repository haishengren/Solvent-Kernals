#include "SolventKernals/SolventKernals.hpp"
#include "SolventKernals/Cpu.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "libsolvent/libsolvent.hpp"
#ifndef LIBSOLVENT_CUDA_RISM_ONLY
#include "../src/rism_oz_response.hpp"
#endif

#include <memory>
#include <utility>

namespace py = pybind11;
using namespace libsolvent;

void bind_hessian_work(py::module_& m);
void bind_dielectric(py::module_&);
void bind_surface_cpcm(py::module_& m);

PYBIND11_MODULE(_libsolvent, m) {
  // Keep the bindings deliberately value based. A Python caller can construct
  // a complete SolvationRequest, pass it to solve(), and retain the request
  // while the C++ solver runs. Long-running calls release the GIL so several
  // independent molecules can be evaluated from Python worker threads.
  m.doc() = "Python bindings for SolventKernals";
  m.attr("__version__") = SOLVENTKERNALS_VERSION;

  py::enum_<ModelKind>(m, "ModelKind")
      .value("IEFPCM", ModelKind::IEFPCM)
      .value("COSMO", ModelKind::COSMO)
      .value("SMD", ModelKind::SMD)
      .value("RISM3D", ModelKind::RISM3D)
      .export_values();
  py::enum_<ContinuumSolver>(m, "ContinuumSolver")
      .value("SurfaceChargeApproximation", ContinuumSolver::SurfaceChargeApproximation)
      .value("DenseCollocation", ContinuumSolver::DenseCollocation)
      .value("MatrixFree", ContinuumSolver::MatrixFree)
      .export_values();
  py::enum_<ContinuumCavity>(m, "ContinuumCavity")
      .value("HardSphere", ContinuumCavity::HardSphere)
      .value("SWIG", ContinuumCavity::SWIG)
      .export_values();
  py::enum_<RismHessianSeed>(m, "RismHessianSeed")
      .value("Independent", RismHessianSeed::Independent)
      .value("CopyDirect", RismHessianSeed::CopyDirect)
      .value("ReflectDirect", RismHessianSeed::ReflectDirect)
      .value("ClosureTransport", RismHessianSeed::ClosureTransport)
      .value("ProjectedClosure", RismHessianSeed::ProjectedClosure);
  py::enum_<RismAcceleration>(m, "RismAcceleration")
      .value("Auto", RismAcceleration::Auto)
      .value("LinearMixing", RismAcceleration::LinearMixing)
      .value("DIIS", RismAcceleration::DIIS)
      .export_values();
  py::enum_<DerivativeLevel>(m, "DerivativeLevel")
      .value("Energy", DerivativeLevel::Energy)
      .value("Gradient", DerivativeLevel::Gradient)
      .value("Hessian", DerivativeLevel::Hessian)
      .export_values();
  py::enum_<HessianSource>(m, "HessianSource")
      .value("NotRequested", HessianSource::NotRequested)
      .value("AnalyticSurfaceApproximation", HessianSource::AnalyticSurfaceApproximation)
      .value("CentralDifferenceReference", HessianSource::CentralDifferenceReference)
      .export_values();
  py::enum_<RismClosure>(m, "RismClosure")
      .value("KH", RismClosure::KH)
      .value("HNC", RismClosure::HNC)
      .export_values();
  py::enum_<RismEquation>(m, "RismEquation")
      .value("ReferenceFunctional", RismEquation::ReferenceFunctional)
      .value("OrnsteinZernike", RismEquation::OrnsteinZernike)
      .export_values();
  py::enum_<RismLongRangeTreatment>(m, "RismLongRangeTreatment")
      .value("Disabled", RismLongRangeTreatment::Disabled)
      .value("NeutralSolvent", RismLongRangeTreatment::NeutralSolvent)
      .value("IonicSolvent", RismLongRangeTreatment::IonicSolvent)
      .export_values();
  py::enum_<RismLongRangePath>(m, "RismLongRangePath")
      .value("Disabled", RismLongRangePath::Disabled)
      .value("ReciprocalFFT", RismLongRangePath::ReciprocalFFT)
      .value("RealSpaceAsymptotic", RismLongRangePath::RealSpaceAsymptotic)
      .export_values();
  py::enum_<SmdRadiiMode>(m, "SmdRadiiMode")
      .value("Intrinsic", SmdRadiiMode::Intrinsic)
      .value("AtomProvided", SmdRadiiMode::AtomProvided)
      .export_values();
  py::enum_<ParallelBackend>(m, "ParallelBackend")
      .value("Auto", ParallelBackend::Auto)
      .value("Serial", ParallelBackend::Serial)
      .value("Kokkos", ParallelBackend::Kokkos)
      .value("MPI", ParallelBackend::MPI)
      .export_values();
  py::enum_<Accelerator>(m, "Accelerator")
      .value("Auto", Accelerator::Auto)
      .value("CPU", Accelerator::CPU)
      .value("CUDA", Accelerator::CUDA)
      .value("HIP", Accelerator::HIP)
      .value("SYCL", Accelerator::SYCL)
      .export_values();
  py::enum_<HaloTransport>(m, "HaloTransport")
      .value("Auto", HaloTransport::Auto)
      .value("HostStaged", HaloTransport::HostStaged)
      .value("DeviceDirect", HaloTransport::DeviceDirect)
      .export_values();
  py::enum_<SmdCdsPartition>(m, "SmdCdsPartition")
      .value("UniformAtoms", SmdCdsPartition::UniformAtoms)
      .value("CapacityWeightedCost", SmdCdsPartition::CapacityWeightedCost)
      .export_values();

  py::class_<Vec3>(m, "Vec3")
      .def(py::init<>())
      .def(py::init<double, double, double>(), py::arg("x"), py::arg("y"),
           py::arg("z"))
      .def_readwrite("x", &Vec3::x)
      .def_readwrite("y", &Vec3::y)
      .def_readwrite("z", &Vec3::z)
      .def("as_tuple", [](const Vec3& value) {
        return py::make_tuple(value.x, value.y, value.z);
      })
      .def("__repr__", [](const Vec3& value) {
        return "Vec3(" + std::to_string(value.x) + ", " +
               std::to_string(value.y) + ", " + std::to_string(value.z) + ")";
      });

  py::class_<Atom>(m, "Atom")
      .def(py::init<>())
      .def(py::init<int, double, double, Vec3>(), py::arg("atomic_number"),
           py::arg("charge"), py::arg("radius") = 1.5,
           py::arg("position") = Vec3{})
      .def_readwrite("atomic_number", &Atom::atomic_number)
      .def_readwrite("charge", &Atom::charge)
      .def_readwrite("radius", &Atom::radius)
      .def_readwrite("position", &Atom::position)
      .def_readwrite("rism_lj_sigma", &Atom::rism_lj_sigma)
      .def_readwrite("rism_lj_epsilon", &Atom::rism_lj_epsilon);
  py::class_<Bond>(m, "Bond")
      .def(py::init<>())
      .def(py::init<std::size_t, std::size_t, unsigned>(), py::arg("first"),
           py::arg("second"), py::arg("order") = 1)
      .def_readwrite("first", &Bond::first)
      .def_readwrite("second", &Bond::second)
      .def_readwrite("order", &Bond::order);
  py::class_<Molecule>(m, "Molecule")
      .def(py::init<>())
      .def(py::init<std::vector<Atom>, std::vector<Bond>>(), py::arg("atoms"),
           py::arg("bonds") = std::vector<Bond>{})
      .def_readwrite("atoms", &Molecule::atoms)
      .def_readwrite("bonds", &Molecule::bonds)
      .def("total_charge", &Molecule::total_charge);

  py::class_<ChargeSource>(m, "ChargeSource")
      .def(py::init<>())
      .def(py::init<Vec3, double>(), py::arg("position"), py::arg("charge"))
      .def_readwrite("position", &ChargeSource::position)
      .def_readwrite("charge", &ChargeSource::charge);
  py::class_<ElectronDensityPoint>(m, "ElectronDensityPoint")
      .def(py::init<>())
      .def(py::init<Vec3, double, double>(), py::arg("position"),
           py::arg("density"), py::arg("weight") = 1.0)
      .def_readwrite("position", &ElectronDensityPoint::position)
      .def_readwrite("density", &ElectronDensityPoint::density)
      .def_readwrite("weight", &ElectronDensityPoint::weight);
  py::class_<RismSite>(m, "RismSite")
      .def(py::init<>())
      .def(py::init<std::string>(), py::arg("name"))
      .def_readwrite("name", &RismSite::name)
      .def_readwrite("charge", &RismSite::charge)
      .def_readwrite("bulk_density", &RismSite::bulk_density)
      .def_readwrite("correlation_length", &RismSite::correlation_length)
      .def_readwrite("lj_sigma", &RismSite::lj_sigma)
      .def_readwrite("lj_epsilon", &RismSite::lj_epsilon);
  py::class_<RismRadialSusceptibility>(m, "RismRadialSusceptibility")
      .def(py::init<>())
      .def_readwrite("wave_number_spacing", &RismRadialSusceptibility::wave_number_spacing)
      .def_readwrite("sample_count", &RismRadialSusceptibility::sample_count)
      .def_readwrite("values", &RismRadialSusceptibility::values);

  py::class_<AmberXvvData>(m, "AmberXvvData")
      .def_readonly("temperature", &AmberXvvData::temperature)
      .def_readonly("dielectric", &AmberXvvData::dielectric)
      .def_readonly("compressibility", &AmberXvvData::compressibility)
      .def_readonly("charge_smearing", &AmberXvvData::charge_smearing)
      .def_readonly("radial_grid_spacing", &AmberXvvData::radial_grid_spacing)
      .def_readonly("inverse_debye_length", &AmberXvvData::inverse_debye_length)
      .def_readonly("sites", &AmberXvvData::sites)
      .def_readonly("species_charges", &AmberXvvData::species_charges)
      .def_readonly("multiplicities", &AmberXvvData::multiplicities)
      .def_readonly("sites_per_species", &AmberXvvData::sites_per_species)
      .def_readonly("susceptibility", &AmberXvvData::susceptibility)
      .def_readonly("background_correction", &AmberXvvData::background_correction)
      .def_readonly("delhv0", &AmberXvvData::delhv0)
      .def_readonly("delhv0_dt", &AmberXvvData::delhv0_dt)
      .def_readonly("source_path", &AmberXvvData::source_path)
      .def_readonly("reciprocity_max_absolute_error",
                    &AmberXvvData::reciprocity_max_absolute_error)
      .def_readonly("reciprocity_max_relative_correction",
                    &AmberXvvData::reciprocity_max_relative_correction);

  py::class_<SolventParameters>(m, "SolventParameters")
      .def(py::init<>())
      .def_readwrite("name", &SolventParameters::name)
      .def_readwrite("dielectric", &SolventParameters::dielectric)
      .def_readwrite("probe_radius", &SolventParameters::probe_radius)
      .def_readwrite("smd_probe_radius", &SolventParameters::smd_probe_radius)
      .def_readwrite("ionic_strength", &SolventParameters::ionic_strength)
      .def_readwrite("temperature", &SolventParameters::temperature)
      .def_readwrite("surface_tension", &SolventParameters::surface_tension)
      .def_readwrite("dispersion_surface_coefficient", &SolventParameters::dispersion_surface_coefficient)
      .def_readwrite("repulsion_surface_coefficient", &SolventParameters::repulsion_surface_coefficient)
      .def_readwrite("smd_refractive_index", &SolventParameters::smd_refractive_index)
      .def_readwrite("smd_hbond_acidity", &SolventParameters::smd_hbond_acidity)
      .def_readwrite("smd_hbond_basicity", &SolventParameters::smd_hbond_basicity)
      .def_readwrite("smd_aromaticity", &SolventParameters::smd_aromaticity)
      .def_readwrite("smd_halogenicity", &SolventParameters::smd_halogenicity)
      .def_readwrite("smd_macroscopic_surface_tension", &SolventParameters::smd_macroscopic_surface_tension)
      .def_readwrite("smd_parameterized", &SolventParameters::smd_parameterized)
      .def_readwrite("rism_inverse_debye_length", &SolventParameters::rism_inverse_debye_length)
      .def_readwrite("rism_compressibility", &SolventParameters::rism_compressibility)
      .def_readwrite("rism_charge_smearing", &SolventParameters::rism_charge_smearing)
      .def_readwrite("rism_background_correction", &SolventParameters::rism_background_correction)
      .def_readwrite("rism_delhv0", &SolventParameters::rism_delhv0)
      .def_readwrite("rism_delhv0_dt", &SolventParameters::rism_delhv0_dt)
      .def_readwrite("rism_species_charges", &SolventParameters::rism_species_charges)
      .def_readwrite("rism_sites", &SolventParameters::rism_sites)
      .def_readwrite("rism_direct_correlation", &SolventParameters::rism_direct_correlation)
      .def_readwrite("rism_convolution_kernel", &SolventParameters::rism_convolution_kernel)
      .def_readwrite("rism_site_convolution_kernels", &SolventParameters::rism_site_convolution_kernels)
      .def_readwrite("cosmo_dielectric_offset", &SolventParameters::cosmo_dielectric_offset)
      .def_readwrite("rism_bulk_susceptibility", &SolventParameters::rism_bulk_susceptibility)
      .def_readwrite("rism_bulk_susceptibility_local", &SolventParameters::rism_bulk_susceptibility_local)
      .def_readwrite("rism_bulk_susceptibility_local_z_begin", &SolventParameters::rism_bulk_susceptibility_local_z_begin)
      .def_readwrite("rism_bulk_susceptibility_local_z_extent", &SolventParameters::rism_bulk_susceptibility_local_z_extent)
      .def_readwrite("rism_radial_susceptibility", &SolventParameters::rism_radial_susceptibility);

  py::class_<ParallelOptions>(m, "ParallelOptions")
      .def(py::init<>())
      .def_readwrite("backend", &ParallelOptions::backend)
      .def_readwrite("accelerator", &ParallelOptions::accelerator)
      .def_readwrite("halo_transport", &ParallelOptions::halo_transport)
      .def_readwrite("tile_size", &ParallelOptions::tile_size)
      .def_readwrite("deterministic", &ParallelOptions::deterministic)
      .def_readwrite("distributed_fft", &ParallelOptions::distributed_fft)
      .def_readwrite("device_id", &ParallelOptions::device_id)
      .def_readwrite("threads_per_rank", &ParallelOptions::threads_per_rank)
      .def_readwrite("rank", &ParallelOptions::rank)
      .def_readwrite("world_size", &ParallelOptions::world_size)
      .def_readwrite("continuum_rank_weight", &ParallelOptions::continuum_rank_weight)
      .def_readwrite("record_continuum_timings", &ParallelOptions::record_continuum_timings)
      .def_readwrite("smd_cds_partition", &ParallelOptions::smd_cds_partition)
      .def_readwrite("smd_cds_rank_weight", &ParallelOptions::smd_cds_rank_weight);
  py::class_<SmdCdsTerms>(m, "SmdCdsTerms")
      .def_readonly("aqueous", &SmdCdsTerms::aqueous)
      .def_readonly("refractive", &SmdCdsTerms::refractive)
      .def_readonly("acidity", &SmdCdsTerms::acidity)
      .def_readonly("basicity", &SmdCdsTerms::basicity)
      .def_readonly("surface_tension", &SmdCdsTerms::surface_tension)
      .def_readonly("aromaticity", &SmdCdsTerms::aromaticity)
      .def_readonly("halogenicity", &SmdCdsTerms::halogenicity)
      .def_property_readonly("energy", &SmdCdsTerms::energy);
  py::class_<SmdCdsPlan>(m, "SmdCdsPlan",
                         "Energy-only intrinsic SMD CDS at fixed geometry (Angstrom, eV).")
      .def(py::init<const Molecule&, double>(), py::arg("molecule"),
           py::arg("probe_radius") = 0.4)
      .def_property_readonly("atom_areas", &SmdCdsPlan::atom_areas)
      .def_property_readonly("area", &SmdCdsPlan::area)
      .def_property_readonly("contact_area", &SmdCdsPlan::contact_area)
      .def("evaluate", &SmdCdsPlan::evaluate, py::arg("solvent"));
  py::class_<SwigOptions>(m, "SwigOptions")
      .def(py::init<>())
      .def_readwrite("lebedev_points", &SwigOptions::lebedev_points)
      .def_readwrite("reciprocal_cg", &SwigOptions::reciprocal_cg)
      .def_readwrite("reference_sphere", &SwigOptions::reference_sphere);
  py::class_<ContinuumIterationOptions>(m, "ContinuumIterationOptions")
      .def(py::init<>())
      .def_readwrite("max_iterations", &ContinuumIterationOptions::max_iterations)
      .def_readwrite("restart", &ContinuumIterationOptions::restart)
      .def_readwrite("relative_tolerance", &ContinuumIterationOptions::relative_tolerance);
  py::class_<RismIterationOptions>(m, "RismIterationOptions")
      .def(py::init<>())
      .def_readwrite("acceleration", &RismIterationOptions::acceleration)
      .def_readwrite("hessian_seed", &RismIterationOptions::hessian_seed)
      .def_readwrite("stationary_energy", &RismIterationOptions::stationary_energy)
      .def_readwrite("history", &RismIterationOptions::history)
      .def_readwrite("warmup", &RismIterationOptions::warmup)
      .def_readwrite("regularization", &RismIterationOptions::regularization)
      .def_readwrite("coefficient_limit", &RismIterationOptions::coefficient_limit)
      .def_readwrite("restart_factor", &RismIterationOptions::restart_factor);

  py::class_<SolvationRequest>(m, "SolvationRequest")
      .def(py::init<>())
      .def("__copy__", [](const SolvationRequest& q) { return q; })
      .def(py::init([](const Molecule& molecule, const SolventParameters& solvent,
                       ModelKind model, DerivativeLevel derivatives) {
        SolvationRequest request;
        request.molecule = molecule;
        request.solvent = solvent;
        request.model = model;
        request.derivatives = derivatives;
        return request;
      }), py::arg("molecule"), py::arg("solvent"),
           py::arg("model") = ModelKind::IEFPCM,
           py::arg("derivatives") = DerivativeLevel::Energy)
      .def_readwrite("molecule", &SolvationRequest::molecule)
      .def_readwrite("solvent", &SolvationRequest::solvent)
      .def_readwrite("model", &SolvationRequest::model)
      .def_readwrite("derivatives", &SolvationRequest::derivatives)
      .def_readwrite("surface_points_per_atom", &SolvationRequest::surface_points_per_atom)
      .def_readwrite("grid_spacing", &SolvationRequest::grid_spacing)
      .def_readwrite("grid_points", &SolvationRequest::grid_points)
      .def_readwrite("max_iterations", &SolvationRequest::max_iterations)
      .def_readwrite("convergence_threshold", &SolvationRequest::convergence_threshold)
      .def_readwrite("rism_closure", &SolvationRequest::rism_closure)
      .def_readwrite("rism_mixing", &SolvationRequest::rism_mixing)
      .def_readwrite("rism_bulk_density", &SolvationRequest::rism_bulk_density)
      .def_readwrite("rism_correlation_length", &SolvationRequest::rism_correlation_length)
      .def_readwrite("rism_reference_electrostatic_scale", &SolvationRequest::rism_reference_electrostatic_scale)
      .def_readwrite("parallel", &SolvationRequest::parallel)
      .def_readwrite("electron_density", &SolvationRequest::electron_density)
      .def_readwrite("use_density_cavity", &SolvationRequest::use_density_cavity)
      .def_readwrite("cavity_density_threshold", &SolvationRequest::cavity_density_threshold)
      .def_readwrite("cavity_density_width", &SolvationRequest::cavity_density_width)
      .def_readwrite("use_density_isosurface", &SolvationRequest::use_density_isosurface)
      .def_readwrite("density_isosurface_samples", &SolvationRequest::density_isosurface_samples)
      .def_readwrite("electrostatic_sources", &SolvationRequest::electrostatic_sources)
      .def_readwrite("continuum_solver", &SolvationRequest::continuum_solver)
      .def_readwrite("continuum_iteration", &SolvationRequest::continuum_iteration)
      .def_readwrite("continuum_cavity", &SolvationRequest::continuum_cavity)
      .def_readwrite("swig", &SolvationRequest::swig)
      .def_readwrite("rism_equation", &SolvationRequest::rism_equation)
      .def_readwrite("rism_minimum_distance", &SolvationRequest::rism_minimum_distance)
      .def_readwrite("smd_radii_mode", &SolvationRequest::smd_radii_mode)
      .def_readwrite("reaction_potential_points", &SolvationRequest::reaction_potential_points)
      .def_readwrite("rism_iteration", &SolvationRequest::rism_iteration)
      .def_readwrite("rism_long_range_treatment", &SolvationRequest::rism_long_range_treatment)
      .def_readwrite("rism_charge_smearing", &SolvationRequest::rism_charge_smearing)
      .def_readwrite("rism_apply_xvv_k0_correction", &SolvationRequest::rism_apply_xvv_k0_correction)
      .def_readwrite("rism_grid_center", &SolvationRequest::rism_grid_center);

  py::class_<ContinuumTimings>(m, "ContinuumTimings")
      .def_readonly("operator_compute_seconds", &ContinuumTimings::operator_compute_seconds)
      .def_readonly("gather_prepare_seconds", &ContinuumTimings::gather_prepare_seconds)
      .def_readonly("gather_mpi_seconds", &ContinuumTimings::gather_mpi_seconds)
      .def_readonly("gather_complete_seconds", &ContinuumTimings::gather_complete_seconds)
      .def_readonly("status_mpi_seconds", &ContinuumTimings::status_mpi_seconds)
      .def_readonly("reduction_mpi_seconds", &ContinuumTimings::reduction_mpi_seconds)
      .def_readonly("broadcast_mpi_seconds", &ContinuumTimings::broadcast_mpi_seconds)
      .def_readonly("operator_applications", &ContinuumTimings::operator_applications)
      .def_readonly("vector_gathers", &ContinuumTimings::vector_gathers)
      .def_readonly("enabled", &ContinuumTimings::enabled);
  py::class_<SmdCdsExecution>(m, "SmdCdsExecution")
      .def_readonly("recorded", &SmdCdsExecution::recorded)
      .def_readonly("execution_space", &SmdCdsExecution::execution_space)
      .def_readonly("host_thread_capacity", &SmdCdsExecution::host_thread_capacity)
      .def_readonly("owner_begin", &SmdCdsExecution::owner_begin)
      .def_readonly("owner_count", &SmdCdsExecution::owner_count)
      .def_readonly("owner_jobs", &SmdCdsExecution::owner_jobs)
      .def_readonly("estimated_work", &SmdCdsExecution::estimated_work)
      .def_readonly("minimum_job_estimated_work", &SmdCdsExecution::minimum_job_estimated_work)
      .def_readonly("maximum_job_estimated_work", &SmdCdsExecution::maximum_job_estimated_work)
      .def_readonly("partition", &SmdCdsExecution::partition)
      .def_readonly("rank_weight", &SmdCdsExecution::rank_weight)
      .def_readonly("partition_owner_costs", &SmdCdsExecution::partition_owner_costs);
  py::class_<SolvationResult>(m, "SolvationResult")
      .def_readonly("energy", &SolvationResult::energy)
      .def_readonly("gradient", &SolvationResult::gradient)
      .def_readonly("hessian", &SolvationResult::hessian)
      .def_readonly("hessian_source", &SolvationResult::hessian_source)
      .def_readonly("solvent_density", &SolvationResult::solvent_density)
      .def_readonly("iterations", &SolvationResult::iterations)
      .def_readonly("residual", &SolvationResult::residual)
      .def_readonly("converged", &SolvationResult::converged)
      .def_readonly("global_grid_points", &SolvationResult::global_grid_points)
      .def_readonly("grid_z_begin", &SolvationResult::grid_z_begin)
      .def_readonly("grid_z_extent", &SolvationResult::grid_z_extent)
      .def_readonly("distributed", &SolvationResult::distributed)
      .def_readonly("density_site_count", &SolvationResult::density_site_count)
      .def_readonly("rism_direct_correlation", &SolvationResult::rism_direct_correlation)
      .def_readonly("rism_total_correlation", &SolvationResult::rism_total_correlation)
      .def_readonly("reaction_potential", &SolvationResult::reaction_potential)
      .def_readonly("rism_acceleration_steps", &SolvationResult::rism_acceleration_steps)
      .def_readonly("rism_history_restarts", &SolvationResult::rism_history_restarts)
      .def_readonly("rism_hessian_plus_iterations", &SolvationResult::rism_hessian_plus_iterations)
      .def_readonly("rism_hessian_minus_iterations", &SolvationResult::rism_hessian_minus_iterations)
      .def_readonly("rism_hessian_projected_starts", &SolvationResult::rism_hessian_projected_starts)
      .def_readonly("rism_hessian_max_residual", &SolvationResult::rism_hessian_max_residual)
      .def_readonly("grid_center", &SolvationResult::grid_center)
      .def_readonly("rism_long_range_path", &SolvationResult::rism_long_range_path)
      .def_readonly("rism_response_spectrum_bytes", &SolvationResult::rism_response_spectrum_bytes)
      .def_readonly("continuum_timings", &SolvationResult::continuum_timings)
      .def_readonly("smd_cds_execution", &SolvationResult::smd_cds_execution);

  py::class_<ParallelCapabilities>(m, "ParallelCapabilities")
      .def_readonly("kokkos_compiled", &ParallelCapabilities::kokkos_compiled)
      .def_readonly("kokkos_initialized", &ParallelCapabilities::kokkos_initialized)
      .def_readonly("kokkos_kernels_compiled", &ParallelCapabilities::kokkos_kernels_compiled)
      .def_readonly("kokkos_fft_compiled", &ParallelCapabilities::kokkos_fft_compiled)
      .def_readonly("distributed_fft_compiled", &ParallelCapabilities::distributed_fft_compiled)
      .def_readonly("mpi_compiled", &ParallelCapabilities::mpi_compiled)
      .def_readonly("mpi_initialized", &ParallelCapabilities::mpi_initialized)
      .def_readonly("execution_space", &ParallelCapabilities::execution_space)
      .def_readonly("host_execution_space", &ParallelCapabilities::host_execution_space)
      .def_readonly("memory_space", &ParallelCapabilities::memory_space)
      .def_readonly("host_thread_count", &ParallelCapabilities::host_thread_count)
      .def_readonly("device_count", &ParallelCapabilities::device_count)
      .def_readonly("device_id", &ParallelCapabilities::device_id)
      .def_readonly("mpi_rank", &ParallelCapabilities::mpi_rank)
      .def_readonly("mpi_world_size", &ParallelCapabilities::mpi_world_size)
      .def_readonly("mpi_local_rank", &ParallelCapabilities::mpi_local_rank);

  py::class_<ImplicitSolvationModel, std::unique_ptr<ImplicitSolvationModel>>(m,
                                                                                "ImplicitSolvationModel")
      .def("name", &ImplicitSolvationModel::name)
      .def("compute", [](const ImplicitSolvationModel& model,
                          const SolvationRequest& request) {
        py::gil_scoped_release release;
        return model.compute(request);
      });

  m.def("evaluate", &SolventKernals::evaluate, py::arg("request"),
        py::call_guard<py::gil_scoped_release>(),
        "Evaluate one complete local request using the host's initialized Kokkos runtime.");
  py::class_<OzFieldResult>(m, "OzFieldResult")
      .def_readonly("energy", &OzFieldResult::energy)
      .def_readonly("direct_moment", &OzFieldResult::direct_moment)
      .def_readonly("cubic_volume", &OzFieldResult::cubic_volume)
      .def_readonly("residual", &OzFieldResult::residual)
      .def_readonly("iterations", &OzFieldResult::iterations)
      .def_readonly("adjoint_iterations", &OzFieldResult::adjoint_iterations)
      .def_readonly("adjoint_residual", &OzFieldResult::adjoint_residual)
      .def_property_readonly("moment_gradient", [](const OzFieldResult& field) {
        return py::array_t<double>(field.moment_gradient.size(), field.moment_gradient.data());
      })
      .def_property_readonly("charge", [](const OzFieldResult& field) {
        return py::array_t<double>(field.charge.size(), field.charge.data());
      });
  auto bind_field = [&](const char *name, auto solve) {
    m.def(name, [solve](const SolvationRequest& q,
                           py::array_t<double, py::array::c_style | py::array::forcecast> v,
                           const OzFieldResult* previous, bool periodic,
                           const std::vector<std::size_t> &wca_sites, bool differentiate_moment) {
        if (v.ndim() != 1) throw py::value_error("Expected a flat x-fastest field");
        std::vector<double> phi(v.data(), v.data() + v.size());
        py::gil_scoped_release release;
        return solve(q, phi, previous, periodic, wca_sites, differentiate_moment);
      }, py::arg("request"), py::arg("potential"), py::arg("previous") = nullptr, py::arg("periodic") = false,
      py::arg("wca_sites") = std::vector<std::size_t>{},
      py::arg("differentiate_moment") = false,
      "External field in eV/e; charge in e, optional direct moment gradient in e/eV.");
  };
  bind_field("oz_kh_field", &oz_kh_field);
  bind_field("oz_pse2_field", &oz_pse2_field);
  py::class_<OzInsertionReference>(m, "OzInsertionReference",
      "Split pressure at zero solute charge; reuse at fixed geometry and LJ contacts.")
      .def(py::init<const AmberXvvData &, double, double>(), py::arg("bulk"),
           py::arg("uncharged_moment"), py::arg("uncharged_cubic_volume"))
      .def_static("tagged", &OzInsertionReference::tagged, py::arg("bulk"),
                  py::arg("uncharged_moment"), py::arg("uncharged_cubic_volume"),
                  py::arg("tagged_moment"), py::arg("tagged_uncharged_cubic_volume"),
                  "Scale excess site volume using a full-LJ tag moment and a matched neutral tag volume.")
      .def_property_readonly("moment_slope", &OzInsertionReference::moment_slope)
      .def_property_readonly("molecular_work", &OzInsertionReference::molecular_work)
      .def_property_readonly("site_work", &OzInsertionReference::site_work)
      .def("evaluate", &OzInsertionReference::evaluate, py::arg("energy"),
           py::arg("direct_moment"), "Charged KH energy in eV and dimensionless moment; returns eV.");
  py::class_<OzPeriodicWork>(m, "OzPeriodicWork")
      .def_readonly("energy", &OzPeriodicWork::energy)
      .def_readonly("direct_moment", &OzPeriodicWork::direct_moment)
      .def_readonly("cubic_volume", &OzPeriodicWork::cubic_volume)
      .def_readonly("entropy_volume", &OzPeriodicWork::entropy_volume)
      .def_readonly("iterations", &OzPeriodicWork::iterations)
      .def_readonly("residual", &OzPeriodicWork::residual);
  py::class_<OzPackingCycle>(m, "OzPackingCycle")
      .def_readonly("uncharged", &OzPackingCycle::uncharged)
      .def_readonly("packing", &OzPackingCycle::packing)
      .def_readonly("charged", &OzPackingCycle::charged)
      .def("reference", &OzPackingCycle::reference, py::arg("bulk"),
           py::arg("tagged_moment"), py::arg("tagged_entropy_volume"))
      .def("evaluate", &OzPackingCycle::evaluate, py::arg("bulk"),
           py::arg("tagged_moment"), py::arg("tagged_entropy_volume"),
           "PSE-2 packing plus KH charging, including LJ tail once (eV).");
  m.def("oz_periodic_work", &oz_periodic_work, py::arg("request"),
        py::arg("wca_sites") = std::vector<std::size_t>{},
        py::arg("shift") = .25,
        py::arg("fp32_history") = true,
        py::call_guard<py::gil_scoped_release>(),
        "Direct KH scalar moments including LJ tail, no grid export.");
#ifndef LIBSOLVENT_CUDA_RISM_ONLY
  m.def("_oz_response_fields", [](const SolvationRequest &q, const AmberXvvData &bulk,
                                    const std::vector<std::size_t> &wca_sites,
                                    bool cycle, double shift, bool compact) {
    libsolvent::detail::OzResponseFields out;
    {
      py::gil_scoped_release release;
      out = libsolvent::detail::oz_response_fields(q, bulk, wca_sites, cycle, shift, compact);
    }
    auto array = [](const std::vector<double> &v) {
      return py::array_t<double>(v.size(), v.data());
    };
    return py::make_tuple(out.cycle, array(out.charged), array(out.uncharged),
                          array(out.packing), array(out.resolvent));
  });
#endif
  m.def("oz_solvation_energy", &oz_solvation_energy, py::arg("request"),
        py::arg("bulk"), py::arg("tagged_moment"), py::arg("tagged_entropy_volume"),
        py::arg("wca_sites") = std::vector<std::size_t>{},
        py::call_guard<py::gil_scoped_release>(),
        "Neutral guest energy (eV): shifted PSE-2 packing and KH charging with solvent tags.");
  m.def("oz_packing_cycle", &oz_packing_cycle, py::arg("request"),
        py::arg("wca_sites") = std::vector<std::size_t>{},
        py::arg("shift") = .25,
        py::arg("fp32_history") = true,
        py::call_guard<py::gil_scoped_release>(),
        "Neutral solute. Reuse one workspace for PSE-2 packing and KH charging.");
  py::class_<OzPressureResult>(m, "OzPressureResult")
      .def_readonly("excess_pressure", &OzPressureResult::excess_pressure)
      .def_readonly("partial_volume", &OzPressureResult::partial_volume)
      .def_readonly("excess_volume", &OzPressureResult::excess_volume)
      .def_readonly("pcplus", &OzPressureResult::pcplus)
      .def_readonly("insertion_pcplus", &OzPressureResult::insertion_pcplus);
  m.def("oz_pair_fields", [](const SolvationRequest& q,
                           py::array_t<double, py::array::c_style | py::array::forcecast> v,
                           const std::vector<std::size_t> &wca_sites) {
        if (v.ndim() != 1) throw py::value_error("Expected a flat x-fastest field");
        std::vector<double> phi(v.data(), v.data() + v.size());
        py::gil_scoped_release release;
        return oz_pair_fields(q, phi, wca_sites);
      }, py::arg("request"), py::arg("potential"),
      py::arg("wca_sites") = std::vector<std::size_t>{},
      "Periodic KH monomer correlations from a neutral external potential with ghost planes.");
  m.def("oz_pair_indirect", [](const AmberXvvData &bulk, const SolvationResult &a,
                               const SolvationResult &b, double dx) {
    std::vector<double> gamma;
    {
      py::gil_scoped_release release;
      gamma = oz_pair_indirect(bulk, a, b, dx);
    }
    const auto n = static_cast<py::ssize_t>(a.global_grid_points);
    return py::array_t<double>({n,n,n}, gamma.data());
  }, py::arg("bulk"), py::arg("a"), py::arg("b"), py::arg("grid_spacing"),
     "Dimensionless periodic gamma[z,y,x] for translations of B relative to A.");
  m.def("oz_pair_kh", py::vectorize(&oz_pair_kh), py::arg("temperature"),
        py::arg("gamma"), py::arg("bare_energy"),
        "Vacuum-referenced KH solvent pair work in eV; bare energy in eV.");
  py::class_<OzFragmentResult>(m, "OzFragmentResult")
      .def_readonly("energy", &OzFragmentResult::energy)
      .def_readonly("global_energy", &OzFragmentResult::global_energy)
      .def_readonly("raw_energy", &OzFragmentResult::raw_energy)
      .def_readonly("cubic_volume", &OzFragmentResult::cubic_volume)
      .def_readonly("moments", &OzFragmentResult::moments);
  m.def("oz_fragment_insertion", &oz_fragment_insertion, py::arg("bulk"),
        py::arg("request"), py::arg("result"), py::arg("fragments"),
        py::arg("wca_sites") = std::vector<std::size_t>{},
        py::call_guard<py::gil_scoped_release>(),
        "Neutral molecular labels per atom, zero-based. Includes the LJ tail; eV.");
  m.def("oz_field_fragment_insertion", &oz_field_fragment_insertion, py::arg("bulk"),
        py::arg("request"), py::arg("result"), py::arg("fragments"),
        py::arg("wca_sites") = std::vector<std::size_t>{},
        py::call_guard<py::gil_scoped_release>(),
        "External periodic field, neutral fragment limits. Includes LJ tail; eV.");
  m.def("oz_cubic_volume", &oz_cubic_volume, py::arg("bulk"), py::arg("result"),
        py::arg("grid_spacing"), py::call_guard<py::gil_scoped_release>(),
        "Signed cubic depletion volume (angstrom^3) for full KH fields.");
  m.def("oz_collective_insertion", &oz_collective_insertion, py::arg("bulk"),
        py::arg("energy"), py::arg("direct_moment"), py::arg("cubic_volume"),
        "Split pressure work (eV) for a single compact neutral solute; energy only.");
  m.def("oz_pressure", &oz_pressure, py::arg("bulk"), py::arg("energy"),
        py::arg("direct_moment"),
        "Pure neutral XVV, raw energy (eV), dimensionless direct moment; "
        "return conventional and zero-coupling-referenced PC+ energies (eV).");
  py::class_<OzTwoGridEstimate>(m, "OzTwoGridEstimate")
      .def_readonly("energy", &OzTwoGridEstimate::energy)
      .def_readonly("direct_moment", &OzTwoGridEstimate::direct_moment)
      .def_readonly("cubic_volume", &OzTwoGridEstimate::cubic_volume)
      .def_readonly("coarse_iterations", &OzTwoGridEstimate::coarse_iterations)
      .def_readonly("correction_iterations", &OzTwoGridEstimate::correction_iterations)
      .def_readonly("coarse_residual", &OzTwoGridEstimate::coarse_residual)
      .def_readonly("fine_residual", &OzTwoGridEstimate::fine_residual);
  py::class_<OzTailCorrection>(m, "OzTailCorrection")
      .def_readonly("energy", &OzTailCorrection::energy)
      .def_readonly("direct_moment", &OzTailCorrection::direct_moment);
  m.def("oz_lj_tail", &oz_lj_tail, py::arg("request"),
        py::arg("wca_sites") = std::vector<std::size_t>{},
        "First-order exterior LJ contributions to energy and direct moment.");
  m.def("oz_wca_cavity", &oz_wca_cavity, py::arg("request"),
        py::call_guard<py::gil_scoped_release>(),
        "Solve KH with repulsive WCA pairs only, ignoring atomic charges.");
  m.def("oz_periodic_pse2", &oz_periodic_pse2, py::arg("request"),
        py::arg("wca_sites") = std::vector<std::size_t>{},
        py::arg("seed") = std::vector<double>{},
        py::call_guard<py::gil_scoped_release>(),
        "Use a periodic KH energy request for a direct PSE-2 solve at fixed XVV.");
  m.def("oz_periodic_kh", &oz_periodic_kh, py::arg("request"),
        py::arg("wca_sites") = std::vector<std::size_t>{},
        py::call_guard<py::gil_scoped_release>(),
        "Solve neutral KH with a periodic, zero-mean Coulomb field (energy only).");
  using FlatField = py::array_t<double, py::array::c_style | py::array::forcecast>;
  m.def("oz_field_two_grid_energy", [](const SolvationRequest& q,
          FlatField coarse, FlatField fine, std::size_t steps,
          const std::vector<std::size_t>& wca_sites) {
        if (coarse.ndim() != 1 || fine.ndim() != 1)
          throw py::value_error("Expected two flat fields with periodic ghost samples");
        std::vector<double> lo(coarse.data(), coarse.data() + coarse.size());
        std::vector<double> hi(fine.data(), fine.data() + fine.size());
        py::gil_scoped_release release;
        return oz_field_two_grid_energy(q, lo, hi, steps, wca_sites);
      }, py::arg("coarse"), py::arg("coarse_potential"), py::arg("fine_potential"),
      py::arg("correction_steps"), py::arg("wca_sites") = std::vector<std::size_t>{},
      "Periodic two-grid KH estimate from complete coarse and fine fields (eV/e).");
  m.def("oz_periodic_two_grid_energy", &oz_periodic_two_grid_energy, py::arg("coarse"),
        py::arg("correction_steps"), py::arg("wca_sites") = std::vector<std::size_t>{}, py::call_guard<py::gil_scoped_release>(),
        "Estimate stationary KH energy on a twice finer grid with periodic electrostatics.");
  m.def("oz_two_grid_energy", &oz_two_grid_energy, py::arg("coarse"),
        py::arg("correction_steps"), py::call_guard<py::gil_scoped_release>(),
        "Estimate stationary KH energy on a twice finer grid, not converged fields.");
  m.def("evaluate_cpu", &SolventKernals::evaluate_cpu, py::arg("request"),
        py::call_guard<py::gil_scoped_release>(),
        "Run a complete request on the serial CPU path; no runtime setup required.");
  m.def("solve", [](const SolvationRequest& request) {
    py::gil_scoped_release release;
    return solve(request);
  }, py::arg("request"), "Solve a request and return energy/derivatives in eV and Angstrom units.");
  m.def("make_model", &make_model, py::arg("kind"));
  m.def("solvent_parameters", &solvent_parameters, py::arg("name"));
  m.def("rism_solvent_parameters", &rism_solvent_parameters, py::arg("name"));
  m.def("available_rism_solvents", &available_rism_solvents);
  m.def("available_solvents", &available_solvents);
  m.def("load_amber_xvv", &load_amber_xvv, py::arg("path"));
  m.def("apply_amber_xvv", &apply_amber_xvv, py::arg("solvent"),
        py::arg("data"));
  m.def("smd_database_source_sha256", &smd_database_source_sha256);
  m.def("smd_database_record_count", &smd_database_record_count);
  m.def("initialize_parallel", py::overload_cast<>(&initialize_parallel));
  m.def("initialize_parallel_with_options",
        py::overload_cast<const ParallelOptions&>(&initialize_parallel),
        py::arg("options"));
  m.def("finalize_parallel", &finalize_parallel);
  m.def("validate_parallel_backend", &validate_parallel_backend, py::arg("options"));
  m.def("parallel_capabilities", &parallel_capabilities);
  m.def("kokkos_runtime_initialized", &kokkos_runtime_initialized);
  m.def("mpi_runtime_initialized", &mpi_runtime_initialized);
  m.def("use_kokkos", &use_kokkos, py::arg("options"));
  m.def("use_device_direct_mpi", &use_device_direct_mpi, py::arg("options"));
  m.def("accelerator_from_string", &accelerator_from_string, py::arg("value"));
  bind_hessian_work(m);
  bind_surface_cpcm(m);
  bind_dielectric(m);
}
