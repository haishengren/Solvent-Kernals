#include "SolventKernals/SurfaceCpcm.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
namespace py = pybind11;
void bind_surface_cpcm(py::module_& m) {
  using namespace SolventKernals;
  py::class_<SurfaceCpcmResponse>(m,"SurfaceCpcmResponse")
    .def_readonly("charges_e",&SurfaceCpcmResponse::charges_e)
    .def_readonly("polarization_eV",&SurfaceCpcmResponse::polarization_eV)
    .def_readonly("relative_residual",&SurfaceCpcmResponse::relative_residual)
    .def_readonly("iterations",&SurfaceCpcmResponse::iterations);
  py::class_<SurfaceCpcmPlan>(m,"SurfaceCpcmPlan")
    .def(py::init([](const std::vector<std::array<double,3>>& coords,
                     const std::vector<double>& widths,const std::vector<double>& exposures,
                     double dielectric,std::size_t history_size){
      std::vector<libsolvent::Vec3> points; points.reserve(coords.size());
      for (const auto& c:coords) points.push_back({c[0],c[1],c[2]});
      return SurfaceCpcmPlan(points,widths,exposures,dielectric,history_size);
    }),py::arg("centers_angstrom"),py::arg("exponents_per_angstrom"),py::arg("exposures"),
       py::arg("dielectric"),py::arg("history_size")=6)
    .def("apply",&SurfaceCpcmPlan::apply,py::arg("potential_eV_per_e"),py::arg("relative_tolerance")=1e-11);
}
