#include <SolventKernals/DielectricSweep.hpp>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py=pybind11;
using namespace SolventKernals::research;
void bind_dielectric(py::module_& m){
  py::class_<DielectricWork>(m,"DielectricWork").def_readonly("kcal_mol",&DielectricWork::kcal_mol)
     .def_readonly("relative_boundary_residual",&DielectricWork::relative_boundary_residual);
  py::class_<DielectricSweep>(m,"DielectricSweep")
     .def(py::init<DielectricSweep::Vector,DielectricSweep::Vector,double,double>(),py::arg("row_major_h"),py::arg("z_kcal_mol"),py::arg("h_tail"),py::arg("conductor_kcal_mol"))
     .def_static("prepare",&DielectricSweep::prepare,py::arg("potential_kcal_mol_per_e"),py::arg("conductor_charge_e"),py::arg("apply_double_layer"),py::arg("max_order")=32)
     .def("evaluate",&DielectricSweep::evaluate,py::arg("relative_permittivity"))
     .def_property_readonly("order",&DielectricSweep::order);
}
