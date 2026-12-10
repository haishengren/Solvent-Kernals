#include <SolventKernals/HessianWork.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <span>

namespace py = pybind11;
namespace sk = SolventKernals;

void bind_hessian_work(py::module_& m) {
  py::class_<sk::HessianColumn>(m, "HessianColumn", py::buffer_protocol())
      .def_readonly("index", &sk::HessianColumn::index)
      .def_readonly("values", &sk::HessianColumn::values,
                    "Column values as a list; memoryview(column) gives a zero-copy read-only view.")
      .def_buffer([](const sk::HessianColumn& c) {
        return py::buffer_info(c.values.data(), static_cast<py::ssize_t>(c.values.size()), true);
      });

  py::class_<sk::HessianPlan>(m, "HessianPlan")
      .def(py::init<libsolvent::SolvationRequest, double>(), py::arg("request"),
           py::arg("displacement") = 2e-4,
           "Snapshot one physical request. Displacement is in angstrom.")
      .def("__len__", &sk::HessianPlan::size)
      .def("evaluate_column", &sk::HessianPlan::evaluate_column, py::arg("index"),
           py::call_guard<py::gil_scoped_release>());

  py::class_<sk::HessianAssembly>(m, "HessianAssembly")
      .def(py::init<const sk::HessianPlan&>(), py::arg("plan"))
      .def("add", [](sk::HessianAssembly& a, const sk::HessianColumn& c) {
        a.add(c.index, c.values);
      }, py::arg("column"))
      .def("add", [](sk::HessianAssembly& a, std::size_t index, py::buffer values) {
        auto b = values.request();
        if (b.ndim != 1 || !b.item_type_is_equivalent_to<double>() ||
            b.strides[0] != static_cast<py::ssize_t>(sizeof(double)) ||
            reinterpret_cast<std::uintptr_t>(b.ptr) % alignof(double) != 0)
          throw py::value_error("expected a contiguous, aligned 1D buffer of native float64 values");
        a.add(index, std::span(static_cast<const double*>(b.ptr), static_cast<std::size_t>(b.size)));
      }, py::arg("index"), py::arg("values"))
      .def("add", [](sk::HessianAssembly& a, std::size_t index, const std::vector<double>& values) {
        a.add(index, values);
      }, py::arg("index"), py::arg("values"))
      .def("finish", &sk::HessianAssembly::finish,
           "Return the symmetric Cartesian Hessian in row-major order (eV/angstrom^2).");
}
