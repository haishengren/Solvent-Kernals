#include "SolventKernals/SurfaceCpcm.hpp"
#include "SolventKernals/SurfaceLayers.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <numeric>
#include <array>
namespace py = pybind11;
namespace {
// Keep eight AO pairs per RHS live across a panel of probes. Reading and
// writing all N outputs on each probe can cost more than the saved casts.
// Panels preserve the FP64 accumulation order, including the last short row.
template<int N>
void transpose_product(const float* map, const double* x, double* y,
                       py::ssize_t rows, py::ssize_t pairs) {
  std::fill_n(y, N*pairs, 0.);
  const py::ssize_t panel = N == 1 ? rows : 64;
  for (py::ssize_t start = 0; start < rows; start += panel) {
    const auto end = std::min(rows, start + panel);
    py::ssize_t i = 0;
    if constexpr (N > 1) {
      for (; i + 8 <= pairs; i += 8) {
        double lane[N][8];
        for (int k = 0; k < N; ++k) std::copy_n(y+k*pairs+i, 8, lane[k]);
        for (auto p = start; p < end; ++p)
          for (int j = 0; j < 8; ++j) {
            const double value = map[p*pairs+i+j];
            for (int k = 0; k < N; ++k)
              lane[k][j] += x[k*rows+p] * value;
          }
        for (int k = 0; k < N; ++k) std::copy_n(lane[k], 8, y+k*pairs+i);
      }
    }
    for (auto p = start; p < end; ++p)
      for (auto j = i; j < pairs; ++j) {
        const double value = map[p*pairs+j];
        for (int k = 0; k < N; ++k)
          y[k*pairs+j] += x[k*rows+p] * value;
      }
  }
}
} // namespace

void bind_surface_cpcm(py::module_& m) {
  using namespace SolventKernals;
  using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
  // Fixed-geometry PySCF map on the CPU. A mixed NumPy matmul otherwise
  // materializes a full double copy, defeating the persistent cache budget.
  using Residual = py::array_t<float, py::array::c_style>;
  m.def("_pcm_ao_product", [](const Residual &map, const Array &rhs, bool transpose) {
    if (map.ndim() != 2 || rhs.ndim() != 2 ||
        rhs.shape(1) != map.shape(transpose ? 0 : 1))
      throw py::value_error("Inconsistent packed PCM dimensions");
    const auto rows = map.shape(0), pairs = map.shape(1);
    const auto batch = rhs.shape(0), width = transpose ? pairs : rows;
    py::array_t<double> result({batch, width});
    const float *a = map.data();
    const double *x = rhs.data();
    double *y = result.mutable_data();
    {
      py::gil_scoped_release release;
      // Contract multiple densities (or probe charges) per map read. The
      // promoted value lives in a register and is shared by all RHS lanes.
      auto contract = [&]<int N>() {
        if (transpose) {
          transpose_product<N>(a, x, y, rows, pairs);
        } else {
          for (py::ssize_t p = 0; p < rows; ++p) {
            const auto *v = a + p*pairs;
            double lane[N][8]{};
            py::ssize_t i = 0;
            for (; i + 8 <= pairs; i += 8)
              for (int j = 0; j < 8; ++j) {
                const double value = v[i+j];
                for (int k = 0; k < N; ++k)
                  lane[k][j] += x[k*pairs+i+j] * value;
              }
            for (; i < pairs; ++i) {
              const double value = v[i];
              for (int k = 0; k < N; ++k)
                lane[k][0] += x[k*pairs+i] * value;
            }
            for (int k = 0; k < N; ++k)
              y[k*rows+p] = std::accumulate(lane[k], lane[k]+8, 0.);
          }
        }
        x += N*(transpose ? rows : pairs);
        y += N*width;
      };
      py::ssize_t left = batch;
      for (; left >= 4; left -= 4) contract.operator()<4>();
      if (left >= 2) contract.operator()<2>();
      if (left % 2) contract.operator()<1>();
    }
    return result;
  }, py::arg("map").noconvert(), py::arg("rhs"), py::arg("transpose"));
  m.def("_swig_layers", [](const Array& coords, const Array& normals, const Array& widths,
                           const Array& exposure, const Array& radii) {
    const auto x = coords.unchecked<2>();
    const auto u = normals.unchecked<2>();
    const auto z = widths.unchecked<1>();
    const auto f = exposure.unchecked<1>();
    const auto r = radii.unchecked<1>();
    const auto n = x.shape(0);
    if (x.shape(1) != 3 || u.shape(0) != n || u.shape(1) != 3 ||
        z.shape(0) != n || f.shape(0) != n || r.shape(0) != n)
      throw py::value_error("Inconsistent SWIG surface dimensions");
    std::vector<libsolvent::SwigSurfacePoint> points(n);
    for (py::ssize_t i = 0; i < n; ++i) {
      auto& p = points[i];
      p.position = {x(i,0), x(i,1), x(i,2)};
      p.normal = {u(i,0), u(i,1), u(i,2)};
      p.gaussian_exponent = z(i);
      p.exposure = f(i);
      p.radius = r(i);
    }
    py::array_t<double> single({n,n}), layer({n,n});
    std::span<double> a(single.mutable_data(), single.size());
    std::span<double> b(layer.mutable_data(), layer.size());
    {
      py::gil_scoped_release release;
      surface_layers(points, a, b);
    }
    return py::make_tuple(layer, single);
  });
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
