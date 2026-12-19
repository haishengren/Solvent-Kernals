#pragma once
#include <cstddef>
#include <functional>
#include <vector>
namespace SolventKernals::research {
struct DielectricWork {
  double kcal_mol, relative_boundary_residual;
};
// One neutral frozen electrostatic source, one fixed molecular cavity. At query
// time neither an electronic calculation nor the original surface is needed.
class DielectricSweep {
public:
  using Vector=std::vector<double>;
  using BoundaryAction=std::function<Vector(const Vector&)>;
  // H is a row-major upper Hessenberg Arnoldi projection of D A/(2 pi).
  // z includes the energy conversion and 1/2, h_tail is the final subdiagonal.
  DielectricSweep(Vector H, Vector z_kcal_mol, double h_tail, double conductor_kcal_mol);
  // V in kcal/mol per e; q_inf is the neutral constrained conductor charge in e.
  // The host may apply the dimensionless boundary operator on its chosen device.
  static DielectricSweep prepare(const Vector& V, const Vector& q_inf,
                                 const BoundaryAction& apply_DA_over_2pi,
                                 std::size_t max_order=32);
  DielectricWork evaluate(double relative_permittivity) const;
  std::size_t order() const noexcept { return z_.size(); }
private:
  DielectricWork shifted(double f) const;
  Vector h_,z_; double tail_,conductor_;
};
}
