#pragma once
#include "types.hpp"
#include <memory>
#include <string>

namespace libsolvent {
class ImplicitSolvationModel {
public:
  virtual ~ImplicitSolvationModel() = default;
  virtual SolvationResult compute(const SolvationRequest&) const = 0;
  virtual std::string name() const = 0;
};
std::unique_ptr<ImplicitSolvationModel> make_model(ModelKind kind);
SolvationResult solve(const SolvationRequest& request);
}
