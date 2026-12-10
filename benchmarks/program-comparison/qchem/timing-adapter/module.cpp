// Single-kernel benchmark module. Not the installed SolventKernals Python library.
#include <pybind11/pybind11.h>
void bind_surface_cpcm(pybind11::module_&);
PYBIND11_MODULE(libsolvent, m) { bind_surface_cpcm(m); }
