cmake_minimum_required(VERSION 3.24)
project(SurfaceCpcmTimingAdapter LANGUAGES CXX)

# Independent benchmark entry point when the host lacks the full pinned Kokkos stack.
# Use the library's actual CPU source, binding and Python SCF adapter.
get_filename_component(SK "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(CMAKE_CXX_STANDARD 20)
set(PYBIND11_FINDPYTHON ON)
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
include("${SK}/cmake/CPM.cmake")
CPMUsePackageLock("${SK}/cmake/cpm-package-lock.cmake")
CPMAddPackage(NAME pybind11 VERSION 2.13.6 FIND_PACKAGE_ARGUMENTS "2.13.6 EXACT CONFIG"
              GITHUB_REPOSITORY pybind/pybind11 GIT_TAG a2e59f0e7065404b44dfe92a28aca47ba1378dc4)
pybind11_add_module(libsolvent MODULE module.cpp "${SK}/src/surface_cpcm.cpp"
                    "${SK}/python/surface_cpcm_bindings.cpp")
target_include_directories(libsolvent PRIVATE "${SK}/include")
set(PYDIR "${CMAKE_CURRENT_BINARY_DIR}/python")
set_target_properties(libsolvent PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${PYDIR}")
file(MAKE_DIRECTORY "${PYDIR}/solventkernals")
configure_file("${SK}/python/solventkernals/pyscf_surface.py"
               "${PYDIR}/solventkernals/pyscf_surface.py" COPYONLY)
