cmake_minimum_required(VERSION 3.24)
project(host_pcm LANGUAGES CXX)
find_package(SolventKernals CONFIG REQUIRED)
add_executable(host_pcm main.cpp)
# Keep a global Kokkos header from shadowing the selected installation.
set_property(TARGET host_pcm PROPERTY NO_SYSTEM_FROM_IMPORTED ON)
target_link_libraries(host_pcm PRIVATE SolventKernals::SolventKernals)
enable_testing()
add_test(NAME nuclear_pcm_reference COMMAND host_pcm)
