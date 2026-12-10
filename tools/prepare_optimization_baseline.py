#!/usr/bin/env python3
"""Export the 0.2.0 solvers with the candidate's Kokkos dependency setup."""
import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BASE = "8528a21"

# Compatibility only: the scalar used by MDRangePolicy::point_type changed
# between Kokkos 5.2 and 5.3. Neither the bounds nor tile sizes change.
BOUND_HELPER = """// Kokkos 5.3 uses the policy's index type for MDRange bounds; earlier
// versions used a signed array even for size_t policies.
inline auto rism_bound(std::size_t value) {
  using Policy = Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::size_t>>;
  return static_cast<Policy::point_type::value_type>(value);
}

"""
OLD_COMMENT = """      // Kokkos' MDRangePolicy stores bounds in its signed index type.  The
      // slab offsets are size_t because they index the local view, so cast
      // them explicitly here instead of relying on a narrowing conversion in
      // the initializer list (which is rejected by Clang on macOS).
"""


def section(source, first, last):
    if source.count(first) != 1 or source.count(last) != 1:
        raise ValueError("cannot identify the Kokkos dependency section in CMakeLists.txt")
    start = source.index(first)
    stop = source.index(last, start) + len(last)
    return source[start:stop]


def compatibility(lib):
    cmake = lib / "CMakeLists.txt"
    released = cmake.read_text()
    old = section(released, "if(NOT TARGET Kokkos::kokkos)",
                  'OPTIONS "KokkosFFT_ENABLE_TESTS OFF;KokkosFFT_ENABLE_EXAMPLES OFF")\nendif()')
    updated = section((ROOT / "CMakeLists.txt").read_text(),
                      "function(_solventkernals_record_dependency package)",
                      "_solventkernals_record_dependency(KokkosFFT)\nendif()")
    cmake.write_text(released.replace(old, updated))
    shutil.copyfile(ROOT / "cmake/cpm-package-lock.cmake", lib / "cmake/cpm-package-lock.cmake")

    header = lib / "src/rism_kokkos_policy.hpp"
    header.write_text(header.read_text().replace("// tile_size is", BOUND_HELPER + "// tile_size is", 1))
    # These are all and only MDRange initializer-list casts in these released files.
    for name, count in (("rism.cpp", 28), ("rism_mpi_kokkos.cpp", 13),
                        ("rism_mpi_kokkos_fft.cpp", 21)):
        path = lib / "src" / name
        text = path.read_text()
        if text.count("static_cast<long long>(") != count:
            raise ValueError(f"unexpected cast sites in {name}")
        path.write_text(text.replace("static_cast<long long>(", "detail::rism_bound(")
                        .replace(OLD_COMMENT, ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Requires Git history containing commit 8528a21 and tar. The destination retains "
        "the original libsolvent/ layout. Configure it with the same compiler, build type "
        "and Kokkos backend flags as your candidate. No candidate physics sources are copied."))
    parser.add_argument("destination", type=Path, help="a new or empty output directory")
    args = parser.parse_args()
    target = args.destination.expanduser().absolute()
    if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
        parser.error("destination must be a new or empty directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as scratch:
        stage = Path(scratch) / "source"
        stage.mkdir()
        archive = Path(scratch) / "release.tar"
        subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar",
                        "-o", str(archive), BASE], check=True)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(stage)], check=True)
        compatibility(stage / "libsolvent")
        stage.rename(target)
    print(f"Baseline {BASE} (same Kokkos dependencies): {target}")


if __name__ == "__main__":
    main()
