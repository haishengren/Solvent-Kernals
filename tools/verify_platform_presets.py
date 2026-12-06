#!/usr/bin/env python3
"""Validate SolventKernals' execution-space CMake preset contract.

This check is intentionally compiler-free. It catches an accidentally dropped
inheritance or architecture/backend option before a cluster job spends time
configuring CPM dependencies with an incomplete preset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def named_presets(path: Path, key: str) -> dict[str, dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("CMakePresets.json must contain an object")
    entries = document.get(key, [])
    if not isinstance(entries, list):
        raise ValueError(f"{key} must be a list")
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError(f"every {key} entry must have a string name")
        name = entry["name"]
        if name in result:
            raise ValueError(f"duplicate {key} name: {name}")
        result[name] = entry
    return result


def configure_presets(path: Path) -> dict[str, dict[str, Any]]:
    return named_presets(path, "configurePresets")


def build_presets(path: Path) -> dict[str, dict[str, Any]]:
    return named_presets(path, "buildPresets")


def resolved_cache(
    name: str,
    presets: dict[str, dict[str, Any]],
    memo: dict[str, dict[str, Any]] | None = None,
    visiting: set[str] | None = None,
) -> dict[str, Any]:
    memo = {} if memo is None else memo
    visiting = set() if visiting is None else visiting
    if name in memo:
        return dict(memo[name])
    if name in visiting:
        raise ValueError(f"cyclic preset inheritance involving {name}")
    try:
        preset = presets[name]
    except KeyError as error:
        raise ValueError(f"preset {name!r} inherits an unknown preset") from error
    visiting.add(name)
    cache: dict[str, Any] = {}
    inherits = preset.get("inherits", [])
    if isinstance(inherits, str):
        inherits = [inherits]
    if not isinstance(inherits, list):
        raise ValueError(f"preset {name!r} has invalid inherits value")
    # CMake merges cacheVariables per key, with the first parent taking
    # priority when multiple parents specify the same variable.
    for parent in reversed(inherits):
        if not isinstance(parent, str):
            raise ValueError(f"preset {name!r} has a non-string parent")
        cache.update(resolved_cache(parent, presets, memo, visiting))
    own_cache = preset.get("cacheVariables", {})
    if not isinstance(own_cache, dict):
        raise ValueError(f"preset {name!r} has invalid cacheVariables")
    for key, value in own_cache.items():
        if isinstance(value, dict):
            if ("value" not in value or not isinstance(value["value"], (str, bool)) or
                    ("type" in value and not isinstance(value["type"], str))):
                raise ValueError(f"preset {name!r} has invalid typed cache variable {key!r}")
        elif value is not None and not isinstance(value, (str, bool)):
            raise ValueError(f"preset {name!r} has invalid cache variable {key!r}")
    cache.update(own_cache)
    visiting.remove(name)
    memo[name] = dict(cache)
    return cache


def cache_variable_value(value: Any) -> Any:
    """Unwrap CMake's optional typed cache-variable form."""
    return value.get("value") if isinstance(value, dict) else value


def cmake_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "on", "true", "yes", "y"}


def resolved_build_configure_name(name: str, presets: dict[str, dict[str, Any]],
                                  visiting: set[str] | None = None) -> str | None:
    """Resolve a build preset's inherited configurePreset with CMake priority."""
    visiting = set() if visiting is None else visiting
    if name in visiting:
        raise ValueError(f"cyclic build preset inheritance involving {name}")
    if name not in presets:
        raise ValueError(f"build preset {name!r} inherits an unknown preset")
    visiting.add(name)
    preset = presets[name]
    inherits = preset.get("inherits", [])
    if isinstance(inherits, str):
        inherits = [inherits]
    if not isinstance(inherits, list):
        raise ValueError(f"build preset {name!r} has invalid inherits")
    inherited_name = None
    # Visit every parent so malformed/cyclic lower priority parents are
    # diagnosed even when another parent already supplies configurePreset.
    for parent in inherits:
        if not isinstance(parent, str):
            raise ValueError(f"build preset {name!r} has a non-string parent")
        parent_name = resolved_build_configure_name(parent, presets, visiting)
        if inherited_name is None:
            inherited_name = parent_name
    visiting.remove(name)
    return preset.get("configurePreset", inherited_name)


REQUIRED = {
    "cpu": {
        "LIBSOLVENT_BUILD_EXAMPLES": "ON"
    },
    "kokkos-openmp": {
        "LIBSOLVENT_KOKKOS_ENABLE_OPENMP": "ON"
    },
    "kokkos-openmp-armv81": {
        "LIBSOLVENT_KOKKOS_ARCH": "ARMV81"
    },
    "kokkos-openmp-zen4": {
        "LIBSOLVENT_KOKKOS_ARCH": "ZEN4"
    },
    "cuda": {
        "LIBSOLVENT_KOKKOS_ENABLE_CUDA": "ON",
        "LIBSOLVENT_KOKKOS_FFT_ENABLE_CUFFT": "ON"
    },
    "cuda-ampere80": {
        "LIBSOLVENT_KOKKOS_ENABLE_CUDA": "ON",
        "LIBSOLVENT_KOKKOS_FFT_ENABLE_CUFFT": "ON",
        "LIBSOLVENT_KOKKOS_ARCH": "AMPERE80"
    },
    "cuda-hopper90": {
        "LIBSOLVENT_KOKKOS_ENABLE_CUDA": "ON",
        "LIBSOLVENT_KOKKOS_FFT_ENABLE_CUFFT": "ON",
        "LIBSOLVENT_KOKKOS_ARCH": "HOPPER90"
    },
    "cuda-hopper90-armv81": {
        "LIBSOLVENT_KOKKOS_ENABLE_CUDA": "ON",
        "LIBSOLVENT_KOKKOS_FFT_ENABLE_CUFFT": "ON",
        "LIBSOLVENT_KOKKOS_ARCH": "ARMV81;HOPPER90"
    },
    "hip-mi250": {
        "LIBSOLVENT_KOKKOS_ENABLE_HIP": "ON",
        "LIBSOLVENT_KOKKOS_FFT_ENABLE_ROCFFT": "ON",
        "LIBSOLVENT_KOKKOS_ARCH": "AMD_GFX90A"
    },
    "hip-mi300a": {
        "LIBSOLVENT_KOKKOS_ENABLE_HIP": "ON",
        "LIBSOLVENT_KOKKOS_FFT_ENABLE_ROCFFT": "ON",
        "LIBSOLVENT_KOKKOS_ARCH": "AMD_GFX942_APU"
    },
    "hip": {
        "LIBSOLVENT_KOKKOS_ENABLE_HIP": "ON",
        "LIBSOLVENT_KOKKOS_FFT_ENABLE_ROCFFT": "ON"
    },
    "sycl": {
        "LIBSOLVENT_KOKKOS_ENABLE_SYCL": "ON",
        "LIBSOLVENT_KOKKOS_FFT_ENABLE_ONEMKL": "ON"
    }
}


def verify(path: Path) -> list[str]:
    presets = configure_presets(path)
    builds = build_presets(path)
    failures: list[str] = []
    memo: dict[str, dict[str, Any]] = {}
    for name, expected in REQUIRED.items():
        if name not in presets:
            failures.append(f"missing configure preset: {name}")
            continue
        if presets[name].get("hidden", False):
            failures.append(f"required configure preset {name!r} is hidden")
        try:
            cache = resolved_cache(name, presets, memo)
        except ValueError as error:
            failures.append(str(error))
            continue
        for key, value in expected.items():
            actual = cache_variable_value(cache.get(key))
            expected_matches = (actual == value)
            if value in {"ON", "OFF"}:
                expected_matches = cmake_bool(actual) == (value == "ON")
            if not expected_matches:
                failures.append(
                    f"{name}: {key}={actual!r}, expected {value!r}"
                )
        if name not in builds:
            failures.append(f"missing build preset for configure preset: {name}")
        elif builds[name].get("hidden", False):
            failures.append(f"required build preset {name!r} is hidden")

    configured_by_build: set[str] = set()
    for name, preset in builds.items():
        try:
            configure_name = resolved_build_configure_name(name, builds)
        except ValueError as error:
            failures.append(str(error))
            continue
        if preset.get("hidden", False) and configure_name is None:
            continue
        if not isinstance(configure_name, str) or configure_name not in presets:
            failures.append(
                f"build preset {name!r} references unknown configure preset "
                f"{configure_name!r}"
            )
        elif not preset.get("hidden", False):
            if presets[configure_name].get("hidden", False):
                failures.append(
                    f"build preset {name!r} selects hidden configure preset {configure_name!r}"
                )
            configured_by_build.add(configure_name)
            if name in REQUIRED and configure_name != name:
                failures.append(
                    f"required build preset {name!r} selects {configure_name!r}, expected {name!r}"
                )
    # Every configure preset is intended to be directly buildable from the
    # root CMakePresets.json.  Checking the reverse relation catches a new
    # heterogeneous target that can be configured but has no reproducible
    # build entry.
    for name, preset in presets.items():
        if preset.get("hidden", False):
            continue
        if name not in configured_by_build:
            failures.append(f"configure preset {name!r} has no build preset")

    def enabled(cache: dict[str, Any], key: str) -> bool:
        return cmake_bool(cache_variable_value(cache.get(key, False)))

    # Kokkos has one DefaultExecutionSpace in this library.  Combining CUDA,
    # HIP and SYCL flags in one preset would leave the selected execution
    # space toolchain dependent, so reject that ambiguous configuration
    # before CPM spends time compiling the dependency graph.
    for name in presets:
        try:
            cache = resolved_cache(name, presets, memo)
        except ValueError as error:
            if str(error) not in failures:
                failures.append(str(error))
            continue
        accelerators = [
            key for key in (
                "LIBSOLVENT_KOKKOS_ENABLE_CUDA",
                "LIBSOLVENT_KOKKOS_ENABLE_HIP",
                "LIBSOLVENT_KOKKOS_ENABLE_SYCL",
            ) if enabled(cache, key)
        ]
        if len(accelerators) > 1:
            failures.append(
                f"{name}: accelerator backends are mutually exclusive, got "
                + ", ".join(accelerators)
            )
        fft_backend = {
            "LIBSOLVENT_KOKKOS_FFT_ENABLE_CUFFT": "LIBSOLVENT_KOKKOS_ENABLE_CUDA",
            "LIBSOLVENT_KOKKOS_FFT_ENABLE_ROCFFT": "LIBSOLVENT_KOKKOS_ENABLE_HIP",
            "LIBSOLVENT_KOKKOS_FFT_ENABLE_ONEMKL": "LIBSOLVENT_KOKKOS_ENABLE_SYCL",
        }
        for option, backend in fft_backend.items():
            if enabled(cache, option) and not enabled(cache, backend):
                failures.append(f"{name}: {option} requires {backend}=ON")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "presets",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "CMakePresets.json",
    )
    args = parser.parse_args()
    try:
        failures = verify(args.presets)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"ERROR: invalid preset file: {error}")
        return 1
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        return 1
    print(
        f"Platform presets verified: {len(REQUIRED)} required entries and "
        f"{len(build_presets(args.presets))} build presets in {args.presets}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
