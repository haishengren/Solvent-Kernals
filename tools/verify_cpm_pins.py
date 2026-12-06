#!/usr/bin/env python3
"""Verify immutable CPM git commits or SHA256-checked source archives."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


PACKAGE_RE = re.compile(
    r"(?m)^[ \t]*CPMAddPackage\(\s*NAME\s+(?P<name>[A-Za-z0-9_.+-]+)"
    r"(?P<body>.*?)(?=\n\s*CPMAddPackage\(|\Z)",
    re.DOTALL,
)
LOCK_PACKAGE_RE = re.compile(
    r"(?m)^[ \t]*CPMDeclarePackage\(\s*(?P<name>[A-Za-z0-9_.+-]+)"
    r"(?P<body>.*?)(?=\n\s*CPMDeclarePackage\(|\Z)",
    re.DOTALL,
)
TAG_RE = re.compile(r"\bGIT_TAG\s+(?P<tag>[^\s)]+)")
BRANCH_RE = re.compile(r"\bGIT_BRANCH\s+")
SHA_RE = re.compile(r"[0-9a-fA-F]{40}")
URL_HASH_RE = re.compile(r'\bURL_HASH\s+"?SHA256=([0-9a-fA-F]{64})"?')
URL_RE = re.compile(r'\bURL\s+"?([^\s"\)]+)')


def immutable_source(body: str):
    tag = TAG_RE.search(body)
    if tag:
        if SHA_RE.fullmatch(tag.group("tag")):
            return ("git", tag.group("tag").lower())
        raise ValueError("GIT_TAG must be a 40-character commit SHA")
    url, digest = URL_RE.search(body), URL_HASH_RE.search(body)
    if url and digest:
        return ("url", url[1], digest[1].lower())
    raise ValueError("requires immutable GIT_TAG or URL with URL_HASH SHA256")


def verify(cmake_file: Path, lock_file: Path | None = None) -> list[str]:
    text = cmake_file.read_text(encoding="utf-8")
    # Dependencies may also live in CMake integration modules.
    # Include them in the same lock audit as dependencies declared at top level.
    if cmake_file.name == "CMakeLists.txt":
        for module in sorted((cmake_file.parent / "cmake").glob("*.cmake")):
            if module.name not in {"CPM.cmake", "cpm-package-lock.cmake"}:
                text += "\n" + module.read_text(encoding="utf-8")
    failures: list[str] = []
    packages = list(PACKAGE_RE.finditer(text))
    if not packages:
        return [f"no CPMAddPackage blocks found in {cmake_file}"]
    for package in packages:
        name = package.group("name")
        body = package.group("body")
        if BRANCH_RE.search(body):
            failures.append(f"{name}: GIT_BRANCH is not immutable")
        try:
            immutable_source(body)
        except ValueError as error:
            failures.append(f"{name}: {error}")

    if lock_file is None:
        lock_file = cmake_file.parent / "cmake" / "cpm-package-lock.cmake"
    if not lock_file.exists():
        failures.append(f"missing committed CPM package lock: {lock_file}")
    else:
        lock_text = lock_file.read_text(encoding="utf-8")
        lock_packages = list(LOCK_PACKAGE_RE.finditer(lock_text))
        if not lock_packages:
            failures.append(f"no CPMDeclarePackage blocks found in {lock_file}")
        else:
            source_by_key = {m.group("name").lower(): m for m in packages}
            lock_by_key = {m.group("name").lower(): m for m in lock_packages}
            for key in sorted(source_by_key.keys() - lock_by_key.keys()):
                failures.append(
                    f"{source_by_key[key].group('name')}: missing from committed CPM package lock"
                )
            for key in sorted(lock_by_key.keys() - source_by_key.keys()):
                failures.append(
                    f"{lock_by_key[key].group('name')}: committed lock has no CPMAddPackage block"
                )
            for package in lock_packages:
                name = package.group("name")
                body = package.group("body")
                try:
                    lock_source = immutable_source(body)
                except ValueError as error:
                    failures.append(f"{name}: lock {error}")
                    continue
                source_package = next(
                    (
                        candidate
                        for candidate in packages
                        if candidate.group("name").lower() == name.lower()
                    ),
                    None,
                )
                if source_package is not None:
                    try:
                        source = immutable_source(source_package.group("body"))
                        if source != lock_source:
                            failures.append(f"{name}: source declaration differs from committed lock")
                    except ValueError:
                        pass  # source failure reported above
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cmake_file",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "libsolvent" / "CMakeLists.txt",
    )
    parser.add_argument(
        "--lock-file",
        type=Path,
        default=None,
        help="committed CPM lock file (defaults to libsolvent/cmake/cpm-package-lock.cmake)",
    )
    args = parser.parse_args()
    failures = verify(args.cmake_file, args.lock_file)
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        return 1
    print(f"CPM pins verified: {args.cmake_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
