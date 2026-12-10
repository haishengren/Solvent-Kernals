#!/usr/bin/env python3
"""Audit the committed CPM source lock; optionally check the current Kokkos releases."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

# The declarations in this project consist of flat argument lists.
PACKAGE_RE = re.compile(r"^\s*CPMAddPackage\(\s*NAME\s+([\w.+-]+)\b([^)]*)\)", re.M)
LOCK_RE = re.compile(r"^\s*CPMDeclarePackage\(\s*([\w.+-]+)\b([^)]*)\)", re.M)
KOKKOS_REPOS = {
    "Kokkos": "kokkos/kokkos",
    "KokkosKernels": "kokkos/kokkos-kernels",
    "KokkosFFT": "kokkos/kokkos-fft",
}


def argument(body: str, key: str) -> str:
    match = re.search(r'\b' + key + r'\s+(?:"([^"]*)"|([^\s)]+))', body)
    return (match[1] or match[2]) if match else ""


def immutable_source(body: str) -> tuple[str, ...]:
    if argument(body, "GIT_BRANCH"):
        raise ValueError("GIT_BRANCH is not immutable")
    tag = argument(body, "GIT_TAG")
    if tag:
        if re.fullmatch(r"[0-9a-fA-F]{40}", tag):
            repo = argument(body, "GITHUB_REPOSITORY") or argument(body, "GIT_REPOSITORY")
            if not repo:
                raise ValueError("missing git repository")
            return ("git", repo, tag.lower())
        raise ValueError("GIT_TAG must be a 40-character commit SHA")
    url, digest = argument(body, "URL"), argument(body, "URL_HASH")
    if url and re.fullmatch(r"SHA256=[0-9a-fA-F]{64}", digest):
        return ("url", url, digest.lower())
    raise ValueError("requires immutable GIT_TAG or URL with URL_HASH SHA256")


def latest_release(repo: str) -> tuple[str, str]:
    """Resolve GitHub's latest stable release to its peeled commit."""
    url = "https://github.com/" + repo
    tag = subprocess.check_output(
        ["gh", "api", f"repos/{repo}/releases/latest", "--jq", ".tag_name"],
        text=True, timeout=30,
    ).strip()
    if not re.fullmatch(r"v?[0-9]+(?:\.[0-9]+){2}", tag):
        raise ValueError(f"unexpected release tag {tag!r}")
    ref = "refs/tags/" + tag
    output = subprocess.check_output(
        ["git", "ls-remote", "--tags", url + ".git", ref, ref + "^{}"],
        text=True, timeout=30,
    )
    refs = {name: sha for sha, name in (line.split() for line in output.splitlines())}
    if ref not in refs:
        raise ValueError(f"release tag {tag} not present in repository")
    return tag, refs.get(ref + "^{}", refs[ref])


def verify(cmake_file: Path, lock_file: Path | None = None, *, upstream: bool = False) -> list[str]:
    text = cmake_file.read_text(encoding="utf-8")
    if cmake_file.name == "CMakeLists.txt":
        for module in sorted((cmake_file.parent / "cmake").glob("*.cmake")):
            if module.name not in {"CPM.cmake", "cpm-package-lock.cmake"}:
                text += "\n" + module.read_text(encoding="utf-8")
    packages = dict(PACKAGE_RE.findall(text))
    if not packages:
        return [f"no CPMAddPackage blocks found in {cmake_file}"]
    lock_file = lock_file or cmake_file.parent / "cmake" / "cpm-package-lock.cmake"
    if not lock_file.is_file():
        return [f"missing committed CPM package lock: {lock_file}"]
    lock = dict(LOCK_RE.findall(lock_file.read_text(encoding="utf-8")))
    failures = []
    if upstream:
        for missing in KOKKOS_REPOS.keys() - packages.keys():
            failures.append(f"{missing}: expected a Kokkos release pin")
    for name in sorted(packages.keys() | lock.keys()):
        if name not in packages or name not in lock:
            failures.append(f"{name}: missing from " + ("source declarations" if name in lock else "lock"))
            continue
        try:
            source = immutable_source(packages[name])
            if immutable_source(lock[name]) != source:
                raise ValueError("source declaration differs from committed lock")
            if name in KOKKOS_REPOS:
                version = argument(packages[name], "VERSION")
                if (not re.fullmatch(r"\d+\.\d+\.\d+", version)
                    or argument(lock[name], "VERSION") != version
                    or source[:2] != ("git", KOKKOS_REPOS[name])):
                    raise ValueError("expected matching release version and official repository")
                if (argument(lock[name], "NAME") != name or
                    any(argument(body, "FIND_PACKAGE_ARGUMENTS") != "EXACT CONFIG"
                        for body in [lock[name], packages[name]])):
                    raise ValueError("local discovery must use the exact release and package name")
                if upstream:
                    tag, sha = latest_release(KOKKOS_REPOS[name])
                    if version != tag.removeprefix("v") or source[2] != sha:
                        raise ValueError(f"locked {version} ({source[2]}), latest is {tag} ({sha})")
                    print(f"{name}: {tag} ({sha})")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            failures.append(f"{name}: {error}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmake_file", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "CMakeLists.txt")
    parser.add_argument("--lock-file", type=Path, help="default: cmake/cpm-package-lock.cmake")
    parser.add_argument("--check-upstream", action="store_true",
                        help="compare Kokkos pins against GitHub's latest release tags (requires Git, authenticated GitHub CLI and network)")
    args = parser.parse_args()
    failures = verify(args.cmake_file, args.lock_file, upstream=args.check_upstream)
    for failure in failures:
        print(f"ERROR: {failure}")
    if failures:
        return 1
    print(f"CPM pins verified: {args.cmake_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
