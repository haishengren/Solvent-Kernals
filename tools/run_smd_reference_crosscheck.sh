#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "$0")/.." && pwd)"
reference_source="$project_root/下载的参考文献/smd/mnsol.F"
binary="${1:-$project_root/build/SolventKernals/cpu/libsolvent/libsolvent_smd_crosscheck}"
work_dir="${TMPDIR:-/tmp}/libsolvent-smd-reference"

command -v gfortran >/dev/null || {
  echo "gfortran is required for the NWChem Minnesota reference cross-check" >&2
  exit 2
}
test -x "$binary" || {
  echo "build libsolvent_smd_crosscheck first: $binary" >&2
  exit 2
}
mkdir -p "$work_dir"
gfortran -ffixed-line-length-none -fallow-argument-mismatch \
  "$reference_source" "$project_root/tools/smd_reference_driver.f90" \
  -o "$work_dir/smd_reference_driver" 2>"$work_dir/fortran_compile.log"
"$binary" >"$work_dir/cpp.out"
"$work_dir/smd_reference_driver" >"$work_dir/fortran.out"
cat "$work_dir/cpp.out" "$work_dir/fortran.out"
python3 - "$work_dir/cpp.out" "$work_dir/fortran.out" <<'PY'
import re
import sys

cpp = open(sys.argv[1], encoding="utf-8").read()
fortran = open(sys.argv[2], encoding="utf-8").read()

def value(text, key):
    match = re.search(rf"{re.escape(key)}=\s*([-+0-9.eE]+)", text)
    if not match:
        raise SystemExit(f"missing {key}")
    return float(match.group(1))

checks = [
    ("water CDS", value(cpp, "cpp-smd-cds-kcal-mol"),
     value(fortran, "fortran-smd-cds-kcal-mol"), 1.0e-2),
    ("water area", value(cpp, "cpp-smd-exposed-area-A2"),
     value(fortran, "fortran-smd-exposed-area-A2"), 1.0e-1),
    ("methanol CDS", value(cpp, "cpp-methanol-smd-cds-kcal-mol"),
     value(fortran, "fortran-methanol-smd-cds-kcal-mol"), 1.0e-2),
]
worst = 0.0
for label, actual, reference, tolerance in checks:
    difference = abs(actual - reference)
    worst = max(worst, difference)
    print(f"{label} difference={difference:.6e} tolerance={tolerance:.6e}")
    if difference > tolerance:
        raise SystemExit(f"{label} cross-check failed")
print(f"smd cross-check passed; max-difference={worst:.6e}")
PY
