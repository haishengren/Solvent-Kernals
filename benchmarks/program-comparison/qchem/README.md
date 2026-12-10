# Q-Chem: self-consistent gas and solution energies on one core

The compared observable is the fixed-geometry electronic energy change
**ΔE = E(solution SCF) − E(gas SCF)**. Both densities are converged separately.
The polarization energy printed by Q-Chem, **Gₑₗ**, is instead one half of the
reaction-field interaction at the converged solution density. Their difference
is the change in the solute's internal energy. For formaldehyde, for example,
the polarization contributes −11.701 kcal/mol, but relaxing the solute density
costs 2.881 kcal/mol relative to the gas reference, giving ΔE = −8.820 kcal/mol.
These are purely electrostatic model calculations, not experimental hydration
free energies: no cavitation, dispersion, standard-state or thermal terms are included.

| System | Retained surface points | Gas energy (Eh) | Water energy (Eh) | Gₑₗ (Eh) | ΔE (kcal/mol) |
|---|---:|---:|---:|---:|---:|
| H₂O | 586 | −76.0091160576 | −76.0262647089 | −0.01954180 | −10.760941 |
| H₂CO | 736 | −113.8639421952 | −113.8779975236 | −0.01864666 | −8.819852 |
| F⁻ | 302 | −99.3501805990 | −99.5248321165 | −0.17465312 | −109.595482 |
| (H₂O)₄ | 2,344 | −304.0267339922 | −304.1056594274 | −0.09208495 | −49.526458 |

Each row uses RHF/6-31G(d), spherical d functions, and unrotated input
coordinates in ångström. The four waters have the monomer orientation and are
translated by 0, 4, 8 and 12 Å along x; this is a timing fixture, not an
optimized cluster. The Q-Chem 6.4.0 executable used C-PCM with
`f = (ε − 1)/ε`, ε = 78.3553, SwiG discretization, dense inversion, 302 Lebedev
points per atom, and a switching cutoff of 10⁻¹⁶. The final input radii
are H = 1.20, C = 1.70, O = 1.52 and F = 1.47 Å (no scaling or probe).
The driver checks the printed radii, basis sizes, electron counts, grid counts,
dielectric factor, normal termination and the reported free-energy decomposition.
The final SCF energies are printed to 10 decimal places; component energies to 8.
See the [exact inputs](inputs/) and [Q-Chem's PCM job-control reference](https://manual.q-chem.com/6.4/subsec_PCM_job_control.html).

As a dielectric control, a **separate equilibrium SCF** at ε = 1.776 gives
ΔE = −4.417663 kcal/mol for water and −48.505109 for F⁻. The density is
allowed to relax at this permittivity; these two points are not a vertical
excitation or a calculation with frozen slow polarization.

## Timing includes launching the program and solving the electronic problem

One Intel Core i7-9700K core was used (Linux, CPU affinity fixed to logical
CPU 2, one Q-Chem/OpenMP/BLAS thread). Each case had one excluded warm-up
and five independently launched, serially run jobs with separate scratch.
The median and [min, max] below use the elapsed time around the complete
Q-Chem invocation; the program's own total job timer excludes launcher overhead.

| System | Gas wall, s | Water wall, s | Q-Chem internal total wall, gas / water, s |
|---|---:|---:|---:|
| H₂O | 0.610 [0.604, 0.625] | 0.663 [0.663, 0.679] | 0.17 / 0.23 |
| H₂CO | 0.671 [0.667, 0.683] | 0.813 [0.811, 0.829] | 0.24 / 0.38 |
| F⁻ | 0.591 [0.589, 0.594] | 0.610 [0.603, 0.623] | 0.16 / 0.17 |
| (H₂O)₄ | 0.921 [0.918, 0.922] | 3.650 [3.646, 3.656] | 0.49 / 3.21 |

For the tetramer the internal SCF CPU time rose from 0.41 s in gas to
3.12 s in solution, with 14 SCF iterations in each case. Both numbers include
Fock construction and other SCF work. The cost difference is **not** a timer
on a surface solve alone. This build printed SCF wall times in whole seconds,
so those coarse counters are recorded but are unsuitable for the small jobs.
[Selected Q-Chem output lines](sample-output.txt) show the first measured repeat;
[all per-run measurements](results.json) include both the external and internal
timers, converged energies, and retained surface sizes.

## Reproduce on a licensed Linux installation

Initialize the site's Q-Chem environment so that `qchem` is on `PATH`. From
the repository root, choose a **new** directory for inputs, raw output, scratch,
and JSON results:

```sh
python3 tools/compare_qchem_solvent.py --workdir qchem-run --repeats 5
```

The first core available to the process is selected by default; use `--cpu N`
to select another. Use `--write-inputs-only` to produce the same ten input
decks without launching Q-Chem. All four gas/water pairs and the two
low-permittivity controls ran to normal completion in every measured repeat.

## Same-core PySCF cross-check

[PySCF 2.14.0 on the Q-Chem host](results-pyscf-on-qchem-host.json) retained
exactly the same number of surface points for every system. Its largest
absolute difference from Q-Chem was 3.05 × 10⁻¹⁰ Eh in ΔE and 3.91 × 10⁻⁹ Eh
in Gₑₗ. Q-Chem prints Gₑₗ to 10⁻⁸ Eh. Agreement here tests the implementations
at the specified geometry, basis, radii and quadrature; the F⁻ result with no
diffuse basis functions should not be used as a physical hydration reference.

The native PySCF median SCF wall times in seconds (gas / water, three independent
fresh SCFs inside one initialized interpreter) were 0.023 / 0.463 for water,
0.051 / 1.522 for formaldehyde, 0.011 / 0.086 for fluoride, and 0.280 / 19.842
for the tetramer. These exclude interpreter startup. Compare separate programs
using fresh-process times, not by dividing these numbers by Q-Chem launcher times.

The following **complete solution jobs** ran sequentially on that same core.
BDF and Q-Chem include their native launchers; the Python cases include
interpreter startup and imports. All entries are median elapsed seconds; each
case had one excluded warm-up and three measured launches (five for Q-Chem).

| System | BDF | Q-Chem | PySCF native | PySCF + SolventKernals, AO cache | PySCF + Cholesky, same AO cache |
|---|---:|---:|---:|---:|---:|
| H₂O | 0.435 | 0.663 | 0.873 | 0.470 | 0.461 |
| H₂CO | 0.866 | 0.813 | 1.924 | 0.551 | 0.527 |
| F⁻ | 0.304 | 0.610 | 0.501 | 0.423 | 0.427 |
| (H₂O)₄ | 2.955 | 3.650 | 20.258 | 2.258 | 1.444 |

For the tetramer, the library-backed SCF reduced elapsed time by 8.97×
relative to stock PySCF and 1.62× relative to Q-Chem. The independently
factored dense Cholesky solve with the identical AO-integral cache was
faster still (1.444 versus 2.258 s); the stock-PySCF comparison alone
would overstate the advantage of the surface solver. This workload fits the
64 MiB AO-integral cache: 49,280,256 bytes for 72 basis functions and
2,344 surface points. The same Linux source produced water's solution energy
within 8 × 10⁻¹⁴ Eh of the full macOS build. See the [complete per-launch
records](results-fresh-process.json), including the elapsed SCF and PCM
times, and the [BDF records](../bdf/i7-9700k.json) for that program's distinct
numerical implementation.

### Reproduce the external PySCF and SolventKernals clocks

The measured Linux host had no complete installation of the project's pinned
Kokkos stack. The [benchmark-only extension](timing-adapter/) therefore compiles
the public `src/surface_cpcm.cpp` and `python/surface_cpcm_bindings.cpp` against
the installed Python interpreter; it uses the same `pyscf_surface.py` as the
full package. It exposes only the CPU surface plan (standard C++ math), not
the production library or a Kokkos execution backend. The measured build used
GCC 13.3.0, CMake Release, pybind11 2.13.6, Python 3.12.3, NumPy 2.5.5 and
SciPy 1.18.1. Use an isolated Python environment:

```sh
python -m pip install pyscf==2.14.0 numpy==2.5.5 scipy==1.18.1 threadpoolctl==3.8.0 pybind11==2.13.6
cmake -S benchmarks/program-comparison/qchem/timing-adapter -B build/qchem-clock-module \
  -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(command -v python)" \
  -DCPM_LOCAL_PACKAGES_ONLY=ON -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/qchem-clock-module
PYTHONPATH="$PWD/build/qchem-clock-module/python" python tools/compare_qchem_solvent_clocks.py \
  --cpu 2 --workdir pyscf-clock-run --methods gas native sk-ao cholesky-ao --repeats 3
```

The wrapper launches a new process per SCF and includes imports, molecule and
solvent setup, the entire SCF, and writing the result. If the full library is
already installed, set `PYTHONPATH` to its Python package instead. A separate
in-process run uses `benchmarks/program-comparison/pyscf/run.py`.
