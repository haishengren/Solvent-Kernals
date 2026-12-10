# Does the surface solver change the SCF answer or its cost?

For four small RHF systems, the SolventKernals/PySCF adapter reproduces the Q-Chem electronic solvent shift to within **3.1 × 10⁻¹⁰ Hartree**. BDF gives a measurably different shift on the same cavity: it samples the electronic potential at points rather than averaging it over Gaussian probes. At fixed geometry, reusing the AO integrals matters more to runtime than changing the linear solver.

## Compare the same observable

The shift below is the converged **solution total energy minus a separately converged gas total energy** at the same geometry. The commonly printed polarization term, $q^T V/2$, excludes the cost of changing the electronic density; it is not this difference. Neither number includes thermal or nonelectrostatic hydration contributions. The tests use spherical RHF/6-31G(d), equilibrium C-PCM with dielectric 78.3553 and zero dielectric offset, 302 Lebedev points per atom, SWIG, no probe or radius scaling, and final H/C/O/F radii of 1.20/1.70/1.52/1.47 Å. The four waters are translated along one line, 4 Å apart.

| System | Retained points | SolventKernals / PySCF / Q-Chem ΔE (kcal/mol) | BDF ΔE (kcal/mol) |
|---|---:|---:|---:|
| Water | 586 | −10.760941 | −10.787193 |
| Formaldehyde | 736 | −8.819852 | −8.831775 |
| Fluoride | 302 | −109.595482 | −109.677455 |
| Four waters | 2,344 | −49.526458 | −49.632538 |

Using the same surface matrix and changing only the electronic point-versus-Gaussian coupling and its transpose reproduces the BDF shifts. Changing only the nuclear coupling has negligible effect here. The [BDF probe control](../benchmarks/program-comparison/bdf/README.md) also tests a local correction for hosts with point-potential AO integrals: incorporating the density at each surface point reduces the maximum four-system error against Gaussian probes to **0.00103 kcal/mol** at 302 points. This corrects a discretization difference, not an error relative to experiment.

## One core, five complete software paths

Median elapsed seconds for a **new process and a complete solution SCF**, including startup. All timings below are from the same logical CPU of an Intel i7-9700K, with one thread and a warm-up excluded. Q-Chem had five measured repetitions, each other column three. Gas calculations were timed separately. The two SolventKernals/PySCF terms (surface potential from the density and its transpose back into the Fock matrix) use exactly the same stored three-center integrals, not fitted atomic charges.

| System | BDF | Q-Chem | Stock PySCF | PySCF + SolventKernals, cached AO | PySCF + cached Cholesky, same cached AO |
|---|---:|---:|---:|---:|---:|
| Water | **0.435** | 0.663 | 0.873 | 0.470 | 0.461 |
| Formaldehyde | 0.866 | 0.813 | 1.924 | 0.551 | **0.527** |
| Fluoride | **0.304** | 0.610 | 0.501 | 0.423 | 0.427 |
| Four waters | 2.955 | 3.650 | 20.258 | 2.258 | **1.444** |

The Intel host ran the released CPU kernel source and binding via a [standalone timing adapter](../benchmarks/program-comparison/qchem/timing-adapter), not a full Kokkos deployment. The [Mac comparison](../benchmarks/program-comparison/pyscf/README.md) used the full library. For four waters, the Intel adapter was **8.97× faster than stock PySCF**; a cached dense Cholesky solve with the same AO reuse was another **1.56× faster than the adapter**. If the dense surface matrix fits comfortably and there are many right-hand sides, the Cholesky control is a strong choice. Without the AO cache, changing just the boundary solver yielded only 1.03–1.19× for the four complete in-process SCFs on the Mac. No multi-node or GPU timings enter these ratios.

Inputs and per-run measurements: [BDF, two installations](../benchmarks/program-comparison/bdf/README.md) · [Q-Chem and same-core process timings](../benchmarks/program-comparison/qchem/README.md) · [PySCF adapter, fixed-density replay and solver controls](../benchmarks/program-comparison/pyscf/README.md).
