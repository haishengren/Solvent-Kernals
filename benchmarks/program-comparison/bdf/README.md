# BDF: a single-core timing and a test of how the solute couples to the cavity

At the same 302-point-per-atom C-PCM discretization, BDF and Q-Chem retain the same surface sizes but differ by **0.012–0.106 kcal/mol** in the relaxed electrostatic solvation energy. Switching only the electron–surface coupling in a PySCF control reproduces the difference. A first-order correction based on the electron density at each surface point reduces it by **80–148×** in these four examples.

## Native BDF calculation

Each job is a singlet RHF/6-31G(d) single point with spherical d functions. Gas and equilibrium-solution densities are converged independently at identical Cartesian geometries. The water calculation uses C-PCM, ε = 78.3553, k = 0, SWIG, 302 Lebedev points per atom, and explicit unscaled radii H/C/O/F = 1.20/1.70/1.52/1.47 Å; no probe is added. The four-water timing fixture translates the water monomer by 0, 4, 8, and 12 Å along x. It is not an optimized cluster. No cavitation, dispersion, thermal, or standard-state contributions are included.

| System | Spherical AOs | Surface points | Gas energy (Eh) | Solution energy (Eh) | Reaction-field term (Eh) | ΔE (kcal/mol) |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | 18 | 586 | −76.0091160553 | −76.0263065415 | −0.01959341 | −10.787193 |
| H₂CO | 32 | 736 | −113.8639421890 | −113.8780165189 | −0.01868071 | −8.831775 |
| F⁻ | 14 | 302 | −99.3501805998 | −99.5249627494 | −0.17478363 | −109.677455 |
| (H₂O)₄ | 72 | 2,344 | −304.0267339834 | −304.1058284669 | −0.09230081 | −49.632538 |

ΔE = E(solution) − E(gas), converted with 627.50947406 kcal mol⁻¹ Eh⁻¹. The BDF reaction-field term is evaluated at the solution density. For water it is −12.295059 kcal/mol; polarizing the solute costs 1.507866 kcal/mol, leaving ΔE = −10.787193 kcal/mol. A separate equilibrium calculation at ε = 1.776 gives ΔE = −4.427897 (water) and −48.541416 kcal/mol (fluoride); it is not a nonequilibrium optical response.

### How long did each job take?

BDF build `0ab6d841` ran on **one core of an Intel Core i7-9700K** (Linux, logical CPU 2, without an SMT sibling). Every job had a fresh scratch directory and a new driver process; one warm-up per case was excluded. Trials were interleaved in a reproducibly shuffled order. These are wall-clock medians of three jobs; intervals give the actual range.

| System | Gas job, s | Solution job, s | Within solution job: SCF module, s |
|---|---:|---:|---:|
| H₂O | 0.278 [0.278, 0.284] | 0.435 [0.428, 0.437] | 0.25 |
| H₂CO | 0.429 [0.429, 0.434] | 0.866 [0.847, 0.866] | 0.68 |
| F⁻ | 0.267 [0.266, 0.270] | 0.304 [0.303, 0.311] | 0.12 |
| (H₂O)₄ | 1.197 [1.186, 1.198] | 2.955 [2.942, 3.016] | 2.76 |

[Primary measurements](i7-9700k.json) use an external monotonic timer around the BDF driver, including process startup, input parsing, integrals, SCF and output. Compare that column to another **whole job** on the same core, not to an isolated surface solve. BDF's internal PCM-setup and SCF-loop timers are retained per run; small internal counters can round to zero. The two [low-dielectric controls](i7-9700k-low-eps.json) test energy, not timing.

[A second BDF build](epyc-7r12.json) (`84957bc3`, AMD EPYC 7R12) and its [low-dielectric controls](epyc-7r12-low-eps.json) reproduce the primary water-solvent ΔE values to within 0.000004 kcal/mol. That build prints a radius for every retained tessera; the resulting histograms independently verify the specified radii. The newer build caps solvent print level and reports the mesh sizes but not those radii. One logical CPU, 127, was used on the EPYC under substantial unrelated load; its SMT sibling shares the physical core. Use the Intel results for the same-core comparison with [Q-Chem](../qchem/) and PySCF.

## Why do nominally matched solvers give different energies?

We fixed the cavity, surface matrix, dense Cholesky solve, dielectric factor, geometry and SCF thresholds in PySCF. Only one choice changed: the solute electrostatic potential was either **evaluated at the tessera center** or **averaged over its normalized Gaussian charge distribution**. The matching transpose of each electron-potential map was used for the AO reaction matrix on every SCF cycle. These are two discretizations of the same continuum problem.

| System | Point minus Gaussian ΔE (kcal/mol) | Point + contact minus Gaussian ΔE (kcal/mol) |
|---|---:|---:|
| H₂O | −0.026250 | −0.000180 |
| H₂CO | −0.011925 | −0.000081 |
| F⁻ | −0.081979 | −0.001027 |
| (H₂O)₄ | −0.106072 | −0.000730 |

The [point control](probe-control.json) reproduced the four BDF solution total energies within 9.7 × 10⁻⁹ Eh; the Gaussian control matched Q-Chem within 1.3 × 10⁻⁹ Eh. [Switching the nuclear and electronic terms separately](probe-components.json) isolated the effect: nuclear potentials agreed within 4.5 × 10⁻¹⁵ Eh/e at every tessera, while switching only the electronic integrals reproduced the full point-probe SCF totals within 2 × 10⁻¹³ Eh. Thus differences in the electronic source coupling account for the observed offset here; surface size or convergence tolerance did not.

### A local correction for hosts that expose point-charge integrals

Let `B_ij(s)` be the Coulomb potential of the positive AO product φᵢφⱼ, evaluated at a surface center s in atomic units. Averaging with the normalized Gaussian proportional to exp(−ξ²r²) applies the heat operator exp(∇²/4ξ²). Poisson's equation ∇²Bᵢⱼ = −4πφᵢφⱼ therefore gives

```text
B_gaussian_ij(s) ≈ B_point_ij(s) − (π / ξ_s²) φ_i(s) φ_j(s).
```

This [contact control](contact-302.json) starts from the complete point-integral map of the AO density, not from atomic charges. It adds one AO outer product per center and uses the transpose of the **same corrected map** in the Fock update. The nuclear contribution is evaluated separately. Its largest ΔE error against the exact Gaussian integrals at this mesh was 0.001027 kcal/mol (F⁻). It targets a host that already exposes point-charge integrals; this accuracy test does not compare the cost to an optimized Gaussian-integral engine.

Surface refinement provides an independent test: increasing Lebedev points per atom narrows the Gaussian probes. Magnitudes of the SCF energy offsets (kcal/mol) were:

| Points per atom | H₂O: point | H₂O: contact | F⁻: point | F⁻: contact |
|---:|---:|---:|---:|---:|
| 110 | 0.071913 | 0.001331 | 0.230621 | 0.007803 |
| 302 | 0.026250 | 0.000180 | 0.081979 | 0.001027 |
| 590 | 0.013386 | 0.000047 | 0.041687 | 0.000269 |

The first-order correction removes most of the finite-probe bias across all three meshes, including the more sensitive anion. See the [110-point probe](probe-110.json) and [contact](contact-110.json) runs, and the [590-point probe](probe-590.json) and [contact](contact-590.json) runs. The four cases do not establish a universal accuracy bound or experimental hydration accuracy.

## Reproduce

With an authorized Linux BDF installation, initialize its runtime environment (`BDFHOME` and the compiler runtime libraries). From the repository root, choose an allowed logical CPU and new private working directories:

```bash
python3 tools/compare_bdf_solvent.py --cpu 2 --work bdf-water --no-radius-output
python3 tools/compare_bdf_solvent.py --cpu 2 --work bdf-low-eps --no-radius-output \
  --systems water fluoride --solution-only --dielectric 1.776 --repeats 1
```

On a BDF version that prints tessera curvature radii at `SolventPrt 7`, omit `--no-radius-output` to validate the physical cavity in the warm-up. Every private job directory contains its exact input and program output. The public records require normal termination, a final SCF section, matching spherical basis count, agreement of the SCF energy in the last iteration and the data punch, and, for solution runs, printed CPCM/SWIG, dielectric and discretization. See the [BDF solvent model documentation](https://bdf-manual.readthedocs.io/zh-cn/latest/guide/Solvent-Model.html) for input conventions.

The independent coupling control uses PySCF 2.14.0, NumPy, SciPy, and threadpoolctl; no BDF installation is required:

```bash
python3 tools/compare_bdf_solvent_sources.py --output probe-302.json
python3 tools/compare_bdf_solvent_sources.py --cases water fluoride --probes gaussian point contact \
  --lebedev-order 41 --output probe-590.json
```
