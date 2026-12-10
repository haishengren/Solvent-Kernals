# Self-consistent C-PCM with exact Gaussian AO integrals

Use the ground-state C-PCM adapter when a PySCF calculation needs a reaction
field from its electron density rather than from fitted atomic charges:

```python
from pyscf import gto, scf
from solventkernals.pyscf_surface import SurfaceCPCM

mol = gto.M(atom='O 0 0 0; H .75716 0 .58626; H -.75716 0 .58626',
            basis='6-31g*', unit='Angstrom')
sol = SurfaceCPCM(mol)
sol.eps = 78.3553
mf = scf.RHF(mol).PCM(sol)
energy_hartree = mf.kernel()
```

This example uses PySCF's default radii. The benchmark below explicitly sets
the radii and all cavity parameters. The solvent energy is `sol.e` (Hartree);
subtract a **separately converged gas-phase total energy** from
`energy_hartree` for the electronic solvent shift. These calculations exclude
nonelectrostatic and thermal contributions. No gradient, Hessian or
nonequilibrium solvent model is provided by this adapter.

## One map for both the electrostatic potential and reaction field

For a fixed SWIG surface, let $G_{ij,p}$ be the exact Coulomb integral between
AO pair $ij$ and a normalized Gaussian at surface point $p$. The host
computes the total surface potential $V=V_{nuc}-G^T D$. The C++ plan solves
$S q=-f V$ in atomic units, with $f=(\epsilon-1)/\epsilon$. It returns
the physical apparent charges and the polarization energy $E_{pol}=q^T V/2$.
The host contracts **the same integrals** to put $-Gq$ back into the Fock
matrix before the next SCF iteration. Symmetry of the response gives the
correct density derivative of the energy. This is the PySCF/libcint AO
electrostatic potential, not a point-charge reconstruction.

The CPU plan takes centers in Å, Gaussian exponents in Å⁻¹, exposures in
[0,1] and potentials in eV/e; it returns charges in e and energy in eV. The
self coefficient is $c_i=\sqrt{2/\pi}\,\zeta_i$, and the diagonal of the
single layer is $c_i/F_i$. The plan works with $L_i=\sqrt{F_i/c_i}$
and the unit-diagonal symmetric matrix $LSL$; zero-exposure rows carry no
charge. It builds the dense layer once, then projects subsequent right-hand
sides onto recent response directions before solving with CG. The full, freshly
recomputed residual must satisfy a relative tolerance of 10⁻¹¹ in these scaled
coordinates. Matrix storage is quadratic in the number of active surface points.

The adapter by default stores the exact packed triangular AO map if it fits in
64 MiB. Its storage in bytes is `8 × Nsurface × NAO × (NAO+1)/2`; the cap
covers persistent AO integrals only. If it does not fit, the adapter evaluates
PySCF's AO integrals in blocks. Set `ao_cache_mib=0` for streaming or
`history_size=0` to disable recycling. Call `sol.reset()` after changing the
geometry, cavity or dielectric. One `SurfaceCpcmPlan` is owned by one worker;
it does not start a runtime or schedule work.

## Matched energies on four different surfaces

RHF/6-31G(d) with spherical d functions, single-threaded PySCF 2.14.0; water
dielectric 78.3553, offset 0, 302 Lebedev nodes/atom, switch/Gaussian cavity,
H/C/O/F radii 1.20/1.70/1.52/1.47 Å, scale 1 and probe 0. Real gas and solution
SCFs use the same geometry and convergence conditions (energy 10⁻¹¹ Eh, orbital
gradient 10⁻⁷). The tetramer is four identically oriented waters displaced by
0, 4, 8 and 12 Å along x, not an optimized cluster. Native and library-backed
calculations have identical active surface centers.

| System | Active points | Gas RHF (Eh) | Solution RHF (Eh) | ΔE liquid − gas (kcal/mol) |
|---|---:|---:|---:|---:|
| H₂O | 586 | −76.009116057465 | −76.026264708764 | −10.760941 |
| H₂CO | 736 | −113.863942195905 | −113.877997524610 | −8.819852 |
| F⁻ | 302 | −99.350180597632 | −99.524832115249 | −109.595482 |
| (H₂O)₄ | 2,344 | −304.026733992903 | −304.105659427927 | −49.526458 |

The largest solution total-energy difference between stock PySCF and either
library-backed path was 4.55 × 10⁻¹³ Eh. At a common converged potential the
largest individual charge difference from a direct PySCF layer solve was
5.57 × 10⁻¹³ e. This measures implementation agreement; it does not estimate
physical error in the continuum model. Using ε = 1.776 in a **separate
equilibrium calculation** gives −4.417663 kcal/mol for water and −48.505109
for fluoride, matching the [Q-Chem controls](../qchem/README.md) to the shown
precision. See [native and library values](low-eps-mac-arm64.json); this
change in permittivity is not a nonequilibrium solvent protocol.

## Speed: retaining AO integrals matters more than recycling the boundary solve

Median elapsed seconds on Apple M3 Pro, one CPU thread, three fresh RHF objects
per engine/case. The clock starts after creating the molecule and importing
the programs; it includes all solvent setup and full SCF iterations. The
AO-cached alternatives form a second interleaved timing batch on the same
machine. No cross-machine or fresh-process speed ratio should be inferred.

| System | Stock PySCF | SK, streamed AO | Cholesky, streamed AO | SK, cached AO | Cholesky, cached AO | Stock / SK cached |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | 0.2445 | 0.2201 | 0.2008 | 0.05689 | 0.03204 | 4.30× |
| H₂CO | 0.8304 | 0.8047 | 0.7576 | 0.12433 | 0.07266 | 6.68× |
| F⁻ | 0.04922 | 0.04147 | 0.04227 | 0.01213 | 0.01241 | 4.06× |
| (H₂O)₄ | 10.0113 | 9.5044 | 9.3396 | 1.1910 | 0.6249 | 8.41× |

The strong baseline is **not stock PySCF**: it forms only the symmetric C-PCM
single layer, factors it once by LAPACK Cholesky, and solves one triangular
pair per density. The two cached-AO variants use the identical AO map; the
tetramer uses 47.00 MiB. Once AO integrals are reused, the Cholesky baseline
is faster than recycled CG for all three neutral systems; the fluoride timings
are close. These tests support AO reuse at fixed geometry, not a general claim
that CG is faster than direct factorization.

As a separate boundary-only test, replay the entire observed native SCF
potential trajectory, **not one identical converged potential**. Times include
preparing each solver's layer/factor once, but exclude cavity generation and
AO integrals. For the tetramer's 13 fields: stock PySCF 1.2963 s, SK 0.7749 s,
SK without recycling 0.8893 s, cached Cholesky 0.1847 s. See the [full SCF
traces](mac-arm64.json), [AO-cache measurements](ao-cache-mac-arm64.json) and
[fixed-surface results](fixed-mac-arm64.json) for all repetitions, component
timings and CG iterations.

## A linear-dielectric null control for directional solvent relaxation

Let A and B denote the independently converged **gas** and **solution** RHF
densities; use the same nuclei, cavity and dielectric in both response
calculations. For linear C-PCM the penalty for freezing A's apparent charges
while switching to potential B is
$\lambda_{A\to B}=E_A+q_A^T(V_B-V_A)-E_B$.
Exchanging A and B gives the same positive penalty,
$-\tfrac12(q_B-q_A)^T(V_B-V_A)$. It is not the full liquid–gas SCF shift.

| System | Max abs. field change (Eh/e) | A frozen at B (Eh) | B frozen at A (Eh) |
|---|---:|---:|---:|
| H₂O | 0.014996 | 0.000328785191 | 0.000328785191 |
| H₂CO | 0.024692 | 0.001179389003 | 0.001179389003 |
| F⁻ | 0.00000329 | 0.00000000001477 | 0.00000000001477 |
| (H₂O)₄ | 0.019464 | 0.002103207439 | 0.002103207439 |

The largest forward/reverse difference is 7.22 × 10⁻¹⁴ Eh. Formaldehyde gives
a nonzero electron redistribution and appreciable relaxation; free fluoride,
whose closed shell is almost unchanged, is a weak directional test. The
[portable surface fields](fixed-fields.npz) contain `xyz_bohr`,
`zeta_per_bohr`, exposure `F`, both potentials (Eh/e) and direct reference
charges (e), each prefixed by the system name and `__`. They permit checking
the two directional energies without rerunning an SCF calculation.

## Reproduce

Build with `-DLIBSOLVENT_BUILD_PYTHON=ON` for the Python interpreter that will
run PySCF. Set `PYTHONPATH` to the build's `python` directory. Install
`pyscf==2.14.0` and `threadpoolctl` into that environment. From the project root:

```sh
python tests/pyscf_surface.py
cd benchmarks/program-comparison/pyscf
python run.py --methods gas native sk cholesky --reps 3 --output fresh.json --archive states
python run.py --methods sk-ao cholesky-ao --reps 3 --output cached.json --archive states
python fixed_surface.py --archive states --reps 3 --output fixed.json
python save_fields.py --archive states --output fields.npz
```

`--methods gas native` needs PySCF but no SolventKernals extension. The C++
surface regression is registered as `SolventKernals.surface_cpcm`.
