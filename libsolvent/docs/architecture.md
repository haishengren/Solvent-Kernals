# SolventKernals: numerical kernels owned by the host

A host electronic-structure program calls the kernel with a molecular geometry, solvent parameters and a derivative level. In C++, include `<SolventKernals/SolventKernals.hpp>` and call `SolventKernals::evaluate(request)`; in Python use `solventkernals.evaluate(request)`. Both calls return the energy, requested derivatives and reaction-potential samples synchronously. The host chooses when and where to call the kernel and initializes Kokkos for this execution path. For a standalone CPU calculation, `solvate_cpu` or `evaluate_cpu` selects the serial algorithm explicitly, without touching the runtime.

| Layer | Responsibility |
| --- | --- |
| Host program | Own Kokkos lifetime, electronic density and SCF iteration; assign full calculations or independent finite-difference columns to resources, and transport inputs and outputs. |
| Request and result | Keep model, cavity, electrostatic sources, units and derivative provenance explicit. |
| Numerical implementation | Kokkos execution-space loops and reductions; Kokkos Kernels linear algebra for the continuum solver; Kokkos-FFT transforms for the OZ response. Small-system serial references and host geometry/parameter preparation remain available. |

See the [minimal C++ host](../examples/kernel.cpp) or [Python host example](python_pybind.md) for initialization. Existing callers of the legacy `libsolvent::solve` may continue using the explicit serial reference without initializing Kokkos.

For a Hessian spanning several processes, each local `HessianPlan` evaluates only its assigned gradient pairs; `HessianAssembly` reconstructs the symmetric Cartesian matrix from identified columns. There is no communicator in the kernel API. See the [work-unit and transport contract](host_workers.md).

## Continuum and molecular-liquid kernels

IEFPCM, COSMO and the electrostatics of SMD share a matrix-free boundary solver. It applies single- and double-layer operators without storing a surface-by-surface matrix; the pairwise arithmetic remains quadratic. SMD adds a separately parameterized surface term. For models, signs and derivative conventions see [boundary equations](continuum_boundary.md), [matrix-free iteration](continuum_matrix_free.md), [SWIG](swig_pcm.md), [SMD parameters](smd_parameters.md) and [surface area](sasa_area.md).

Standard three-dimensional RISM alternates a susceptibility response with a KH or HNC closure. The host must supply solvent sites and a matching bulk response; a site preset is not a bulk solvent calculation. See [OZ and XVV conventions](rism_oz.md), [grid preparation](rism_grid.md), [response storage](oz_spectrum.md), [DIIS](oz_diis.md) and [numerical stages](rism_oz_stages.md). The explicitly selected reference functional solves a different equation.

For feedback to the electronic-structure host, use the [sampled reaction potential](reaction_potential.md). For independently checked cases and current accuracy limits, see [validation](validation.md).
