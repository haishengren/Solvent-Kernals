# A bounded charging path for molecular solvent

At fixed solute geometry, moving charge between two atoms changes the preferred water distribution. How much free energy does a frozen solvent lose by relaxing? A linear dielectric gives the same answer in the two directions. A molecular solvent need not. `KhChargingPath` computes both relaxation works, identifies which solvent sites account for the difference, and brackets the intermediate equilibrium free energies without solving a new integral equation at every charge state.

## Use the width to decide whether to solve

Start with a normal finite-box 3D-RISM request using the KH closure, atom-centered charges and a radial bulk susceptibility. The constructor solves the endpoints of $q(t)=q(0)+t\,\Delta q$, with $\sum_i\Delta q_i=0$. It keeps the coordinates, Lennard-Jones interactions, temperature and solvent model fixed. No electrostatic long-range split, uniform background correction or pressure correction enters this functional.

```cpp
#include <SolventKernals/KhChargingPath.hpp>

// q is a prepared two-atom KH request. Charges are in e, energies in eV.
SolventKernals::research::KhChargingPath path(q, {+0.10, -0.10});
auto w = path.window(0.5);
if (w.upper_eV - w.lower_eV > 1e-4) {
    path.add_anchor(0.5);
    w = path.window(0.5);
}
const auto relaxation = path.relaxation();
```

Check the returned width even after adding an anchor. Nonlinear convergence, conditioning and roundoff limit the achievable width. Each query interpolates the neighboring primal and dual fields and performs site/grid sums; it runs no FFT or nonlinear iterations. Each new anchor warm-starts from its nearest solved charge state and reuses the susceptibility and FFT plans. The bounds are **pointwise**, not a statement about unsampled fractions or about the error of 3D-RISM relative to experiment. The current implementation requires strictly positive radial matrices across the sampled band; it rejects indefinite and unresolved zero modes. The local CPU query loops can also consume fields from a host-initialized Kokkos solve. The plan keeps the backend selected at construction: destroy a Kokkos-backed plan before the host finalizes Kokkos.

## Why the two bounds work

Let $b_t=-u_t/k_BT$, $h=g-1$, and let $X$ denote the density-weighted reciprocal OZ susceptibility operator ($h=Xc$). In the following equations the inner product includes each site's bulk number density and the cell volume. Define the local KH remainder

$$
f(h)=\begin{cases}
(1+h)\ln(1+h)-h-h^2/2,&-1\le h<0,\\
0,&h\ge0.
\end{cases}
$$

This is convex: the depleted branch has curvature $1/(1+h)-1\ge0$, and the enhanced branch is flat. The equilibrium discrete functional divided by $k_BT$ is the minimum of

$$
J_t(h)=\langle f(h),1\rangle+\tfrac12\langle h,X^{-1}h\rangle-\langle b_t,1+h\rangle.
$$

Stationarity gives the original KH closure, $f'(h)+c=b_t$; inserting it recovers the library's equilibrium KH free energy. For an **upper** bound interpolate feasible endpoint $(c,h=Xc)$ fields and evaluate $J_t$. If the numerical anchor reaches or slightly undershoots $h=-1$, scale both fields by the same scalar toward zero before interpolation: clipping individual densities would break $h=Xc$.

For a **lower** bound choose any dual field $p\le0$ and write $y=b_t-p$. When $p<0$, let $h_p\in(-1,0)$ solve $p=\ln(1+h_p)-h_p$; choose $h_p=0$ at $p=0$. The local convex conjugate is $f^*(p)=-p-h_p^2/2$. Fenchel's inequality for $f$ and completing the square in $X$ then give

$$
L_t/k_BT=\langle-y+h_p^2/2,1\rangle-\tfrac12\langle y,Xy\rangle\ \le\ \min J_t .
$$

At each anchor choose $p=\min(0,b-c)$, and compute $Xy$ once. Since $b_t$ is affine, interpolating $p,y,Xy$ preserves their defining relations. Neither bound requires a converged interpolant, a dense inverse, or a fitted dielectric constant. The inequalities hold in exact arithmetic; the code evaluates them with ordinary floating point and a summation margin, not interval arithmetic for the FFT.

## Which sites break forward/reverse symmetry?

With $F_A,F_B$ the two relaxed free energies and $\Delta u=u_B-u_A$, freezing $g_A$ at B costs $\lambda_{AB}=F_A+\langle g_A,\Delta u\rangle-F_B$. Reversal costs $\lambda_{BA}=F_B-\langle g_B,\Delta u\rangle-F_A$. Subtract the two expressions and use endpoint stationarity. Every quadratic term in the intrinsic functional cancels:

$$
\lambda_{AB}-\lambda_{BA}=k_BT\,\big\langle
2[f(h_A)-f(h_B)]-(h_A-h_B)[f'(h_A)+f'(h_B)],1\big\rangle.
$$

The implementation evaluates the work sum as $\langle g_A-g_B,\Delta u\rangle$ and obtains the difference from the local expression, rather than subtracting large total free energies to recover a small relaxation. When a nonzero source change produces a density change too small to resolve at the achieved endpoint residuals, `relaxation()` reports that condition; `window(t)` remains available.

A site/cell enhanced above bulk at *both* endpoints contributes exactly zero; a depleted cell or a crossing of the KH branch can contribute. The site contributions are signed and can cancel. Molecular-solvent departures from equal reorganization energies were already demonstrated by [Jeanmairet et al.](https://doi.org/10.1039/C8SC04512G), who also discuss earlier RISM work by Chong and Hirata. The contribution tested here is the nonlinear **discrete KH primal/dual window and its closure-resolved attribution**. These fixed-charge water models have no separately relaxable electronic polarization. The two works are not optical reorganization energies or electron-transfer rates.

## How much did the bound save?

The test transfers charge between two unlike, fixed Lennard-Jones sites 2.41 Å apart (coordinates in the [test driver](../tests/kh_charging_path.cpp)), at 298 K with an explicitly clamped 1 Å core. For each scan we requested 17 equally spaced fractions with a maximum width of $10^{-4}$ eV, starting with two endpoint anchors and refining the sampled point with the widest interval. Independently converged cold and sequentially warm-started KH solutions served as references at every fraction. Warm continuation also reused its workspace. All 102 independent cold results lay inside their reported windows. The benchmark includes adaptive queries and anchor setup, but excludes validation solves from the path time.

| Water | Grid | Transferred charge (e) | Anchors for 17 points | Path (s) | Full warm scan (s) | Full cold scan (s) |
|---|---:|---:|---:|---:|---:|---:|
| TIP3P | 16³ | +0.05 | 2 | 0.167 | 1.187 | 1.459 |
| TIP3P | 16³ | +0.10 | 3 | 0.263 | 1.215 | 1.421 |
| TIP3P | 16³ | +0.20 | 5 | 0.442 | 1.352 | 1.495 |
| TIP3P | 16³ | −0.10 | 3 | 0.240 | 1.164 | 1.419 |
| TIP3P | 24³ | +0.10 | 3 | 1.225 | 5.906 | 6.971 |
| SPC | 16³ | +0.10 | 3 | 0.275 | 1.299 | 1.537 |

Single-thread Apple M3 Pro, serial Kokkos/FFTW, 1 Å spacing; three-run medians after one warm-up. The full raw inputs, times, per-state energies, interval bounds and an unbounded cubic Hermite control are in [the data](../benchmarks/kh-charging/m3pro.json). The cheaper endpoint-only cubic was accurate at weak charge transfer, but at +0.20 e its maximum error was $1.33\times10^{-4}$ eV, exceeding the requested window width; the bounded path used five anchors.

At +0.10 e on the 16³ TIP3P grid, the forward/reverse works were **80.887 and 79.554 meV**. Oxygen contributed **+2.525 meV**, hydrogen **−1.192 meV** to the difference. By contrast, the [linear C-PCM control](../benchmarks/program-comparison/pyscf/README.md) on a frozen cavity yielded equal forward and reverse work to $7.22\times10^{-14}$ Hartree for actual changes in SCF densities. It tests the symmetry limit, not the absolute magnitude for the RISM solute.

**The sign of the small TIP3P asymmetry is not box-converged at 16³.** Increasing the box at fixed 1 Å spacing reverses the difference: +1.333, −0.772, −1.145 and −1.250 meV at sides 16, 24, 32 and 40 Å. The absolute work changes substantially as well. [Matched-box spacing controls](../benchmarks/kh-charging/tip3p-box.csv) distinguish discretization from box size. Narrow variational windows resolve the discrete equation; they do not fix finite-box electrostatics.

## Reproduce

Obtain the [pinned Amber bulk water inputs](reference_inputs.md#tip3p-and-spc-bulk-susceptibilities). With a serial CPU test build in `$B`:

```sh
ctest --test-dir "$B" -R kh_charging_path --output-on-failure
python3 tools/benchmark_kh_charging.py --binary "$B/SolventKernals_kh_charging_path" \
  --tip3p "$TIP3P_XVV" --spc "$SPC_XVV" --output charging.json
"$B/SolventKernals_kh_charging_path" --endpoints tip3p "$TIP3P_XVV" 32 .10 .75
```

The CTest needs no external water data: it compares the windows with an independent ideal-susceptibility closed form, checks path reversal and refinement, and rejects an indefinite response.
