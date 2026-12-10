#!/usr/bin/env python3
"""Independent dense reference for the SWIG unit-sphere preconditioner (NumPy/SciPy).

Run: OPENBLAS_NUM_THREADS=1 python3 tools/study_swig_sphere.py --output sphere.json
All three PCGs use the same two IEFPCM right-hand sides, zero guesses and true
residual tolerance. Iteration counts compare preconditioners, not C++ timings.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import scipy
from scipy import linalg as la
from scipy.spatial.distance import cdist
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 4.90498088169


def rule302():
    path = ROOT / "src/data/lebedev_302.inc"
    # Read the numeric literals from the BSD-licensed angular data, not any C++ solver code.
    num = r"([-+\d.eE]+)"
    pattern = r"^\{\{" + r",\s*".join([num] * 3) + r"\},\s*" + num + r"\s*\*\s*\(4\.0\s*\*\s*pi\)\},$"
    rows = np.array(re.findall(pattern, path.read_text(), flags=re.MULTILINE), dtype=float)
    if rows.shape != (302, 4):
        raise ValueError(f"Expected the complete 302-point Lebedev data in {path}")
    normals, w = rows[:, :3], rows[:, 3] * (4 * np.pi)
    np.testing.assert_allclose((normals ** 2).sum(axis=1),
                               1, rtol=0, atol=4e-15)
    np.testing.assert_allclose(w.sum(), 4 * np.pi, rtol=2e-15)
    return normals, w


def gaussian_data(x, zeta):
    r = cdist(x, x)
    z = 1 / np.sqrt(1 / zeta[:, None] ** 2 + 1 / zeta[None, :] ** 2)
    rz = r * z
    g = np.divide(erf(rz), r, out=2*z / np.sqrt(np.pi), where=r != 0)
    return g, r, rz


def single_gram(normals, w, radius):
    z = WIDTH / (radius * np.sqrt(w))
    G, _, _ = gaussian_data(normals * radius, z)
    scale = 1 / np.sqrt(np.diag(G))
    return scale[:, None] * G * scale[None, :]


def canonical_check(normals, w):
    C = single_gram(normals, w, 1.)
    differences = {str(r): float(np.abs(C - single_gram(normals, w, r)).max())
                   for r in (0.82, 1.52, 2.93, 5.1)}
    assert max(differences.values()) < 2e-14
    U = la.cho_factor(C, lower=True)
    invC = la.cho_solve(U, np.eye(len(w)))
    eig = la.eigvalsh(C)
    m, M = min(eig[0], 1.), max(eig[-1], 1.)
    bound = (M + m) ** 2 / (4*m*M)
    profiles = {"buried": np.zeros_like(w), "exposed": np.ones_like(w),
                "binary_mask": (normals[:, 2] >= 0).astype(float),
                "mixed_tiny_transition": np.resize([0., 1e-24, 1e-12, .07, .45, .85, 1.], len(w))}
    tests = {}
    for name, f in profiles.items():
        d = np.sqrt(f)
        A = np.diag(1-f) + d[:, None] * C * d[None, :]
        B = np.diag(1-f) + d[:, None] * invC * d[None, :]
        chol = la.cholesky(A, lower=True)
        spectra = la.eigvalsh(chol.T @ B @ chol)
        assert spectra[0] >= 1 - 2e-11 and spectra[-1] <= bound + 2e-11
        if name in ("buried", "exposed"):
            np.testing.assert_allclose(spectra, 1., atol=2e-11, rtol=0)
        tests[name] = [float(spectra[0]), float(spectra[-1])]
    return C, U, {"normalized_gram_max_abs_radius_difference": differences,
                  "normalized_reference_gram_spectral_interval": list(map(float, (eig[0], eig[-1]))),
                  "theoretical_single_atom_interval": [1., float(bound)],
                  "observed_single_atom_intervals": tests}


def make_system(name):
    # Model charges (units of e), atom radii (angstrom), centers (angstrom).
    if name == "hf":
        return np.array([[0., 0., 0.], [.92, 0., 0.]]), np.array([1.47, 1.2]), np.array([-.42, .42])
    pos = np.array([[0., 0., 0.], [.9572, 0., 0.], [-.239987, .927297, 0.]])
    radius, charge = np.array([1.52, 1.20, 1.20]), np.array([-.834, .417, .417])
    if name == "water-pair":
        return (np.vstack((pos, pos * [-1., 1., -1.] + [2.95, .14, .18])),
                np.tile(radius, 2), np.tile(charge, 2))
    return pos, radius, charge


def molecule(name, normals, w, C, U, tol):
    pos, radius, charge = make_system(name)
    radius = radius + 1.40
    n, atoms = len(w), len(pos)
    owner = np.repeat(np.arange(atoms), n)
    x = (pos[:, None, :] + normals[None, :, :] * radius[:, None, None]).reshape(-1, 3)
    zeta = WIDTH / (radius[owner] * np.sqrt(np.tile(w, atoms)))
    area0 = np.tile(w, atoms) * radius[owner] ** 2
    width = radius * np.sqrt(14 / n)
    t = np.sqrt(n/14)
    inner = radius - (.5 + t - np.sqrt(t*t - 1/28)) * width
    distances = cdist(x, pos)
    u = np.clip((distances - inner) / width, 0, 1)
    switch = u**3 * (10 + u*(-15 + 6*u))
    switch[np.arange(len(x)), owner] = 1
    F = switch.prod(axis=1)
    G, r, rz = gaussian_data(x, zeta)
    c = np.diag(G).copy()
    L = np.sqrt(F / c)
    A = np.diag(1-F) + L[:, None] * G * L[None, :]
    # Independent IEFPCM RHSs: M y = -f (I - D A_surface / 2pi) V and V.
    kd = np.divide(erf(rz)-2*rz*np.exp(-rz**2)/np.sqrt(np.pi), r**3,
                   out=np.zeros_like(r), where=r != 0)
    nvec = np.tile(normals, (atoms, 1))
    D = kd * (x @ nvec.T - (x * nvec).sum(axis=1)[None, :])
    np.fill_diagonal(D, -c / (2*radius[owner]))
    G_off = G.copy()
    np.fill_diagonal(G_off, 0)
    H = D * (area0 * F / (2*np.pi))[None, :]
    eps = 78.3553
    f_eps = (eps-1)/(eps+1)
    V = np.divide(erf(zeta[:, None] * distances), distances,
                  out=np.broadcast_to(2*zeta[:, None]/np.sqrt(np.pi), distances.shape).copy(),
                  where=distances != 0) @ charge
    y = la.solve(np.eye(len(x))-f_eps*H, f_eps*(H@V - V))
    src = np.column_stack((y, V))
    rhs = L[:, None] * src
    ref = la.cho_solve(la.cho_factor(A), rhs)
    blocks = [slice(a*n, (a+1)*n) for a in range(atoms)]
    # The bounds above concern a single self block, not the coupled molecule.
    for sl in blocks:
        d = np.sqrt(F[sl])
        np.testing.assert_allclose(A[sl, sl], np.diag(1-F[sl]) + d[:, None]*C*d[None, :], atol=2e-14)
    exact_factors = [la.cho_factor(A[sl, sl]) for sl in blocks]
    d = np.sqrt(F.reshape(atoms, n))

    def apply_template(v):
        v = v.reshape(atoms, n)
        solved = la.cho_solve(U, (d*v).T).T
        return ((1-F).reshape(atoms,n)*v + d*solved).ravel()

    def apply_exact(v):
        return np.concatenate([la.cho_solve(fac, v[sl]) for sl, fac in zip(blocks, exact_factors)])

    def solve_one(j, apply):
        b = rhs[:, j]
        bnorm = la.norm(b)
        z = np.zeros_like(b)
        r0 = b.copy()
        search = apply(r0)
        rz0 = r0 @ search
        for k in range(1, 2*len(x)+1):
            ap = A @ search
            direction_curvature = search @ ap
            assert direction_curvature > 0 and rz0 > 0
            a = rz0 / direction_curvature
            z += a * search
            r0 -= a * ap
            if la.norm(r0) <= tol * bnorm:
                true_res = la.norm(b - A @ z) / bnorm
                q = L*z
                raw = src[:, j]
                if j == 0:
                    recovered = (raw - G_off @ q)/c
                    original_res = la.norm(c*recovered + G_off@(F*recovered) - raw) / la.norm(raw)
                else:
                    original_res = la.norm(c*q + F*(G_off @ q - raw)) / la.norm(F*raw)
                if max(true_res, original_res) <= tol:
                    return {"iterations": k, "normalized_relative_residual": float(true_res),
                            "original_relative_residual": float(original_res),
                            "relative_solution_difference_vs_dense": float(la.norm(z-ref[:, j])/la.norm(ref[:,j]))}
            pre = apply(r0)
            rz1 = r0 @ pre
            search = pre + (rz1/rz0)*search
            rz0 = rz1
        raise RuntimeError(f"PCG did not converge for {name}, right-hand side {j}")

    measures = {}
    for key, apply, new_factors in [("jacobi", lambda v:v, 0),
                                    ("canonical", apply_template, 0),
                                    ("exact_self_blocks", apply_exact, atoms)]:
        result = [solve_one(j, apply) for j in (0,1)]
        measures[key] = {"new_factors_this_geometry":new_factors, "rhs_results":result,
                         "max_iterations_if_traversals_paired":max(r["iterations"] for r in result)}
    return {"system":name,"atoms":atoms,"points":len(x),"zero_exposure":int((F==0).sum()),
            "transition_exposure":int(((F>0)&(F<1)).sum()), "relative_tolerance":tol,
            "rhs_order":["forward_Ly","adjoint_LV"],"methods":measures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", nargs="+", choices=["hf", "water", "water-pair"], default=["hf","water"])
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--output", type=Path, help="write the same JSON report to a file")
    args = parser.parse_args()
    if not 0 < args.tolerance < 1:
        parser.error("tolerance must lie between 0 and 1")
    normals, w = rule302()
    C, U, theory = canonical_check(normals, w)
    data = {"numpy":np.__version__,"scipy":scipy.__version__,"one_canonical_factor_for_all_geometries":1,
            "single_atom":theory,
            "molecules":[molecule(s, normals, w, C, U, args.tolerance) for s in args.systems]}
    result = json.dumps(data, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
