"""Run against a built or installed extension; no external Python dependencies."""
import math
import unittest

import libsolvent as legacy
import solventkernals as sk


class CpuApi(unittest.TestCase):
    def test_standalone_and_host(self):
        xyz, q = [[0.0, 0.0, 0.0]], [1.0]
        self.assertFalse(sk.parallel_capabilities().kokkos_initialized)
        request = sk.make_request(xyz, q, radii=[1.5], derivatives="gradient")
        default = sk.solvate_cpu(xyz, q)
        self.assertTrue(default.converged and math.isfinite(default.energy))
        serial = legacy.solvate(xyz, q, parallel="serial")
        self.assertEqual(default.energy, serial.energy)
        on_request = sk.evaluate_cpu(request)
        self.assertEqual(len(on_request.gradient), 1)
        self.assertEqual(on_request.energy, default.energy)
        self.assertEqual(request.parallel.backend, sk.ParallelBackend.Auto)
        with self.assertRaises(ValueError):
            sk.solvate_cpu(xyz, q, parallel="kokkos")
        with self.assertRaises(RuntimeError):  # Existing Kokkos entry point stays explicit.
            sk.solvate(xyz, q)
        self.assertFalse(sk.parallel_capabilities().kokkos_initialized)
        sk.initialize_parallel()
        try:
            self.assertEqual(sk.evaluate_cpu(request).energy, default.energy)
            self.assertTrue(sk.parallel_capabilities().kokkos_initialized)
        finally:
            sk.finalize_parallel()


if __name__ == "__main__":
    unittest.main()
