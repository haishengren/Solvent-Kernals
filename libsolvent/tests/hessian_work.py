"""A coordinator can collect columns without sharing a C++ object with a worker."""
import math
import unittest
from array import array

import solventkernals as sk


class HostColumns(unittest.TestCase):
    def test_collect_from_independent_worker(self):
        req = sk.make_request([[0, 0, 0], [3, 0, 0]], [1., 2.],
                              radii=[1.1, 1.4], parallel="serial", derivatives="hessian")
        reference = sk.evaluate_cpu(req).hessian
        worker = sk.HessianPlan(req)
        output = sk.HessianAssembly(sk.HessianPlan(req))
        self.assertEqual(len(worker), 6)
        for j in reversed(range(len(worker))):
            c = worker.evaluate_column(j)
            self.assertEqual(c.index, j)
            view = memoryview(c)
            self.assertTrue(view.readonly)
            if j == 0:
                output.add(c)
            elif j == 1:
                output.add(j, c.values)
            else:
                # A distinct contiguous buffer, as would arrive from another process.
                output.add(j, array("d", view))
        hessian = output.finish()
        self.assertEqual(len(hessian), len(reference))
        self.assertLess(max(abs(a-b) for a,b in zip(hessian, reference)), 1.e-7)
        self.assertTrue(all(map(math.isfinite, hessian)))
        self.assertFalse(sk.parallel_capabilities().kokkos_initialized)


if __name__ == "__main__":
    unittest.main()
