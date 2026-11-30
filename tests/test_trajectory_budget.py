import itertools
import unittest

import numpy as np

from scripts.trajectory_budget import RATES, allocate


class AllocationTest(unittest.TestCase):
    def test_exact_budget_and_optimality(self):
        rng = np.random.default_rng(26)
        for n in (1, 2, 4):
            for costs in (np.ones((n,5)), rng.random((n,5))):
                for target in RATES:
                    picks = allocate(costs,target)
                    allowed = (p for p in itertools.product(range(5),repeat=n)
                               if sum(RATES[j] for j in p)==n*target)
                    best = min(sum(costs[i,j] for i,j in enumerate(p)) for p in allowed)
                    self.assertEqual(sum(RATES[j] for j in picks),n*target)
                    self.assertAlmostEqual(best,costs[np.arange(n),picks].sum())
