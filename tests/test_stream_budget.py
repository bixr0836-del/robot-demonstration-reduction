import unittest

import numpy as np

from scripts.stream_budget import continuation, decide


class StreamBudgetTest(unittest.TestCase):
    def test_two_window_empirical_optimum(self):
        curves = np.array([[12,9,7,5,1], [7,2,1,.5,0]])
        v = continuation(curves,2)
        for budget in range(9):
            expected = np.mean([
                min(row[j]+curves[:,budget-j].mean()
                    for j in range(5) if 0<=budget-j<=4)
                for row in curves
            ])
            self.assertAlmostEqual(v[2][budget],expected)

    def test_same_prefix_and_exact_final_budget(self):
        rng = np.random.default_rng(3)
        x = rng.random((12,5))
        changed = x.copy()
        changed[4:] = rng.random((8,5))*100
        v = continuation(rng.random((10,5)),12)
        for initial in range(49):
            paths = []
            for stream in (x,changed):
                units = initial
                path = []
                for i, row in enumerate(stream):
                    j = decide(row,len(stream)-1-i,units,v)
                    units -= j
                    path.append(j)
                self.assertEqual(units,0)
                paths.append(path)
            self.assertEqual(paths[0][:4],paths[1][:4])
