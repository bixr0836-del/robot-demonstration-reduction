import itertools
import unittest
import numpy as np

from scripts.unknown_horizon import PendingWindow, encode_frames, future_value, oracle


class StopTest(unittest.TestCase):
    def test_offline_bound_matches_enumeration(self):
        rng = np.random.default_rng(31)
        costs = rng.random((4,5))
        for base in (1,2):
            paths = []
            for actions in itertools.product(range(5),repeat=4):
                credit = np.cumsum(base-np.asarray(actions))
                if min(credit)>=0 and max(credit)<=4-base and credit[-1]==0:
                    paths.append(sum(costs[i,j] for i,j in enumerate(actions)))
            best = oracle(costs,4+2*base)
            self.assertAlmostEqual(sum(costs[i,j] for i,j in enumerate(best)),min(paths))

    def test_arbitrary_stop_and_unmodified_prefix(self):
        curves = np.random.default_rng(4).random((24,5))
        for base in (1,2):
            value = future_value(curves,.1,4+2*base)
            previous = []
            for n in range(1,len(curves)+1):
                bank = PendingWindow(4+2*base,value)
                path = [j for row in curves[:n] if (j:=bank.push(row)) is not None]
                self.assertEqual(path[:max(n-2,0)],previous[:-1])
                path.append(bank.finish())
                previous = path
                credit = np.cumsum(base-np.asarray(path))
                self.assertTrue((credit>=0).all() and (credit<=4-base).all())
                self.assertEqual(credit[-1],0)
                self.assertIsNone(bank.finish())

    def test_short_tail_passes_through(self):
        for n in (0,1,15):
            self.assertEqual(list(encode_frames(iter(np.zeros((n,13))),8,np.zeros(3),None)),list(range(n)))
