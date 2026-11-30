import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from src.reduction import edge_errors, errors


class ReductionTest(unittest.TestCase):
    def test_segment_errors_match_reconstruction(self):
        rng = np.random.default_rng(27)
        for _ in range(12):
            t = np.r_[0, np.cumsum(rng.uniform(.1, .3, 6))]
            x = rng.normal(size=(len(t), 13)) * .4
            x[:, 3:7] = Rotation.from_rotvec(x[:, 3:6]).as_quat()
            x[::2, 3:7] *= -1
            ends = np.arange(1, len(t))
            comparison = edge_errors(t, x, 0, ends)
            for row, end in enumerate(ends):
                np.testing.assert_allclose(
                    comparison[row, :end+1], errors(t[:end+1], x[:end+1], [0, end]), atol=1e-12
                )


if __name__ == "__main__":
    unittest.main()
