import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_join_v2.routing_v2 import route_candidates  # noqa: E402


class RoutingBoundaryTest(unittest.TestCase):
    def test_equal_threshold_routes_boundary_probability_to_accept(self):
        decisions = route_candidates(np.array([0.5]), 0.5, 0.5)
        self.assertEqual(decisions.tolist(), ["accept"])


if __name__ == "__main__":
    unittest.main()
