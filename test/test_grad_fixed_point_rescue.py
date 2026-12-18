"""The per-candidate rescue of the dense fixed-point solver
(core/grad_fixed_points.py): the candidates of the selected template that miss
the convergence criterion get an independent L-BFGS pass each, and the solver
saves the points that pass improved."""

import tempfile
import unittest

import _bootstrap  # noqa: F401
import numpy as np

from test_grad_fixed_point_settle import _solve, _tiny_network


class RescueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # No optimisation step is taken, so every candidate is still its
        # recorded state, above the criterion, when the rescue pass starts.
        with tempfile.TemporaryDirectory() as tmp:
            cls.results = _solve(
                _tiny_network(), tmp, rescue_lbfgs_steps=20,
                cross_seed_probes=False, traj_seed_probes=False)["results"]

    def test_every_probe_is_rescued(self):
        self.assertEqual(set(self.results), {"longfixation", "longstimulus",
                                             "longdelay", "longresponse"})
        for name, entry in self.results.items():
            self.assertEqual(entry["rescue_lbfgs_steps"], 20)
            self.assertTrue(entry["rescue_attempted"].any(), name)
            self.assertTrue(entry["rescue_accepted"].any(), name)

    def test_accepted_proposals_lower_the_residual(self):
        for name, entry in self.results.items():
            accepted = entry["rescue_accepted"]
            before = entry["rescue_rel_step_undamped_before"]
            after = entry["rescue_rel_step_undamped_after"]
            self.assertTrue((after[accepted] < before[accepted]).all(), name)
            np.testing.assert_array_equal(after[~accepted], before[~accepted], err_msg=name)

    def test_saved_points_are_the_rescued_ones(self):
        for name, entry in self.results.items():
            accepted = entry["rescue_accepted"]
            np.testing.assert_allclose(
                entry["rel_step_undamped"], entry["rescue_rel_step_undamped_after"],
                rtol=1e-4, err_msg=name)
            self.assertFalse(
                np.allclose(entry["fixed_M"][accepted], entry["init_M"][accepted]), name)
            np.testing.assert_array_equal(
                entry["fixed_M"][~accepted], entry["init_M"][~accepted], err_msg=name)


if __name__ == "__main__":
    unittest.main()
