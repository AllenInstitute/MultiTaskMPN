"""Tests of the output-subspace cancellation of the two-task analysis: the
projections, the file the analysis writes, and the figure that reads it.
Synthetic states in a temporary folder."""
import contextlib
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import _bootstrap  # noqa: F401
import paper_plot
from two_task import two_task_analysis

AXIS = np.eye(6)[0] * 3.0                # the output axis need not have unit length
OUTPUT, COMPLEMENT, RANDOM = range(3)    # categories
SUM, TASK1, TASK2 = range(3)             # values


class TestOutputSubspaceProjections(unittest.TestCase):
    def project(self, h_task1, h_task2):
        return two_task_analysis.output_subspace_projections(h_task1, h_task2, AXIS)

    def test_states_that_cancel_on_the_output_axis_only(self):
        values = self.project([2.0, 1, 0, 0, 0, 0], [-2.0, 1, 0, 0, 0, 0])
        np.testing.assert_allclose(values[OUTPUT], [0, 2, 2], atol=1e-12)
        np.testing.assert_allclose(values[COMPLEMENT], [2, 1, 1])

    def test_every_category_can_show_a_cancellation(self):
        state = np.array([2.0, 1, -3, 0.5, 0, 1])
        values = self.project(state, -state)
        np.testing.assert_allclose(values[:, SUM], 0, atol=1e-12)
        self.assertTrue(np.all(values[:, TASK1] > 0))
        np.testing.assert_allclose(values[:, TASK1], values[:, TASK2])

    def test_equal_states_add_up_and_a_repeat_gives_the_same_values(self):
        state = np.array([2.0, 1, -3, 0.5, 0, 1])
        values = self.project(state, state)
        np.testing.assert_allclose(values[:, SUM], 2 * values[:, TASK1])
        np.testing.assert_array_equal(values, self.project(state, state))

    def test_random_directions_give_the_mean_size_of_a_projection(self):
        values = self.project(AXIS, AXIS)
        # Mean of |cos| between a vector of length 3 and a random direction in 6 dimensions.
        self.assertAlmostEqual(values[RANDOM, TASK1], 3 * 0.3395, delta=0.02)


class TestSavedFile(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run = "rules_seed3_tag"
        self.run_dir = Path(folder.name) / self.run
        self.run_dir.mkdir()
        for target, value in (("TWOTASKS_DIR", Path(folder.name)), ("TWOTASK_ANAME", self.run),
                              ("OUT_DIR", Path(folder.name) / "figures")):
            patcher = patch.object(paper_plot, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def draw(self):
        with patch.object(paper_plot, "_save_fig") as save, \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            paper_plot.plot_two_task_outputsubspace_cancel()
        if save.called:
            self.addCleanup(paper_plot.plt.close, save.call_args.args[0])
        return save.called, printed.getvalue()

    def test_the_figure_reads_the_file_the_analysis_writes(self):
        rng = np.random.default_rng(0)
        projections = np.stack([two_task_analysis.output_subspace_projections(
            *rng.normal(size=(2, 6)), AXIS) for _ in range(8)], axis=1)
        with contextlib.redirect_stdout(io.StringIO()):
            two_task_analysis.save_output_subspace_cancel(
                projections, self.run_dir, "rules", 3, "tag")
        self.assertEqual(sorted(path.name for path in self.run_dir.iterdir()),
                         ["outputsubspace_cancel_rules_seed3_tag.png",
                          "outputsubspace_cancel_seed3_tag.pkl"])
        self.assertTrue(self.draw()[0])

    def test_a_file_with_summed_sizes_is_skipped(self):
        old = {"projs_all": np.ones((3, 8, 3)), "category_labels": ["a", "b", "c"]}
        (self.run_dir / "outputsubspace_cancel_seed3_tag.pkl").write_bytes(pickle.dumps(old))
        drawn, printed = self.draw()
        self.assertFalse(drawn)
        self.assertIn("Skipped", printed)


if __name__ == "__main__":
    unittest.main()
