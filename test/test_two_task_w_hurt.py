"""Tests of twotask_w_hurt in figures/paper_plot.py: the pruning curve averaged
over the two-task runs of one training setting. Synthetic runs in a temporary
folder; no real run or figure folder is read or written."""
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

RUN = "task_seed{}_tagA+hidden6"
OTHER_SETTING = "task_seed1_tagB+hidden6"
LEVELS = [0.0, 50.0, 99.0]


class TestTwoTaskWHurt(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name) / "runs"
        for target, value in (("TWOTASKS_DIR", self.runs), ("TWOTASK_ANAME", RUN.format(1)),
                              ("OUT_DIR", Path(folder.name) / "figures")):
            patcher = patch.object(paper_plot, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_run(self, name, accuracy=None, levels=LEVELS):
        (self.runs / name).mkdir(parents=True)
        if accuracy is not None:
            data = {"sparsity_pct": np.array(levels), "accuracy": np.array(accuracy)}
            (self.runs / name / f"w_hurt_{name}.pkl").write_bytes(pickle.dumps(data))

    def draw(self):
        """(axes, save message, printed text); axes is None when nothing is saved."""
        with patch.object(paper_plot, "_save_fig") as save, \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            paper_plot.plot_two_task_w_hurt()
        if not save.called:
            return None, "", printed.getvalue()
        figure, path = save.call_args.args
        self.addCleanup(paper_plot.plt.close, figure)
        self.assertEqual(path.name, "twotask_w_hurt.png")      # a cohort figure: no seed
        return figure.axes[0], save.call_args.kwargs["extra"], printed.getvalue()

    def test_the_thick_line_is_the_mean_of_the_runs_of_the_setting(self):
        self.write_run(RUN.format(1), [1.0, 1.0, 0.2])
        self.write_run(RUN.format(2), [1.0, 0.8, 0.4])
        self.write_run(RUN.format(3))                          # not analyzed: named, left out
        self.write_run(OTHER_SETTING, [0.0, 0.0, 0.0])         # another setting: not read
        ax, message, printed = self.draw()

        curves = [line.get_ydata() for line in ax.lines]
        np.testing.assert_allclose(curves, [[100, 100, 20], [100, 80, 40], [100, 90, 30]])
        widths = [line.get_linewidth() for line in ax.lines]
        self.assertGreater(widths[-1], max(widths[:-1]))
        self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ["0", "50", "99"])
        self.assertIn("n=2 networks", message)
        self.assertIn("99%: 30.0 ± 14.1", message)
        self.assertIn(RUN.format(3), printed)

    def test_runs_pruned_at_different_levels_are_not_averaged(self):
        self.write_run(RUN.format(1), [1.0, 1.0, 0.2])
        self.write_run(RUN.format(2), [1.0, 1.0, 0.2], levels=[0.0, 50.0, 95.0])
        ax, _, printed = self.draw()
        self.assertIsNone(ax)
        self.assertIn("same sparsity levels", printed)

    def test_no_analyzed_run_skips_the_figure(self):
        self.write_run(RUN.format(1))
        ax, _, printed = self.draw()
        self.assertIsNone(ax)
        self.assertIn("Skipped", printed)


if __name__ == "__main__":
    unittest.main()
