"""Checks for the training history of the two-task MPN variant runs and the
paper_plot figure drawn from it."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401
import paper_plot
from two_task_rnn import mpn_training_history

RUN = "delaygofamily_seed3_mpntest+hidden200"
# The lines of a training log of mpn_two_task_variant.py, with the lines it
# prints between them.
LOG = f"""aname: {RUN}
settings: {{'seed': 3}}
batch 0: mean h^2 0.02665, activity term 0.002665, weight term 0.0001104, end-of-trial |M| mean 0.4565, at the bound 0.161
valid_acc_history: [None, None, None, None]
batch 100: mean h^2 0.04, activity term 0.004, weight term 0.0001, end-of-trial |M| mean 0.5143, at the bound 0.100
Iter: 100, LR: 1.000e-03 - train_loss:3.000e-02, rounded train_acc:0.999, valid_loss:6.000e-02, rounded valid_acc:0.850
Rule: delaygo
batch 200: mean h^2 0.02, activity term 0.002, weight term 0.0002, end-of-trial |M| mean 0.4949, at the bound 0.087
Iter: 200, LR: 5.000e-04 - train_loss:1.000e-02, rounded train_acc:1.000, valid_loss:9.000e-03, rounded valid_acc:1.000
Running Time: 13 s
"""
HISTORY = {
    "iteration": [100, 200],
    "train_loss": [3e-2, 1e-2],
    "valid_loss": [6e-2, 9e-3],
    "output_term": [6e-2 - 0.004 - 0.0001, 9e-3 - 0.002 - 0.0002],
    "activity_term": [0.004, 0.002],
    "weight_term": [0.0001, 0.0002],
}


class TrainingHistoryTests(unittest.TestCase):
    def test_log_gives_the_iterations_with_a_loss_and_its_terms(self):
        run, history = mpn_training_history.parse_training_log(LOG)

        self.assertEqual(run, RUN)
        # Batch 0 has terms but no loss line, so it is left out.
        self.assertEqual(history["iteration"], [100, 200])
        self.assertEqual(set(history), set(HISTORY))
        for key, expected in HISTORY.items():
            for value, target in zip(history[key], expected):
                self.assertAlmostEqual(value, target, places=12, msg=key)

    def test_terms_add_up_to_the_validation_loss(self):
        _, history = mpn_training_history.parse_training_log(LOG)

        for point in range(len(history["iteration"])):
            total = sum(history[key][point]
                        for key in ("output_term", "activity_term", "weight_term"))
            self.assertAlmostEqual(total, history["valid_loss"][point], places=12)

    def test_log_without_the_lines_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no run"):
            mpn_training_history.parse_training_log("Iter: 100, LR: 1e-3 - nothing")
        with self.assertRaisesRegex(ValueError, "no iteration"):
            mpn_training_history.parse_training_log(f"aname: {RUN}\nRunning Time: 3 s\n")

    def test_saved_history_reads_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = mpn_training_history.save_history(folder, RUN, HISTORY)

            self.assertEqual(path, Path(folder) / f"training_history_{RUN}.json")
            self.assertEqual(json.loads(path.read_text()), {"run": RUN, **HISTORY})


class TrainingLossFigureTests(unittest.TestCase):
    def _draw(self, history):
        """The axes `_draw_twotask_training_loss` draws for `history`."""
        with patch.object(paper_plot, "_save_fig") as save_fig:
            paper_plot._draw_twotask_training_loss(history, Path("unused.png"))
        fig = save_fig.call_args.args[0]
        self.addCleanup(plt.close, fig)
        return fig.axes[0]

    def test_one_log_scale_curve_per_term(self):
        ax = self._draw(HISTORY)

        self.assertEqual(ax.get_yscale(), "log")
        self.assertEqual(ax.get_xlabel(), "Training batch")
        self.assertEqual(ax.get_xlim(), (0.0, 200.0))
        labels = [line.get_label() for line in ax.get_lines()]
        self.assertEqual(labels, ["Total", "Task output", "Activity penalty",
                                  "Weight penalty", "Total, training batch"])
        for line, (_, key, _, style, _) in zip(ax.get_lines(), paper_plot._TWOTASK_LOSS_CURVES):
            self.assertEqual(list(line.get_xdata()), HISTORY["iteration"])
            self.assertEqual(list(line.get_ydata()), HISTORY[key])
            self.assertEqual(line.get_linestyle(), style)

    def test_history_without_the_training_loss_draws_the_other_curves(self):
        history = {key: value for key, value in HISTORY.items() if key != "train_loss"}

        ax = self._draw(history)

        self.assertEqual(len(ax.get_lines()), 4)
        self.assertNotIn("Total, training batch",
                         [line.get_label() for line in ax.get_lines()])

    def test_run_without_a_history_is_skipped(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(paper_plot, "TWOTASKS_DIR", Path(folder)), \
                patch.object(paper_plot, "TWOTASK_ANAME", RUN), \
                patch.object(paper_plot, "_ensure_out_dir") as ensure_out_dir, \
                patch.object(paper_plot, "_save_fig") as save_fig:
            paper_plot.plot_two_task_training_loss()

        ensure_out_dir.assert_not_called()
        save_fig.assert_not_called()

    def test_run_with_a_history_is_drawn_under_its_seed(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(paper_plot, "TWOTASKS_DIR", Path(folder)), \
                patch.object(paper_plot, "TWOTASK_ANAME", RUN), \
                patch.object(paper_plot, "_ensure_out_dir"), \
                patch.object(paper_plot, "_save_fig") as save_fig:
            run_dir = Path(folder) / RUN
            run_dir.mkdir()
            mpn_training_history.save_history(run_dir, RUN, HISTORY)
            paper_plot.plot_two_task_training_loss()

        fig, out_path = save_fig.call_args.args
        self.addCleanup(plt.close, fig)
        self.assertEqual(out_path.name, "twotask_training_loss_seed3.png")


if __name__ == "__main__":
    unittest.main()
