"""Checks for two-task cross-period PCA representations and paper rendering."""

import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import _bootstrap  # noqa: F401
import paper_plot
from two_task import two_task_analysis


class TwoTaskPCATests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.hidden = rng.normal(size=(6, 6, 4))
        self.modulation = rng.normal(size=(6, 6, 2, 3))
        self.task_id = np.array([0, 0, 0, 1, 1, 1])
        self.periods = {
            0: {"context": (0, 3), "stim": (3, 6)},
            1: {"context": (0, 3), "stim": (3, 6)},
        }

    def test_series_contains_raw_and_effective_modulation(self):
        series = two_task_analysis._cross_task_period_pca_series(
            self.hidden, self.modulation, np.ones((2, 3)), self.task_id,
            self.periods, top_k=2, max_pcs=3, center="none")
        by_name = dict(series)
        self.assertEqual(
            list(by_name), ["hidden", "modulation", "w_modulation"])
        np.testing.assert_allclose(
            by_name["modulation"]["__cross_task__"]["fve_k_all"],
            by_name["w_modulation"]["__cross_task__"]["fve_k_all"])

    def test_none_centering_is_case_insensitive(self):
        lower = two_task_analysis.figure2A_pca_fve(
            self.hidden, self.task_id, self.periods, center="none")
        title_case = two_task_analysis.figure2A_pca_fve(
            self.hidden, self.task_id, self.periods, center="None")
        np.testing.assert_allclose(
            lower["__cross_task__"]["fve_k_all"],
            title_case["__cross_task__"]["fve_k_all"])

    def test_input_interpolation_returns_only_interpolated_inputs(self):
        labels = np.array([[stim, task] for stim in range(8)
                           for task in (0, 1)])
        inputs = torch.arange(16 * 2 * 3, dtype=torch.float).reshape(16, 2, 3)
        alphas, interpolated = two_task_analysis.input_interpolation(
            inputs, labels, expand_stimulus=False, n_alpha=2)

        self.assertEqual(alphas, [0.0, 0.5, 1.0])
        self.assertEqual(len(interpolated), 3)
        anti = inputs[1::2]
        pro = inputs[0::2]
        torch.testing.assert_close(interpolated[0], anti)
        torch.testing.assert_close(interpolated[1], 0.5 * (anti + pro))
        torch.testing.assert_close(interpolated[2], pro)

    def render_d_combine(self, plot, representations):
        """Titles of the heatmap panels `plot` draws from a pickle holding
        `representations`, and the file it saves; None if it saves nothing."""
        labels = [
            "Pro Context", "Anti Context", "Pro Stim", "Anti Stim",
            "Pro Memory", "Anti Memory", "Pro Response", "Anti Response",
        ]
        entry = {
            "fve_k_all": np.eye(8),
            "labels": labels,
            "vmin": 0.0,
            "vmax": 1.0,
            "top_k": 2,
        }
        data = {name: dict(entry) for name in representations}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "run"
            run_dir.mkdir()
            with (run_dir / "d_combine_run.pkl").open("wb") as handle:
                pickle.dump(data, handle)
            with patch.object(paper_plot, "TWOTASKS_DIR", root), \
                    patch.object(paper_plot, "TWOTASK_ANAME", "run"), \
                    patch.object(paper_plot, "OUT_DIR", root), \
                    patch.object(paper_plot, "_save_fig") as save:
                getattr(paper_plot, plot)()
        if not save.called:
            return None
        figure, out_path = save.call_args.args[:2]
        try:
            # The heatmap panels come first; the last axes is the colorbar.
            return ([ax.get_title() for ax in figure.axes[:-1]],
                    out_path.relative_to(root).name)
        finally:
            paper_plot.plt.close(figure)

    def test_paper_d_combine_renders_all_three_representations(self):
        self.assertEqual(
            self.render_d_combine("plot_two_task_d_combine",
                                  ("hidden", "modulation", "w_modulation")),
            (["Hidden", "Modulation", "Eff. modulation"], "twotask_d_combine_run.png"))

    def test_hidden_effmod_figure_leaves_out_the_raw_modulation(self):
        self.assertEqual(
            self.render_d_combine("plot_two_task_d_combine_hidden_effmod",
                                  ("hidden", "modulation", "w_modulation")),
            (["Hidden", "Eff. modulation"], "twotask_d_combine_hidden_effmod_run.png"))

    def test_hidden_effmod_figure_needs_both_of_its_representations(self):
        self.assertIsNone(self.render_d_combine(
            "plot_two_task_d_combine_hidden_effmod", ("hidden", "modulation")))


D_COMBINE_LABELS = [
    "Pro Context", "Anti Context", "Pro Stim", "Anti Stim",
    "Pro Memory", "Anti Memory", "Pro Response", "Anti Response",
]


def pair_type_matrix(same_task_value, same_period_value, other_value):
    """A d_combine matrix with one value per pair type and 1 on the diagonal."""
    task = np.arange(8) % 2
    period = np.arange(8) // 2
    same_task = task[:, None] == task[None, :]
    same_period = period[:, None] == period[None, :]
    matrix = np.full((8, 8), other_value)
    matrix[same_task & ~same_period] = same_task_value
    matrix[~same_task & same_period] = same_period_value
    matrix[same_task & same_period] = 1.0
    return matrix


class TwoTaskDCombineSeedsTests(unittest.TestCase):
    """The cross-run summary of the cross-period variance matrices."""

    def write_cache(self, root, aname, same_task_value, same_period_value=0.3,
                    other_value=0.1, labels=D_COMBINE_LABELS):
        run_dir = root / aname
        run_dir.mkdir()
        entry = {"fve_k_all": pair_type_matrix(same_task_value, same_period_value, other_value),
                 "labels": labels, "vmin": 0.0, "vmax": 1.0, "top_k": 2}
        data = {name: dict(entry) for name in ("hidden", "modulation", "w_modulation")}
        with (run_dir / f"d_combine_{aname}.pkl").open("wb") as handle:
            pickle.dump(data, handle)

    def render(self, root, aname, plot="plot_two_task_d_combine_seeds"):
        """The saved figure and its path, or None when the figure is skipped."""
        with patch.object(paper_plot, "TWOTASKS_DIR", root), \
                patch.object(paper_plot, "TWOTASK_ANAME", aname), \
                patch.object(paper_plot, "OUT_DIR", root), \
                patch.object(paper_plot, "_save_fig") as save:
            getattr(paper_plot, plot)()
        return save.call_args.args[:2] if save.called else None

    def test_pair_type_means_leave_out_the_diagonal(self):
        means = paper_plot._d_combine_pair_type_means(
            pair_type_matrix(0.6, 0.3, 0.1), D_COMBINE_LABELS)
        np.testing.assert_allclose(means, [0.6, 0.3, 0.1])

    def test_every_cached_run_enters_each_cell_whichever_seed_is_named(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed, value in ((7, 0.5), (21, 0.6), (300, 0.7)):
                self.write_cache(root, f"fam_seed{seed}_reg+hidden", value)
            (root / "fam_seed9_reg+hidden").mkdir()            # trained, not analyzed
            self.write_cache(root, "fam_seed5_other+hidden", 0.9)   # another setting
            for aname in ("fam_seed21_reg+hidden",    # a cached run
                          "fam_seed300_reg+hidden",   # another cached run
                          "fam_seed9_reg+hidden",     # a run without a cache
                          "fam_seed77_reg+hidden"):   # a run that does not exist
                with self.subTest(aname=aname):
                    figure, out_path = self.render(root, aname)
                    try:
                        self.assertEqual(out_path, root / "twotask_d_combine_seeds.png")
                        *panels, colorbar = figure.axes
                        self.assertEqual([ax.get_title() for ax in panels],
                                         ["Hidden", "Modulation", "Eff. modulation"])
                        self.assertEqual(colorbar.get_ylabel(), "Mean ± SD over 3 runs")
                        for ax in panels:
                            # A cell is colored by the mean over the three runs.
                            np.testing.assert_allclose(
                                np.asarray(ax.collections[0].get_array()).reshape(8, 8),
                                pair_type_matrix(0.6, 0.3, 0.1))
                            # It holds two texts, the mean and the SD; the runs
                            # differ in the same-task cells only.
                            texts = [text.get_text() for text in ax.texts]
                            self.assertEqual(len(texts), 2 * 64)
                            self.assertEqual(texts[:8], [
                                "1.00", "±0.00",     # a period in its own PCs
                                "0.30", "±0.00",     # the other task, same period
                                "0.60", "±0.10",     # the same task, another period
                                "0.10", "±0.00"])    # the other task, another period
                    finally:
                        paper_plot.plt.close(figure)

    def test_one_cached_run_is_not_a_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_cache(root, "fam_seed21_reg+hidden", 0.6)
            self.assertIsNone(self.render(root, "fam_seed21_reg+hidden"))
            self.assertIsNone(self.render(root / "missing", "fam_seed21_reg+hidden"))

    def test_runs_with_another_period_order_are_not_averaged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_cache(root, "fam_seed7_reg+hidden", 0.5)
            self.write_cache(root, "fam_seed21_reg+hidden", 0.6,
                             labels=D_COMBINE_LABELS[::-1])
            self.assertIsNone(self.render(root, "fam_seed21_reg+hidden"))

    def test_signal_to_noise_histogram_leaves_out_the_cells_near_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Mean / SD over the three runs: 6 in the 24 same-task cells and 3
            # in the 8 same-period cells; the 8 diagonal cells are 1 in every
            # run (SD 0). The 24 other cells have a mean of 0.02 (ratio 2),
            # below the mean a cell needs to be counted.
            for seed, values in ((7, (0.5, 0.2, 0.01)), (21, (0.6, 0.3, 0.02)),
                                 (300, (0.7, 0.4, 0.03))):
                self.write_cache(root, f"fam_seed{seed}_reg+hidden", *values)
            figure, out_path = self.render(root, "fam_seed21_reg+hidden",
                                           plot="plot_two_task_d_combine_seeds_snr")
            try:
                self.assertEqual(out_path, root / "twotask_d_combine_seeds_snr.png")
                self.assertEqual([ax.get_title() for ax in figure.axes],
                                 ["Hidden", "Modulation", "Eff. modulation"])
                for ax in figure.axes:
                    self.assertEqual(ax.get_xscale(), "log")
                    # The bars of the log bins, then the bar of the ratios
                    # of 100 and above.
                    counts = {round(float(bar.get_x()), 2): bar.get_height()
                              for bar in ax.patches if bar.get_height() > 0}
                    self.assertEqual(counts, {2.51: 8, 3.98: 24, 251.19: 8})
                    self.assertEqual(ax.texts[0].get_text(),
                                     "40 of 64 cells\nwith mean ≥ 0.05")
                    # The median of the 40 counted cells.
                    np.testing.assert_allclose(ax.lines[0].get_xdata(), [6.0, 6.0])
                    self.assertEqual([text.get_text() for text in ax.get_xticklabels()],
                                     ["1", "10", "100", "≥100"])
                self.assertEqual(figure.axes[0].get_ylabel(), "Cells")
            finally:
                paper_plot.plt.close(figure)

    def test_signal_to_noise_histogram_needs_two_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_cache(root, "fam_seed21_reg+hidden", 0.6)
            self.assertIsNone(self.render(root, "fam_seed21_reg+hidden",
                                          plot="plot_two_task_d_combine_seeds_snr"))

    def test_cell_text_is_light_on_dark_cells_and_dark_on_light_cells(self):
        self.assertEqual(paper_plot._cell_text_color((0.05, 0.02, 0.05, 1.0)), "white")
        self.assertEqual(paper_plot._cell_text_color((0.87, 0.96, 0.89, 1.0)), "0.1")


if __name__ == "__main__":
    unittest.main()
