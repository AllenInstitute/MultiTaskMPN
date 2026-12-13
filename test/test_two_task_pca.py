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

    def test_paper_d_combine_renders_all_three_representations(self):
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
        data = {name: dict(entry) for name in
                ("hidden", "modulation", "w_modulation")}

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
                paper_plot.plot_two_task_d_combine()

        figure = save.call_args.args[0]
        try:
            self.assertEqual(
                [ax.get_title() for ax in figure.axes[:3]],
                ["Hidden", "Modulation", "Eff. modulation"])
        finally:
            paper_plot.plt.close(figure)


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

    def write_cache(self, root, aname, same_task_value):
        run_dir = root / aname
        run_dir.mkdir()
        entry = {"fve_k_all": pair_type_matrix(same_task_value, 0.3, 0.1),
                 "labels": D_COMBINE_LABELS, "vmin": 0.0, "vmax": 1.0, "top_k": 2}
        data = {name: dict(entry) for name in ("hidden", "modulation", "w_modulation")}
        with (run_dir / f"d_combine_{aname}.pkl").open("wb") as handle:
            pickle.dump(data, handle)

    def render(self, root, aname):
        """The saved figure and its path, or None when the figure is skipped."""
        with patch.object(paper_plot, "TWOTASKS_DIR", root), \
                patch.object(paper_plot, "TWOTASK_ANAME", aname), \
                patch.object(paper_plot, "OUT_DIR", root), \
                patch.object(paper_plot, "_save_fig") as save:
            paper_plot.plot_two_task_d_combine_seeds()
        return save.call_args.args[:2] if save.called else None

    def test_pair_type_means_leave_out_the_diagonal(self):
        means = paper_plot._d_combine_pair_type_means(
            pair_type_matrix(0.6, 0.3, 0.1), D_COMBINE_LABELS)
        np.testing.assert_allclose(means, [0.6, 0.3, 0.1])

    def test_every_cached_run_is_drawn_whichever_seed_is_the_example(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed, value in ((7, 0.5), (21, 0.6), (300, 0.7)):
                self.write_cache(root, f"fam_seed{seed}_reg+hidden", value)
            (root / "fam_seed9_reg+hidden").mkdir()            # trained, not analyzed
            self.write_cache(root, "fam_seed5_other+hidden", 0.9)   # another setting
            cases = [("fam_seed21_reg+hidden", True),    # a cached run
                     ("fam_seed300_reg+hidden", True),   # another cached run
                     ("fam_seed9_reg+hidden", False),    # a run without a cache
                     ("fam_seed77_reg+hidden", False)]   # a run that does not exist
            for aname, has_example in cases:
                with self.subTest(aname=aname):
                    figure, out_path = self.render(root, aname)
                    try:
                        self.assertEqual(out_path, root / "twotask_d_combine_seeds.png")
                        panels = figure.axes
                        self.assertEqual([ax.get_title() for ax in panels],
                                         ["Hidden", "Modulation", "Eff. modulation"])
                        for ax in panels:
                            # One line per cached run of the setting, seeds in order.
                            self.assertEqual(len(ax.lines), 3)
                            np.testing.assert_allclose(
                                [line.get_ydata()[0] for line in ax.lines], [0.5, 0.6, 0.7])
                        entries = [text.get_text()
                                   for text in panels[-1].get_legend().get_texts()]
                        self.assertEqual("Example run" in entries, has_example)
                    finally:
                        paper_plot.plt.close(figure)

    def test_one_cached_run_is_not_a_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_cache(root, "fam_seed21_reg+hidden", 0.6)
            self.assertIsNone(self.render(root, "fam_seed21_reg+hidden"))
            self.assertIsNone(self.render(root / "missing", "fam_seed21_reg+hidden"))


if __name__ == "__main__":
    unittest.main()
