"""Checks for the paper_plot figures of the published two-task RNN of Driscoll
et al. 2024, using synthetic fixed points only."""

import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import _bootstrap  # noqa: F401
from core import fixed_point_pca
import paper_plot

RUN = "delaygofamily_seed0_rnntest+hidden5"
RULES = ("delaygo", "delayanti")
PERIODS = ("longfixation", "longstimulus", "longdelay", "longresponse")
N_ANGLES = 8
ALPHAS = np.linspace(0.0, 1.0, 3)

# Figure function and the combined renderer it draws with, per view.
FIXED_POINT_FIGURES = {
    "2d": ("plot_two_task_driscoll_fixed_points", "_render_two_task_grad_fp_2d_combined",
           "twotask_driscoll_fixed_points_stimpc_hidden.png"),
    "3d": ("plot_two_task_driscoll_fixed_points_3d", "_render_two_task_grad_fp_3d_combined",
           "twotask_driscoll_fixed_points_3d_stimpc_hidden.png"),
}
SWEEP_FIGURES = {
    "2d": ("plot_two_task_driscoll_interp_alpha_fixed_points_2d", "_render_interp_alpha_fp_2d",
           "twotask_driscoll_interp_alpha_fixed_points_2d_hidden.png"),
    "3d": ("plot_two_task_driscoll_interp_alpha_fixed_points_3d", "_render_interp_alpha_fp_3d",
           "twotask_driscoll_interp_alpha_fixed_points_3d_hidden.png"),
}


def write_fixed_points(folder, rules=RULES):
    """Synthetic fixed-point pickles of RUN, one per rule, with their PCA
    sidecars; returns the hidden fixed points by rule and period."""
    rng = np.random.default_rng(3)
    points = {}
    for rule in rules:
        # MemoryPro is moved away from MemoryAnti, so a basis taken from the
        # wrong rule shows in its mean.
        shift = 10.0 if rule == "delaygo" else 0.0
        points[rule] = {period: rng.normal(size=(N_ANGLES, 5)) + shift for period in PERIODS}
        results = {period: {"fixed_hidden": points[rule][period], "stim": np.arange(N_ANGLES),
                            "period_title": period, "is_fixed": np.ones(N_ANGLES, dtype=bool),
                            "rel_step": np.full(N_ANGLES, 0.01), "rel_tol": 0.05}
                   for period in PERIODS}
        path = Path(folder) / f"fixed_points_hidden_{RUN}_{rule}.pkl"
        path.write_bytes(pickle.dumps({
            "aname": RUN, "rule": rule, "results": results,
            "angles": np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False)}))
        fixed_point_pca.export_fixed_point_pca(path)
    return points


def write_sweep(folder):
    """Synthetic fixed points of the rule-cue sweep of RUN, (alpha, direction, unit)."""
    rng = np.random.default_rng(5)
    results = {period: {"fixed_hidden": rng.normal(size=(len(ALPHAS), N_ANGLES, 5)),
                        "is_fixed": np.ones((len(ALPHAS), N_ANGLES), dtype=bool),
                        "period_title": period}
               for period in PERIODS}
    path = Path(folder) / f"interp_fixed_points_{RUN}.pkl"
    path.write_bytes(pickle.dumps({"aname": RUN, "alphas": ALPHAS, "n_stim": N_ANGLES,
                                   "results": results}))


class DriscollFigureCase(unittest.TestCase):
    def _plot(self, folder, figure):
        """Run the paper_plot function named `figure` on `folder` with the output
        folder and the save patched."""
        with patch.object(paper_plot, "TWOTASK_RNN_DIR", Path(folder)), \
                patch.object(paper_plot, "TWOTASK_DRISCOLL_ANAME", RUN), \
                patch.object(paper_plot, "_ensure_out_dir") as ensure_out_dir, \
                patch.object(paper_plot, "_save_fig") as save_fig:
            getattr(paper_plot, figure)()
        for call in save_fig.call_args_list:
            self.addCleanup(paper_plot.plt.close, call.args[0])
        return ensure_out_dir, save_fig


class DriscollFixedPointFigureTests(DriscollFigureCase):
    def test_network_without_fixed_points_is_skipped(self):
        for view, (figure, _, _) in FIXED_POINT_FIGURES.items():
            with self.subTest(view=view), tempfile.TemporaryDirectory() as folder:
                ensure_out_dir, save_fig = self._plot(folder, figure)

                ensure_out_dir.assert_not_called()
                save_fig.assert_not_called()

    def test_one_rule_alone_is_not_drawn(self):
        for view, (figure, _, _) in FIXED_POINT_FIGURES.items():
            for rule in RULES:
                with self.subTest(view=view, rule=rule), \
                        tempfile.TemporaryDirectory() as folder:
                    write_fixed_points(folder, rules=(rule,))
                    _, save_fig = self._plot(folder, figure)

                    save_fig.assert_not_called()

    def test_fixed_points_without_their_saved_plane_are_not_drawn(self):
        for view, (figure, _, _) in FIXED_POINT_FIGURES.items():
            with self.subTest(view=view), tempfile.TemporaryDirectory() as folder:
                write_fixed_points(folder)
                for sidecar in Path(folder).glob("*.pca.npz"):
                    sidecar.unlink()
                _, save_fig = self._plot(folder, figure)

                save_fig.assert_not_called()

    def test_both_rules_are_drawn_in_the_memoryanti_stimulus_plane(self):
        for view, (figure, renderer, file_name) in FIXED_POINT_FIGURES.items():
            with self.subTest(view=view), tempfile.TemporaryDirectory() as folder, \
                    patch.object(paper_plot, renderer) as render:
                points = write_fixed_points(folder)
                self._plot(folder, figure)

                render.assert_called_once()
                rule_data, representation, out_path, basis = render.call_args.args
                self.assertEqual([rule for rule, _ in rule_data], ["delaygo", "delayanti"])
                self.assertEqual(representation, "fixed_hidden")
                self.assertEqual(out_path.name, file_name)
                self.assertEqual(render.call_args.kwargs, {"pc_label": "Stimulus"})
                np.testing.assert_allclose(basis.mean_,
                                           points["delayanti"]["longstimulus"].mean(axis=0))

    def test_3d_figure_has_a_stimulus_and_a_response_panel_per_rule(self):
        with tempfile.TemporaryDirectory() as folder:
            write_fixed_points(folder)
            ensure_out_dir, save_fig = self._plot(folder, FIXED_POINT_FIGURES["3d"][0])

        ensure_out_dir.assert_called_once()
        save_fig.assert_called_once()
        fig = save_fig.call_args.args[0]
        self.assertEqual([ax.name for ax in fig.axes], ["3d"] * 4)
        # Rules run along the columns, so the two titles are the two tasks.
        self.assertEqual([ax.get_title() for ax in fig.axes if ax.get_title()],
                         ["MemoryPro", "MemoryAnti"])

    def test_2d_figure_has_a_panel_per_rule_and_period(self):
        with tempfile.TemporaryDirectory() as folder:
            write_fixed_points(folder)
            ensure_out_dir, save_fig = self._plot(folder, FIXED_POINT_FIGURES["2d"][0])

        ensure_out_dir.assert_called_once()
        save_fig.assert_called_once()
        self.assertEqual(len(save_fig.call_args.args[0].axes), len(RULES) * len(PERIODS))


class DriscollSweepFigureTests(DriscollFigureCase):
    def test_network_without_the_sweep_is_skipped(self):
        for view, (figure, _, _) in SWEEP_FIGURES.items():
            with self.subTest(view=view), tempfile.TemporaryDirectory() as folder:
                write_fixed_points(folder)
                _, save_fig = self._plot(folder, figure)

                save_fig.assert_not_called()

    def test_sweep_without_the_memoryanti_fixed_points_is_not_drawn(self):
        for view, (figure, _, _) in SWEEP_FIGURES.items():
            with self.subTest(view=view), tempfile.TemporaryDirectory() as folder:
                write_sweep(folder)
                write_fixed_points(folder, rules=("delaygo",))
                _, save_fig = self._plot(folder, figure)

                save_fig.assert_not_called()

    def test_sweep_without_the_saved_plane_is_not_drawn(self):
        for view, (figure, _, _) in SWEEP_FIGURES.items():
            with self.subTest(view=view), tempfile.TemporaryDirectory() as folder:
                write_sweep(folder)
                write_fixed_points(folder)
                for sidecar in Path(folder).glob("*.pca.npz"):
                    sidecar.unlink()
                _, save_fig = self._plot(folder, figure)

                save_fig.assert_not_called()

    def test_sweep_is_drawn_in_the_memoryanti_memory_plane(self):
        for view, (figure, renderer, file_name) in SWEEP_FIGURES.items():
            with self.subTest(view=view), tempfile.TemporaryDirectory() as folder, \
                    patch.object(paper_plot, renderer) as render:
                write_sweep(folder)
                # The plane comes from MemoryAnti alone; MemoryPro is not needed.
                points = write_fixed_points(folder, rules=("delayanti",))
                self._plot(folder, figure)

                render.assert_called_once()
                sweep, representation, out_path, basis = render.call_args.args
                np.testing.assert_array_equal(sweep["alphas"], ALPHAS)
                self.assertEqual(representation, "fixed_hidden")
                self.assertEqual(out_path.name, file_name)
                np.testing.assert_allclose(basis.mean_,
                                           points["delayanti"]["longdelay"].mean(axis=0))

    def test_sweep_figures_have_a_stimulus_and_a_response_panel(self):
        for view, (figure, _, _) in SWEEP_FIGURES.items():
            with self.subTest(view=view), tempfile.TemporaryDirectory() as folder:
                write_sweep(folder)
                write_fixed_points(folder)
                _, save_fig = self._plot(folder, figure)

                save_fig.assert_called_once()
                axes = save_fig.call_args.args[0].axes
                self.assertEqual(len(axes), 2)
                self.assertEqual([ax.name for ax in axes],
                                 ["3d"] * 2 if view == "3d" else ["rectilinear"] * 2)


if __name__ == "__main__":
    unittest.main()
