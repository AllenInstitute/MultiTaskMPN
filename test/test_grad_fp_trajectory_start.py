"""Where the exemplar trajectory of the gradient fixed-point figures starts:
at the state the trial is in when a period begins (the last recorded frame of
the period before), not at that period's fixed point. Synthetic points only."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import _bootstrap  # noqa: F401
import paper_plot as paper

PERIODS = ("longfixation", "longstimulus", "longdelay", "longresponse")
PATH_WIDTH_3D = 2.4          # line width of the black path of a 3D panel


class FirstTwoCoordinates:
    """Stands in for a stored PCA basis: the plane of the first two coordinates."""

    def transform(self, values):
        return np.asarray(values, dtype=float)[:, :2]


def fixed_point_data():
    """Fixed points of two stimuli in four periods, with the recorded path of
    the exemplar stimulus (index 0). Period k's path runs from (k, 0) to
    (k + 0.5, 1), far from its fixed point at (10 + k, 5)."""
    results = {}
    for k, period in enumerate(PERIODS):
        results[period] = {
            "fixed_hidden": np.array([[10.0 + k, 5.0, 0.0], [-10.0 - k, -5.0, 0.0]]),
            "traj_hidden": np.array([[k, 0.0, 0.0], [k + 0.25, 0.5, 0.0], [k + 0.5, 1.0, 0.0]]),
            "traj_stim": 0, "stim": np.array([0, 1]),
            "is_fixed_strict": np.array([True, True]),
            "period_title": period, "is_diagonal": True}
    return {"rule": "delaygo", "angles": np.array([0.0, np.pi]), "results": results}


def period_end(data, period):
    """The last recorded frame of `period`, in the plane."""
    return data["results"][period]["traj_hidden"][-1, :2]


def fixed_point(data, period):
    """The exemplar's fixed point of `period`, in the plane."""
    return data["results"][period]["fixed_hidden"][0, :2]


class TrajectoryStartTests(unittest.TestCase):
    def draw_2d(self, data):
        """The 2D row of `data`: one axes per period."""
        periods, overlay, proj, traj, angle0_pt, n_stim = paper._grad_fp_2d_project(
            data, "fixed_hidden", FirstTwoCoordinates())
        fig, axs = paper.plt.subplots(1, len(periods), squeeze=False)
        self.addCleanup(paper.plt.close, fig)
        paper._draw_grad_fp_2d_row(axs[0], data["results"], periods, proj, traj, angle0_pt,
                                   n_stim, lim=15.0, overlay=overlay)
        return axs[0]

    def draw_3d(self, data):
        """The 3D row of `data`: per period, the (points, 3) vertices of its
        black path."""
        periods, proj, z, traj, n_stim = paper._grad_fp_3d_project(
            data, "fixed_hidden", FirstTwoCoordinates())
        fig = paper.plt.figure()
        self.addCleanup(paper.plt.close, fig)
        paper._draw_grad_fp_3d_row(fig, data["results"], periods, proj, z, traj, n_stim,
                                   lim=15.0, zmax=1.1, n_rows=1, row_idx=0,
                                   n_col=len(periods))
        paths = []
        for ax in fig.axes:
            (line,) = [drawn for drawn in ax.lines
                       if drawn.get_linewidth() == PATH_WIDTH_3D]
            paths.append(np.column_stack(line.get_data_3d()))
        return paths

    def test_first_period_and_a_period_without_a_saved_path_have_no_start(self):
        traj = {"longstimulus": np.zeros((3, 2))}
        self.assertIsNone(paper._grad_fp_traj_start(traj, list(PERIODS), "longfixation"))
        self.assertIsNone(paper._grad_fp_traj_start(traj, list(PERIODS), "longstimulus"))
        np.testing.assert_array_equal(
            paper._grad_fp_traj_start(traj, list(PERIODS), "longdelay"), [0.0, 0.0])

    def test_2d_path_runs_from_the_previous_period_end_to_the_fixed_point(self):
        data = fixed_point_data()
        axes = self.draw_2d(data)
        self.assertEqual(len(axes[0].lines), 0)          # the first period draws no path
        for previous, period, ax in zip(PERIODS, PERIODS[1:], axes[1:]):
            with self.subTest(period=period):
                (line,) = ax.lines
                path = np.column_stack(line.get_data())
                np.testing.assert_allclose(path[0], period_end(data, previous))
                np.testing.assert_allclose(path[-1], fixed_point(data, period))
                marked = [np.asarray(c.get_offsets()) for c in ax.collections]
                self.assertTrue(any(np.allclose(m, period_end(data, previous)) for m in marked))
                self.assertFalse(any(np.allclose(m, fixed_point(data, previous)) for m in marked))

    def test_3d_path_runs_from_the_previous_period_end_to_the_fixed_point(self):
        data = fixed_point_data()
        paths = self.draw_3d(data)
        # The first period has no earlier state: its path starts at its own first frame.
        np.testing.assert_allclose(paths[0][0], [0.0, 0.0, 0.0])
        for k in range(1, len(PERIODS)):
            with self.subTest(period=PERIODS[k]):
                # Every period before Response has the ideal output 0.
                np.testing.assert_allclose(paths[k][0], [*period_end(data, PERIODS[k - 1]), 0.0])
                np.testing.assert_allclose(paths[k][-1, :2], fixed_point(data, PERIODS[k]))
        self.assertAlmostEqual(paths[-1][-1, 2], 1.0)    # Response: cos of the exemplar angle

    def test_path_starts_at_its_first_frame_when_the_previous_period_saved_none(self):
        data = fixed_point_data()
        data["results"]["longfixation"]["traj_hidden"] = None
        own_first = data["results"]["longstimulus"]["traj_hidden"][0, :2]
        (line,) = self.draw_2d(data)[1].lines
        np.testing.assert_allclose(np.column_stack(line.get_data())[0], own_first)
        periods, proj, z, traj, _ = paper._grad_fp_3d_project(
            data, "fixed_hidden", FirstTwoCoordinates())
        self.assertIsNone(paper._grad_fp_3d_traj_start(
            data["results"], periods, "longstimulus", traj, z))

    def test_3d_limits_take_the_starts_of_the_drawn_panels(self):
        data = fixed_point_data()
        periods, proj, z, traj, _ = paper._grad_fp_3d_project(
            data, "fixed_hidden", FirstTwoCoordinates())
        xy, height = paper._grad_fp_3d_anchor_xyz(
            data["results"], periods, ["longstimulus", "longresponse"], traj, z)
        np.testing.assert_allclose(xy, [period_end(data, "longfixation"),
                                        period_end(data, "longdelay")])
        np.testing.assert_allclose(height, [0.0, 0.0])

    def test_two_task_3d_figure_keeps_a_far_start_inside_its_axes(self):
        data = fixed_point_data()
        data["results"]["longfixation"]["traj_hidden"][-1] = [30.0, 0.0, 0.0]
        with patch.object(paper, "_save_fig") as save:
            paper._render_two_task_grad_fp_3d_combined(
                [("delaygo", data)], "fixed_hidden", Path("unused.png"), FirstTwoCoordinates())
        figure = save.call_args.args[0]
        self.addCleanup(paper.plt.close, figure)
        self.assertEqual(len(figure.axes), 2)            # Stimulus and Response
        for ax in figure.axes:
            self.assertGreaterEqual(ax.get_xlim()[1], 30.0)


if __name__ == "__main__":
    unittest.main()
