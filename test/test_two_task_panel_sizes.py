"""Tests of the panel sizes the two-task figures of figures/paper_plot.py share:
twotask_ring_cosine_settings against twotask_interp_alpha_fixed_points_2d,
twotask_outputsubspace_cancel, which stacks two half-height panels, and the
lower triangle of twotask_w_gram_matrix. Synthetic data only."""
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from matplotlib.collections import PathCollection

import _bootstrap  # noqa: F401
import paper_plot


def axes_size(axis):
    """Width and height of an axes box in inches, at the dpi figures are saved with."""
    axis.figure.set_dpi(300)
    axis.figure.canvas.draw()
    box = axis.get_window_extent()
    return np.array([box.width, box.height]) / axis.figure.dpi


class TestPanelSizes(unittest.TestCase):
    def drawn(self, function):
        with patch.object(paper_plot, "_save_fig") as save, \
                patch.object(paper_plot, "_ensure_out_dir"):
            function()
        figure = save.call_args.args[0]
        self.addCleanup(paper_plot.plt.close, figure)
        return figure

    def test_ring_cosine_panels_have_the_size_of_the_alpha_panels(self):
        states = np.random.default_rng(0).normal(size=(3, 8, 5))
        sweep = {"alphas": [0.0, 0.5, 1.0],
                 "results": {period: {"fixed_hidden": states}
                             for period in ("longstimulus", "longresponse")}}
        alpha_figure = self.drawn(lambda: paper_plot._render_interp_alpha_fp_2d(
            sweep, "fixed_hidden", Path("alpha.png"), Mock(transform=lambda flat: flat[:, :2])))

        values = np.zeros((2, 3))
        series = [(label, color, dict.fromkeys(("fixed_hidden", "fixed_WM"), values),
                   np.zeros(3, dtype=int), 16)
                  for _, label, color in paper_plot._TWOTASK_RING_SETTINGS]
        series.append((*paper_plot._TWOTASK_RING_RNN, {"fixed_hidden": values[:1]},
                       np.zeros(3, dtype=int), 16))
        with patch.object(paper_plot, "_twotask_ring_cosine_series", return_value=series):
            ring_figure = self.drawn(paper_plot.plot_two_task_ring_cosine_settings)

        for axis in (*alpha_figure.axes, *ring_figure.axes):
            np.testing.assert_allclose(axes_size(axis), paper_plot._TWOTASK_PANEL_IN, atol=0.01)
        left, right = ring_figure.axes
        self.assertEqual(left.get_ylim(), right.get_ylim())
        self.assertTrue(any(tick.get_visible() for tick in left.get_yticklabels()))
        self.assertFalse(any(tick.get_visible() for tick in right.get_yticklabels()))

    def test_the_output_subspace_panels_are_stacked_and_share_the_x_labels(self):
        # Category, stimulus, (|task 1 + task 2|, |task 1|, |task 2|).
        projections = np.arange(1.0, 25.0).reshape(3, 8, 1) * np.array([1.0, 10.0, 10.0])
        data = {"projs_all": projections,
                "category_labels": ["Projection to Sine Output", "Orthogonal Complement",
                                    "Random Vector"],
                "combined_ylabel": "Pro + Anti Projection",
                "magnitude_ylabel": "Magnitude of Projection",
                "combined_is_size_of_sum": True}
        with patch.object(paper_plot, "_load_twotask_glob_or_skip", return_value=data):
            figure = self.drawn(paper_plot.plot_two_task_outputsubspace_cancel)
        top, bottom = figure.axes
        for axis in (top, bottom):
            np.testing.assert_allclose(axes_size(axis), paper_plot._TWOTASK_HALF_PANEL_IN,
                                       atol=0.01)
            self.assertEqual(axis.get_yscale(), "log")
        self.assertAlmostEqual(top.get_position().x0, bottom.get_position().x0)
        self.assertGreater(top.get_position().y0, bottom.get_position().y1)
        self.assertEqual(top.get_xlim(), bottom.get_xlim())

        def shown(axis):
            return [tick.get_text().replace("\n", " ") for tick in axis.get_xticklabels()
                    if tick.get_visible()]
        self.assertEqual(shown(top), [])
        self.assertEqual(shown(bottom), ["Projection to Sine Output", "Orthogonal Complement",
                                         "Random Vector"])
        self.assertEqual([axis.get_ylabel() for axis in (top, bottom)],
                         ["Pro + Anti\nProjection", "Magnitude of\nProjection"])
        # The top panel holds the combined values, the bottom one those of task 1.
        for axis, column in ((top, 0), (bottom, 1)):
            points = [dots.get_offsets()[0][1] for dots in axis.collections
                      if isinstance(dots, PathCollection)]     # not the error bars
            np.testing.assert_allclose(points, projections[:, :, column].ravel())

    def test_the_gram_matrix_shows_its_lower_triangle_on_a_scale_centred_on_zero(self):
        weights = np.random.default_rng(0).normal(size=(5, 3))
        gram = weights.T @ weights
        data = {"keys": ["Fixon", "Stim 1 Sin", "Stim 1 Cos"], "gram_final": gram}
        with patch.object(paper_plot, "_load_twotask_glob_or_skip", return_value=data):
            figure = self.drawn(paper_plot.plot_two_task_w_gram_matrix)
        axis = figure.axes[0]
        np.testing.assert_allclose(axes_size(axis), 3 * paper_plot._TWOTASK_HEATMAP_CELL_IN,
                                   atol=0.01)
        cells = np.ma.asarray(axis.collections[0].get_array()).reshape(3, 3)
        np.testing.assert_array_equal(np.ma.getmaskarray(cells), ~np.tri(3, dtype=bool))
        np.testing.assert_allclose(cells.compressed(), gram[np.tril_indices(3)])
        low, high = axis.collections[0].get_clim()
        self.assertEqual(low, -high)
        self.assertGreaterEqual(high, np.abs(gram).max())


if __name__ == "__main__":
    unittest.main()
