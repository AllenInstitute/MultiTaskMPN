"""The category separation schematic of paper_plot draws what its titles say."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import _bootstrap  # noqa: F401
import cartoon
import paper_plot
from core.state_space_geometry import task_centroid_separation


class CategorySeparationSchematicTests(unittest.TestCase):
    def render(self, **arguments):
        """Draw the schematic without writing anything; the figure, the path
        handed to the saver and the save message."""
        with patch.object(paper_plot, "_ensure_out_dir") as ensure, \
                patch.object(paper_plot, "_save_fig") as save:
            paper_plot.plot_state_space_category_separation_schematic(**arguments)
        save.assert_called_once()
        figure, path = save.call_args.args[:2]
        self.addCleanup(paper_plot.plt.close, figure)
        self.ensured = ensure.called
        return figure, Path(path), save.call_args.kwargs["extra"]

    @staticmethod
    def drawn_points(axis):
        """Positions and category colors (hex) of the centers drawn on `axis`."""
        points, = axis.collections
        colors = [paper_plot.mpl.colors.to_hex(color) for color in points.get_facecolors()]
        return np.asarray(points.get_offsets()), colors

    def test_the_tasks_and_colors_are_the_papers(self):
        categories = paper_plot._separation_schematic_categories()
        paper = [color for _, color in paper_plot._RULE_MOTIF.values()]
        self.assertEqual(Counter(categories), Counter(paper))
        self.assertEqual(len(categories), 15)
        self.assertEqual(len(set(categories)), 6)
        # the tasks of one category are adjacent
        changes = sum(first != second for first, second in zip(categories, categories[1:]))
        self.assertEqual(changes, len(set(categories)) - 1)

    def test_the_two_panels_have_the_separation_their_titles_claim(self):
        figure, path, extra = self.render()
        # a figure of the state_space mode, in paper_plot's folder
        self.assertEqual(path, paper_plot.OUT_DIR
                         / "state_space_category_separation_schematic.png")
        self.assertTrue(self.ensured)
        self.assertIs(
            paper_plot.FIGURES_BY_MODE["state_space"]["state_space_category_separation_schematic"],
            paper_plot.plot_state_space_category_separation_schematic)
        mixed, grouped = figure.axes
        self.assertEqual([axis.get_title() for axis in figure.axes],
                         [r"$S \approx 0$", r"$S > 0$"])
        self.assertEqual([axis.get_xlabel() for axis in figure.axes],
                         ["Categories mixed", "Categories apart"])
        categories = paper_plot._separation_schematic_categories()
        sizes = Counter(categories)
        scores = []
        for axis in figure.axes:
            points, colors = self.drawn_points(axis)
            # every task once, in its category color, inside the panel
            self.assertEqual(colors, categories)
            self.assertLess(np.abs(points).max(), paper_plot._SEPARATION_SCHEMATIC_LIMIT)
            scores.append(task_centroid_separation(points, colors)["score"])
            # one line per within-category pair, in the category's color
            self.assertEqual(Counter(paper_plot.mpl.colors.to_hex(line.get_color())
                                     for line in axis.lines),
                             Counter({color: size * (size - 1) // 2
                                      for color, size in sizes.items()}))
            self.assertEqual(len(axis.get_xticks()), 0)
            self.assertEqual(len(axis.get_yticks()), 0)
        # the score of the analysis itself, on the drawn points
        self.assertLess(abs(scores[0]), 0.02)
        self.assertGreater(scores[1], 0.5)
        self.assertIn(f"mixed S = {scores[0]:+.2f}", extra)
        self.assertIn(f"grouped S = {scores[1]:+.2f}", extra)
        self.assertIn("SYNTHETIC", extra)
        # same-category centers are closer than in the mixed panel
        mixed_lengths, grouped_lengths = (
            [np.hypot(*np.diff(line.get_xydata(), axis=0)[0]) for line in axis.lines]
            for axis in (mixed, grouped))
        self.assertLess(np.mean(grouped_lengths), 0.5 * np.mean(mixed_lengths))

    def test_the_figure_is_fixed_and_carries_its_key(self):
        first, _, _ = self.render()
        second, _, _ = self.render()
        for axis, twin in zip(first.axes, second.axes):
            np.testing.assert_array_equal(self.drawn_points(axis)[0],
                                          self.drawn_points(twin)[0])
        legend, = first.legends
        self.assertEqual([text.get_text() for text in legend.get_texts()],
                         ["task center", "same-category pair"])
        # two square panels of one size, side by side
        boxes = [axis.get_window_extent().transformed(first.dpi_scale_trans.inverted())
                 for axis in first.axes]
        side = paper_plot._SEPARATION_SCHEMATIC_PANEL_IN
        np.testing.assert_allclose([[box.width, box.height] for box in boxes], side, atol=1e-6)
        np.testing.assert_allclose(boxes[1].x0 - boxes[0].x1,
                                   paper_plot._SEPARATION_SCHEMATIC_GAP_IN, atol=1e-6)
        # the key follows the legend switch, like every paper_plot legend
        with patch.object(paper_plot, "SHOW_LEGEND", False):
            plain, _, _ = self.render()
        self.assertEqual(plain.legends, [])

    def test_another_path_leaves_the_paper_plot_folder_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "copy.png"
            _, path, _ = self.render(out_path=target)
        self.assertEqual(path, target)
        self.assertFalse(self.ensured)

    def test_the_cartoon_script_writes_a_copy_of_it(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(paper_plot,
                             "plot_state_space_category_separation_schematic") as plot, \
                patch("sys.argv", ["cartoon.py", "--figure", "separation",
                                   "--out-dir", directory]):
            cartoon.main()
            plot.assert_called_once_with(
                out_path=Path(directory) / "cartoon_category_separation.png")


if __name__ == "__main__":
    unittest.main()
