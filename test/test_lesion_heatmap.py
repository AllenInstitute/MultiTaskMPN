"""Hidden and modulation lesion panels use saved effects and identities; the
modulation panel reads freeze_M, and the input effects and zero_W effects kept
in the same cache are not drawn."""

import unittest
from unittest.mock import patch

import _bootstrap  # noqa: F401
import numpy as np
import paper_plot

FREEZE_M = "modulation_all_var_weighted_unnormalized__freeze_M"


class LesionHeatmapTests(unittest.TestCase):
    def cache(self):
        return {
            "variance_method": paper_plot.VARIANCE_METHOD,
            "schema_version": 1,
            "aname": paper_plot.ANAME,
            "entries": {
                "lesion_unnorm": {
                    "definition": "random_minus_lesion",
                    "units": "fraction",
                    "tasks": ["fdgo", "fdanti"],
                    "conditions": ["post_c7", "pre_c4", "post_nolesion", "pre_c2",
                                   "post_c3", "pre_nolesion"],
                    "effect": [[0.1, -0.8, 0., 0.3, 0.2, 0.],
                               [0.2, 0.6, 0., -0.1, 0.4, 0.]],
                },
                # zero_W carries the largest magnitudes, so drawing it (or
                # letting it set the color scale) would fail the checks below.
                "modulation_all_var_weighted_unnormalized__zero_W": {
                    "mod_lesion_mode": "zero_W",
                    "definition": "random_minus_lesion",
                    "units": "fraction",
                    "tasks": ["fdanti", "fdgo"],
                    "conditions": ["mod_c9", "mod_nolesion", "mod_c1"],
                    "effect": [[-0.95, 0., -0.9], [-0.9, 0., -0.95]],
                },
                FREEZE_M: {
                    "mod_lesion_mode": "freeze_M",
                    "definition": "random_minus_lesion",
                    "units": "fraction",
                    "tasks": ["fdanti", "fdgo"],
                    "conditions": ["mod_c9", "mod_nolesion", "mod_c1"],
                    "effect": [[0.5, 0., -0.2], [0.3, 0., 0.1]],
                },
            },
        }

    def test_heatmap_reads_the_run_of_the_om_example_panels(self):
        """Not LESION_ANAME: cluster numbers are per run, and the composed
        Figure 5 names one synapse cluster in both."""
        with patch.object(paper_plot, "_ensure_out_dir"), \
                patch.object(paper_plot, "ANAME", "clustering_run"), \
                patch.object(paper_plot, "LESION_ANAME", "lesion_run"), \
                patch.object(paper_plot, "_load_pkl_or_skip", return_value=None) as load, \
                patch.object(paper_plot, "_load_lesion_results", return_value=None) as sizes, \
                patch("builtins.print"):
            paper_plot.plot_lesion_heatmap()
            paper_plot.plot_lesion_cluster_sizes()
        self.assertEqual(load.call_args.args[0], paper_plot.LESION_NORM_ROOT / "clustering_run"
                         / "normalized_lesion_effects_clustering_run.pkl")
        sizes.assert_called_once_with("clustering_run")

    def test_hidden_is_top_and_both_panels_share_task_order_and_color_limits(self):
        with patch.object(paper_plot, "_ensure_out_dir"), \
                patch.object(paper_plot, "_load_pkl_or_skip", return_value=self.cache()), \
                patch.object(paper_plot, "_save_fig") as save, \
                patch.object(paper_plot, "_save_standalone_colorbar") as colorbar:
            paper_plot.plot_lesion_heatmap()
        save.assert_called_once()
        figure, output_path = save.call_args.args[:2]
        self.addCleanup(paper_plot.plt.close, figure)
        self.assertEqual(output_path.name, "multitask_lesion_heatmap_unnorm_"
                                           f"{paper_plot._seed_tag(paper_plot.ANAME)}.png")
        self.assertEqual(paper_plot.LESION_HEATMAP_MODE, "freeze_M")
        self.assertIn("freeze_M", save.call_args.kwargs["extra"])
        self.assertEqual(len(figure.axes), 2)
        # Hidden (post) clusters above modulation clusters; the input (pre)
        # effects, with the largest magnitude in this cache, are not drawn and
        # do not set the color scale.
        expected_effects = (
            [[10., 20.], [20., 40.]],
            [[30., 10.], [50., -20.]],
        )
        cluster_labels = (["C7", "C3"], ["C9", "C1"])
        for axis, expected, labels in zip(figure.axes, expected_effects, cluster_labels):
            mesh = axis.collections[0]
            np.testing.assert_allclose(mesh.get_array().reshape(2, 2), expected)
            self.assertEqual(mesh.get_clim(), (-50., 50.))
            self.assertEqual([text.get_text() for text in axis.get_yticklabels()],
                             [paper_plot._TASK_DISPLAY[rule] for rule in ("fdgo", "fdanti")])
            self.assertEqual([axis.xaxis.get_major_formatter()(index)
                              for index in axis.get_xticks()], labels)
        self.assertEqual(figure.axes[-1].get_xlabel(), "Cluster")
        self.assertFalse(figure.axes[0].get_xticklabels())
        colorbar.assert_called_once()
        self.assertEqual(colorbar.call_args.kwargs["vmin"], -50.)
        self.assertEqual(colorbar.call_args.kwargs["vmax"], 50.)

    def test_c21_displays_as_unresponsive_without_changing_effects_or_cache(self):
        data = self.cache()
        neurons = data["entries"]["lesion_unnorm"]
        neurons["conditions"][0] = "post_c21"
        neurons["conditions"][1] = "pre_c21"
        modulation = data["entries"][FREEZE_M]
        modulation["conditions"][0] = "mod_c21"
        with patch.object(paper_plot, "_ensure_out_dir"), \
                patch.object(paper_plot, "_load_pkl_or_skip", return_value=data), \
                patch.object(paper_plot, "_save_fig") as save, \
                patch.object(paper_plot, "_save_standalone_colorbar"):
            paper_plot.plot_lesion_heatmap()
        save.assert_called_once()
        figure = save.call_args.args[0]
        self.addCleanup(paper_plot.plt.close, figure)
        expected_effects = (
            [[10., 20.], [20., 40.]],
            [[30., 10.], [50., -20.]],
        )
        for axis, expected, other_label in zip(
                figure.axes, expected_effects, ("C3", "C1")):
            self.assertEqual([axis.xaxis.get_major_formatter()(index)
                              for index in axis.get_xticks()], ["U", other_label])
            np.testing.assert_allclose(axis.collections[0].get_array().reshape(2, 2),
                                       expected)
        self.assertEqual(neurons["conditions"][:2], ["post_c21", "pre_c21"])
        self.assertEqual(modulation["conditions"][0], "mod_c21")

    def test_missing_hidden_or_invalid_freeze_m_does_not_save_partial_figure(self):
        """A cache without freeze_M effects is skipped, never drawn from zero_W."""
        for problem in ("missing", "nonfinite", "missing_freeze_m", "wrong_mode"):
            data = self.cache()
            neurons = data["entries"]["lesion_unnorm"]
            if problem == "missing":
                indices = [index for index, name in enumerate(neurons["conditions"])
                           if not name.startswith("post_c")]
                neurons["conditions"] = [neurons["conditions"][index] for index in indices]
                neurons["effect"] = np.asarray(neurons["effect"])[:, indices]
            elif problem == "nonfinite":
                neurons["effect"][0][0] = np.nan
            elif problem == "missing_freeze_m":
                del data["entries"][FREEZE_M]
            else:
                data["entries"][FREEZE_M]["mod_lesion_mode"] = "zero_W"
            with self.subTest(problem=problem), \
                    patch.object(paper_plot, "_ensure_out_dir"), \
                    patch.object(paper_plot, "_load_pkl_or_skip", return_value=data), \
                    patch.object(paper_plot, "_save_fig") as save, \
                    patch.object(paper_plot, "_save_standalone_colorbar") as colorbar:
                paper_plot.plot_lesion_heatmap()
                save.assert_not_called()
                colorbar.assert_not_called()

    def test_legacy_spelling_is_read_without_changing_original_cache(self):
        data = self.cache()
        neurons = data["entries"].pop("lesion_unnorm")
        data["entries"]["leison_unnorm"] = neurons
        for entry in data["entries"].values():
            entry["conditions"] = [name.replace("nolesion", "noleison")
                                   for name in entry["conditions"]]
        with patch.object(paper_plot, "_ensure_out_dir"), \
                patch.object(paper_plot, "_load_pkl_or_skip", return_value=data), \
                patch.object(paper_plot, "_save_fig") as save, \
                patch.object(paper_plot, "_save_standalone_colorbar"):
            paper_plot.plot_lesion_heatmap()
        save.assert_called_once()
        figure = save.call_args.args[0]
        self.addCleanup(paper_plot.plt.close, figure)
        np.testing.assert_allclose(figure.axes[0].collections[0].get_array().reshape(2, 2),
                                   [[10., 20.], [20., 40.]])
        self.assertIn("leison_unnorm", data["entries"])
        self.assertNotIn("lesion_unnorm", data["entries"])
        self.assertIn("post_noleison", neurons["conditions"])

    def test_explicit_freeze_m_key_without_mode_metadata_is_read(self):
        data = self.cache()
        del data["entries"][FREEZE_M]["mod_lesion_mode"]
        with patch.object(paper_plot, "_ensure_out_dir"), \
                patch.object(paper_plot, "_load_pkl_or_skip", return_value=data), \
                patch.object(paper_plot, "_save_fig") as save, \
                patch.object(paper_plot, "_save_standalone_colorbar"):
            paper_plot.plot_lesion_heatmap()
        save.assert_called_once()
        figure = save.call_args.args[0]
        self.addCleanup(paper_plot.plt.close, figure)
        np.testing.assert_allclose(figure.axes[1].collections[0].get_array().reshape(2, 2),
                                   [[30., 10.], [50., -20.]])


if __name__ == "__main__":
    unittest.main()