"""Tests of the figures that compare the two training settings of the two-task
network in figures/paper_plot.py: twotask_ring_cosine_settings and
twotask_interp_alpha_fixed_points_2d_strong_activity_penalty.

Synthetic runs in a temporary folder; no real run or figure folder is read or
written.
"""
import contextlib
import importlib.util
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import _bootstrap  # noqa: F401
import paper_plot as paper

REPO_ROOT = Path(__file__).resolve().parent.parent
ANGLES = 2 * np.pi * np.arange(8) / 8
STANDARD = "task_seed{}_tagA+hidden6"
STRONG = "task_seed{}_tagB+hidden6"
RNN = "task_seed0_rnntest+hidden6"
N_ALPHA = 3


def ring(axes=(0, 1), sign=1.0, centre=0.0):
    """Eight points on a circle in the plane of two of six features."""
    points = np.full((len(ANGLES), 6), float(centre))
    points[:, axes[0]] += sign * np.cos(ANGLES)
    points[:, axes[1]] += sign * np.sin(ANGLES)
    return points


def interpolation_file(anti, unconverged_response=0):
    """Fixed points of the sweep, alpha 0 (MemoryAnti) to 1 (MemoryPro): the
    MemoryPro ring is ring(), the MemoryAnti ring `anti` in every period. The
    middle alpha is far away and unconverged, and must not be read."""
    def period(n_unconverged):
        states = np.stack([anti, np.full((8, 6), 1e6), ring(centre=2.0)])
        converged = np.ones((N_ALPHA, 8), dtype=bool)
        converged[1] = False
        converged[0, :n_unconverged] = False
        return {"fixed_hidden": states, "fixed_WM": -states, "is_fixed": converged}
    return {"alphas": [0.0, 0.5, 1.0],
            "results": {"longstimulus": period(0), "longdelay": period(0),
                        "longresponse": period(unconverged_response)}}


class TestRingCosine(unittest.TestCase):
    def test_values_of_known_rings(self):
        for anti, expected in ((ring(centre=5.0), 1.0), (ring(sign=-1.0), -1.0),
                               (ring(axes=(2, 3)), 0.0)):
            self.assertAlmostEqual(paper._twotask_ring_cosine(ring(), anti), expected)

    def test_it_is_the_cosine_the_comparison_script_prints(self):
        spec = importlib.util.spec_from_file_location(
            "mpn_fixed_point_comparison",
            REPO_ROOT / "two_task_rnn" / "mpn_fixed_point_comparison.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        rng = np.random.default_rng(0)
        pro, anti = rng.normal(size=(2, 8, 4, 5))
        self.assertAlmostEqual(
            paper._twotask_ring_cosine(pro, anti),
            script.pair_values(pro.reshape(8, -1), anti.reshape(8, -1))["cos_same"])


class TestSettingFigures(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        settings = ((STANDARD.format(1), "MPN, standard", "0.6"),
                    (STRONG.format(1), "MPN, strong activity penalty", "blue"))
        for target, value in (("TWOTASKS_DIR", self.root / "runs"),
                              ("TWOTASK_RNN_DIR", self.root / "rnn"),
                              ("TWOTASK_DRISCOLL_ANAME", RNN),
                              ("OUT_DIR", self.root / "figures"),
                              ("TWOTASK_ANAME", STANDARD.format(1)),
                              ("TWOTASK_STRONG_PENALTY_ANAME", STRONG.format(1)),
                              ("_TWOTASK_RING_SETTINGS", settings)):
            patcher = patch.object(paper, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_run(self, name, data=None):
        run_dir = paper.TWOTASKS_DIR / name
        run_dir.mkdir(parents=True)
        if data is not None:
            (run_dir / f"interp_fixed_points_{name}.pkl").write_bytes(pickle.dumps(data))

    def write_rnn(self, anti):
        """The sweep of the published RNN: hidden fixed points only."""
        data = interpolation_file(anti)
        for entry in data["results"].values():
            del entry["fixed_WM"]
        paper.TWOTASK_RNN_DIR.mkdir()
        path = paper.TWOTASK_RNN_DIR / f"interp_fixed_points_{RNN}.pkl"
        path.write_bytes(pickle.dumps(data))

    def draw(self):
        """The saved figure, its save message and what was printed."""
        with patch.object(paper, "_save_fig") as save, \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            paper.plot_two_task_ring_cosine_settings()
        if not save.called:
            return None, "", printed.getvalue()
        figure, path = save.call_args.args
        self.addCleanup(paper.plt.close, figure)
        self.assertEqual(path, paper.OUT_DIR / "twotask_ring_cosine_settings.png")
        return figure, save.call_args.kwargs["extra"], printed.getvalue()

    def test_the_runs_of_a_setting_are_ordered_by_seed(self):
        for name in (STANDARD.format(10), STANDARD.format(2), STRONG.format(3),
                     STANDARD.format(4) + "_copy"):
            self.write_run(name)
        self.assertEqual([path.name for path in paper._twotask_setting_run_dirs(STANDARD.format(7))],
                         [STANDARD.format(2), STANDARD.format(10)])

    def test_every_run_is_a_point_and_the_dash_is_the_median(self):
        for seed in (1, 2, 3):
            self.write_run(STANDARD.format(seed), interpolation_file(ring()))
        self.write_run(STANDARD.format(4))                      # not analyzed: named, left out
        for seed, anti in ((1, ring(sign=-1.0)), (2, ring(axes=(2, 3))), (3, ring(axes=(2, 3)))):
            self.write_run(STRONG.format(seed), interpolation_file(anti, unconverged_response=2))
        figure, message, printed = self.draw()

        self.assertEqual([ax.get_title() for ax in figure.axes], ["Hidden", "Modulated synapses"])
        for ax in figure.axes:
            self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()],
                             ["Stimulus", "Memory", "Response"])
            points = [np.sort(np.asarray(dots.get_offsets())[:, 1]) for dots in ax.collections]
            self.assertEqual(len(points), 6)                    # two settings, three periods
            for values in points[:3]:
                np.testing.assert_allclose(values, [1, 1, 1], atol=1e-9)
            for values in points[3:]:
                np.testing.assert_allclose(values, [-1, 0, 0], atol=1e-9)
            dashes = [line.get_ydata()[0] for line in ax.lines[1:]]     # line 0 marks zero
            np.testing.assert_allclose(dashes, [1, 1, 1, 0, 0, 0], atol=1e-9)
        self.assertIn(STANDARD.format(4), printed)
        self.assertIn(f"{paper._TWOTASK_RING_RNN[0]} left out", printed)    # no RNN file here
        self.assertIn("MPN, standard n=3, unconverged points Stimulus 0/48, Memory 0/48, "
                      "Response 0/48", message)
        self.assertIn("MPN, strong activity penalty n=3, unconverged points Stimulus 0/48, "
                      "Memory 0/48, Response 6/48", message)

    def test_the_published_rnn_is_one_point_per_period_of_the_hidden_panel(self):
        for seed in (1, 2):
            self.write_run(STANDARD.format(seed), interpolation_file(ring()))
            self.write_run(STRONG.format(seed), interpolation_file(ring()))
        self.write_rnn(ring(sign=-1.0))
        figure, message, printed = self.draw()

        hidden, modulated = figure.axes
        self.assertEqual((len(hidden.collections), len(modulated.collections)), (9, 6))
        for column, dots in enumerate(hidden.collections[6:]):
            (x, y), = np.asarray(dots.get_offsets())
            self.assertAlmostEqual(y, -1.0)
            self.assertAlmostEqual(x, column + 0.3)             # right of the two settings
        # The zero line and the medians of the two settings: none for one network.
        self.assertEqual((len(hidden.lines), len(modulated.lines)), (7, 7))
        label = paper._TWOTASK_RING_RNN[0]
        self.assertIn(f"{label} n=1, unconverged points Stimulus 0/16", message)
        self.assertNotIn(f"Modulated synapses, {label}", message)
        self.assertNotIn("left out", printed)

    def test_a_setting_without_solved_runs_skips_the_figure(self):
        self.write_run(STANDARD.format(1), interpolation_file(ring()))
        figure, _, printed = self.draw()
        self.assertIsNone(figure)
        self.assertIn("Skipped", printed)

    def test_the_alpha_figure_reads_the_strong_penalty_run(self):
        for name in (STANDARD.format(1), STRONG.format(1)):
            self.write_run(name, {"run": name})
            for rule in ("delaygo", "delayanti"):
                (paper.TWOTASKS_DIR / name / f"fixed_points_grad_{name}_{rule}.pkl").touch()
        renderer = Mock()
        with patch.object(paper, "_render_interp_alpha_fp_2d", renderer), \
                patch.object(paper, "_twotask_shared_fp_bases") as bases:
            bases.return_value = dict.fromkeys(("fixed_M", "fixed_WM", "fixed_hidden"), "basis")
            paper.plot_two_task_interp_alpha_fixed_points_2d_strong_activity_penalty()
            stem = "twotask_interp_alpha_fixed_points_2d_strong_activity_penalty_seed1"
            self.assertEqual([call.args[2].name for call in renderer.call_args_list],
                             [f"{stem}_emodulation.png", f"{stem}_hidden.png"])
            for call in renderer.call_args_list:
                self.assertEqual(call.args[0], {"run": STRONG.format(1)})
            for _, path in bases.call_args.args[0]:
                self.assertEqual(path.parent.name, STRONG.format(1))

            renderer.reset_mock()
            paper.plot_two_task_interp_alpha_fixed_points_2d()  # still the configured run
            self.assertEqual(renderer.call_count, 3)
            self.assertEqual(renderer.call_args.args[0], {"run": STANDARD.format(1)})


if __name__ == "__main__":
    unittest.main()
