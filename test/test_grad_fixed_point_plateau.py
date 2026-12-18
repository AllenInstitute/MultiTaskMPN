"""The plateau stop of the fixed-point optimizer (core/fixed_point.py).

Adam can be stopped where its loss has stopped falling: when the mean loss of
the last window of steps is not more than a relative tolerance below the mean
of the window before. The stop is off by default, the dense solver
(core/grad_fixed_points.py) applies it to the synthesized-seed probes only,
and two_task_analysis.py turns it on with --fp-plateau-window."""

import ast
import tempfile
import unittest
from unittest.mock import patch

import _bootstrap  # noqa: F401
import numpy as np
import torch.nn as nn

import grad_fixed_points
from fixed_point import find_modulation_fixed_points, loss_plateaued
from test_grad_fixed_point_settle import (PERIOD_SEEDED, REPO_ROOT, _HalfwayLayer,
                                          _HalfwayNet, _solve, _tiny_network)

SYNTHESIZED = ("longfixation_trajseed", "longstimulus_trajseed", "longresponse_trajseed")


class _ShiftNet(nn.Module):
    """F(M; x) = M + 1: no fixed point, and a speed no state lowers."""

    def __init__(self):
        super().__init__()
        self.mp_layers = nn.ModuleList([_HalfwayLayer()])

    def network_step(self, inputs, run_mode="minimal"):
        layer = self.mp_layers[0]
        layer.M = layer.M + 1.0


def _adam_steps(net, **options):
    """Number of Adam steps the optimizer takes from zero states on `net`."""
    held = np.array([[2.0, -4.0], [1.0, 0.5]], dtype=np.float32)
    with patch("builtins.print"):
        _, loss_hist, _ = find_modulation_fixed_points(
            net, np.zeros((2, 1, 2), dtype=np.float32), held, steps=40,
            lbfgs_steps=0, loss_tol=0, **options)
    return len(loss_hist)


class LossPlateauedTests(unittest.TestCase):
    def test_flat_loss_is_a_plateau_after_two_windows(self):
        self.assertTrue(loss_plateaued([1.0] * 10, 5, 1e-4))

    def test_two_full_windows_are_needed(self):
        self.assertFalse(loss_plateaued([1.0] * 5, 5, 1e-4))
        self.assertFalse(loss_plateaued([1.0] * 9, 5, 1e-4))

    def test_checked_at_window_boundaries_only(self):
        self.assertFalse(loss_plateaued([1.0] * 12, 5, 1e-4))
        self.assertTrue(loss_plateaued([1.0] * 15, 5, 1e-4))

    def test_fall_is_measured_against_the_tolerance(self):
        # Window means 1.0 then 0.9: a fall of a tenth.
        falling = [1.0] * 5 + [0.9] * 5
        self.assertFalse(loss_plateaued(falling, 5, 0.05))
        self.assertTrue(loss_plateaued(falling, 5, 0.2))

    def test_only_the_last_two_windows_count(self):
        self.assertTrue(loss_plateaued([5.0] * 5 + [1.0] * 10, 5, 1e-4))
        self.assertFalse(loss_plateaued([1.0] * 10 + [0.5] * 5, 5, 1e-4))

    def test_rising_loss_is_a_plateau(self):
        self.assertTrue(loss_plateaued([1.0] * 5 + [1.1] * 5, 5, 1e-4))

    def test_window_zero_is_off(self):
        self.assertFalse(loss_plateaued([1.0] * 10, 0, 1e-4))


class AdamPlateauStopTests(unittest.TestCase):
    def test_off_by_default(self):
        self.assertEqual(_adam_steps(_ShiftNet()), 40)

    def test_constant_loss_stops_after_two_windows(self):
        self.assertEqual(_adam_steps(_ShiftNet(), plateau_window=5), 10)
        self.assertEqual(_adam_steps(_ShiftNet(), plateau_window=8), 16)

    def test_falling_loss_keeps_running(self):
        # Every window of five steps lowers this loss by about 0.4%.
        self.assertEqual(_adam_steps(_HalfwayNet(), plateau_window=5), 40)

    def test_fall_within_the_tolerance_stops(self):
        self.assertEqual(
            _adam_steps(_HalfwayNet(), plateau_window=5, plateau_rel_tol=0.05), 10)


class SynthesizedProbePlateauTests(unittest.TestCase):
    """The dense solver gives the window to the synthesized-seed probes only."""

    def _received(self, **options):
        """(plateau_window, plateau_rel_tol) the optimizer receives per solve, in
        the solver's order, and the pickle the solver writes."""
        received = []
        real_solver = grad_fixed_points.find_modulation_fixed_points

        def recording_solver(network, init_M, inputs, **settings):
            received.append((settings["plateau_window"], settings["plateau_rel_tol"]))
            return real_solver(network, init_M, inputs, **{**settings, "steps": 0})

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(grad_fixed_points, "find_modulation_fixed_points",
                             recording_solver):
            data = _solve(_tiny_network(), tmp, steps=7, **options)
        return received, data

    def test_off_by_default(self):
        received, data = self._received()
        self.assertEqual([window for window, _ in received], [0] * 8)
        self.assertEqual(data["plateau_window"], 0)

    def test_only_synthesized_seed_probes_receive_the_window(self):
        received, data = self._received(plateau_window=5, plateau_rel_tol=1e-3)
        self.assertEqual([window for window, _ in received[:len(PERIOD_SEEDED)]],
                         [0] * len(PERIOD_SEEDED))
        self.assertEqual(received[len(PERIOD_SEEDED):], [(5, 1e-3)] * len(SYNTHESIZED))
        self.assertEqual(data["plateau_window"], 5)
        self.assertEqual(data["plateau_rel_tol"], 1e-3)

    def test_naive_seed_probes_receive_it_too(self):
        received, data = self._received(plateau_window=5, naive_seed_probes=True)
        synthesized = [name for name, entry in data["results"].items()
                       if not entry["stim_is_stimulus"]]
        self.assertEqual(len(synthesized), 6)
        self.assertEqual([window for window, _ in received[len(PERIOD_SEEDED):]], [5] * 6)

    def test_only_synthesized_seed_probes_stop_on_the_plateau(self):
        # A tolerance of 1 calls any loss a plateau at the second window.
        with tempfile.TemporaryDirectory() as tmp:
            data = _solve(_tiny_network(), tmp, steps=40, plateau_window=5,
                          plateau_rel_tol=1.0)
        for name in PERIOD_SEEDED:
            self.assertEqual(len(data["results"][name]["loss_hist"]), 40, name)
        for name in SYNTHESIZED:
            self.assertEqual(len(data["results"][name]["loss_hist"]), 10, name)

    def test_negative_window_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            _solve(_tiny_network(), tmp, plateau_window=-1)


class TwoTaskAnalysisOptionTests(unittest.TestCase):
    """two_task_analysis.py passes --fp-plateau-window to the solver, 5000 by
    default (read from the source: importing the script creates its output
    folders)."""

    @classmethod
    def setUpClass(cls):
        source = (REPO_ROOT / "two_task" / "two_task_analysis.py").read_text()
        cls.tree = ast.parse(source)
        cls.main = next(node for node in cls.tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "main")

    def test_main_takes_the_option_and_passes_it_on(self):
        names = [arg.arg for arg in self.main.args.args]
        default = self.main.args.defaults[names.index("fp_plateau_window") - len(names)]
        self.assertEqual(ast.literal_eval(default), 5000)
        solves = [node for node in ast.walk(self.main) if isinstance(node, ast.Call)
                  and getattr(node.func, "id", "") == "solve_period_modulation_fixed_points"]
        self.assertEqual(len(solves), 1)
        passed = {keyword.arg: keyword.value for keyword in solves[0].keywords}
        self.assertEqual(passed["plateau_window"].id, "fp_plateau_window")

    def test_command_line_option_reaches_main(self):
        options = [node for node in ast.walk(self.tree) if isinstance(node, ast.Call)
                   and getattr(node.func, "attr", "") == "add_argument"
                   and node.args and ast.literal_eval(node.args[0]) == "--fp-plateau-window"]
        self.assertEqual(len(options), 1)
        settings = {keyword.arg: keyword.value for keyword in options[0].keywords}
        self.assertEqual(ast.literal_eval(settings["default"]), 5000)
        calls = [node for node in ast.walk(self.tree) if isinstance(node, ast.Call)
                 and getattr(node.func, "id", "") == "main"]
        self.assertEqual(len(calls), 1)
        passed = {keyword.arg: keyword.value for keyword in calls[0].keywords}
        self.assertEqual(passed["fp_plateau_window"].attr, "fp_plateau_window")


if __name__ == "__main__":
    unittest.main()
