"""The settle option of the dense fixed-point solver (core/grad_fixed_points.py).

With `settle_ms` the network is run on a probe's held input, starting at the
recorded end-of-period modulation, and the optimizer starts where that
arrives. It applies to the probes seeded from a recorded period state only,
is off by default, and skips Adam where the settled states already meet the
convergence criterion. The analysis scripts give the solver the value of the
run's modulation time constant when they are given none (`resolve_settle_ms`)."""

import ast
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn as nn

import grad_fixed_points
import mpn

REPO_ROOT = Path(__file__).resolve().parents[1]
N_INPUT = 6
N_ANGLES = 4
DT_MS = 40
# Step windows of the synthetic trial: Context, Stimulus, Memory, Response.
PERIOD_WIN = {"longfixation": (0, 3), "longstimulus": (3, 6),
              "longdelay": (6, 9), "longresponse": (9, 12)}
PERIOD_SEEDED = ("longfixation", "longstimulus", "longdelay", "longresponse",
                 "longfixation_memseed")


class _HalfwayLayer(nn.Module):
    """The attributes the fixed-point wrapper reads from a plastic layer."""

    def __init__(self):
        super().__init__()
        self.lam = torch.tensor(0.5)
        self.lam_type = "scalar"
        self.M = torch.zeros(1, 1, 2)
        self.M_pre = torch.zeros(1, 1, 2)

    def build_M_parameter(self, value, value_type):
        return value


class _HalfwayNet(nn.Module):
    """F(M; x) = 0.5 M + 0.5 x: every step halves the distance to x."""

    def __init__(self):
        super().__init__()
        self.mp_layers = nn.ModuleList([_HalfwayLayer()])

    def network_step(self, inputs, run_mode="minimal"):
        layer = self.mp_layers[0]
        layer.M = 0.5 * layer.M + 0.5 * inputs.reshape(inputs.shape[0], 1, 2)


def _tiny_network(seed=0, hidden=5):
    """A real one-layer MPN with random weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net_params = {
        "n_neurons": [N_INPUT, hidden, 2], "linear_embed": 4, "input_layer_add": True,
        "input_layer_add_trainable": True, "input_layer_bias": False, "output_bias": False,
        "activation": "tanh", "output_matrix": "", "loss_type": "MSE", "acc_measure": "angle",
        "dt": DT_MS,
        "ml_params": {"bias": True, "mp_type": "mult", "m_update_type": "hebb_assoc",
                      "eta_type": "scalar", "eta_train": False, "lam_type": "scalar",
                      "m_time_scale": 400, "lam_train": False, "W_freeze": False,
                      "m_bounds": [-1.0, 1.0]},
    }
    with patch("builtins.print"):
        model = mpn.DeepMultiPlasticNet(net_params, verbose=False, forzihan=True)
    model.eval()
    return model


def _template(*args, **kwargs):
    """A dense-angle trial in the layout build_dense_stimulus_template returns:
    fixation on channel 0 until the response, the stimulus ring on channels 1
    and 2 during the stimulus window, the rule cue on channel 5 throughout."""
    angles = np.arange(N_ANGLES) * (2 * np.pi / N_ANGLES)
    batch = np.zeros((N_ANGLES, 12, N_INPUT), dtype=np.float32)
    batch[:, :9, 0] = 1.0
    batch[:, :, 5] = 1.0
    start, stop = PERIOD_WIN["longstimulus"]
    batch[:, start:stop, 1] = np.sin(angles)[:, None]
    batch[:, start:stop, 2] = np.cos(angles)[:, None]
    return {"batch": batch, "period_win": dict(PERIOD_WIN),
            "stim": np.arange(N_ANGLES), "angles": angles, "stimulus_angle": angles,
            "stimulus_magnitude": np.ones(N_ANGLES), "stim_channels": (1, 2),
            "task_params": {}}


def _solve(net, folder, **options):
    """Run the solver on the synthetic trial with no optimisation steps unless
    `options` ask for them, and return the pickle it writes."""
    settings = dict(rule="delaygo", out_suffix="_delaygo", layer_index=1, W=None,
                    n_interp=N_ANGLES, steps=0, loss_tol=0, lbfgs_steps=0, n_seeds=1,
                    analyze_stability=False, cross_seed_probes=True,
                    naive_seed_probes=False, traj_seed_probes=True)
    settings.update(options)
    with patch.object(grad_fixed_points, "build_dense_stimulus_template", _template), \
            patch("builtins.print"):
        path = grad_fixed_points.solve_period_modulation_fixed_points(
            "run", Path(folder), net, {"task_params": {"dt": DT_MS}}, "cpu", **settings)
    with open(path, "rb") as f:
        return pickle.load(f)


def _recorded_modulation(net):
    """The modulation the network records on the synthetic trial (angles, T, post, pre)."""
    with torch.no_grad():
        _, _, db = net.iterate_sequence_batch(
            torch.as_tensor(_template()["batch"]), run_mode="track_states")
    return db["M1"].numpy()


def _run_network(net, modulation, held_input, n_steps):
    """`n_steps` steps of the network itself on `held_input` from `modulation`."""
    layer = net.mp_layers[0]
    with torch.no_grad():
        layer.M = torch.as_tensor(modulation, dtype=torch.float)
        for _ in range(n_steps):
            net.network_step(torch.as_tensor(held_input, dtype=torch.float),
                             run_mode="minimal")
        return layer.M.numpy().copy()


class SettleOnHeldInputTests(unittest.TestCase):
    def setUp(self):
        self.net = _HalfwayNet()
        self.held = np.array([[2.0, -4.0], [1.0, 0.5]], dtype=np.float32)
        self.start = np.zeros((2, 1, 2), dtype=np.float32)

    def test_steps_the_network_on_the_held_input(self):
        with patch("builtins.print"):
            settled, residual = grad_fixed_points.settle_on_held_input(
                self.net, self.start, self.held, 3)
        # Three halvings from zero leave 7/8 of the way to the input, and the
        # leak-normalized step (1/8 of the input) is 1/7 of that state.
        np.testing.assert_allclose(settled.reshape(2, 2), 0.875 * self.held, rtol=1e-6)
        np.testing.assert_allclose(residual, [1 / 7, 1 / 7], rtol=1e-5)

    def test_no_steps_returns_the_starting_states(self):
        start = np.array([[[1.0, 3.0]], [[-2.0, 0.5]]], dtype=np.float32)
        with patch("builtins.print"):
            settled, _ = grad_fixed_points.settle_on_held_input(self.net, start, self.held, 0)
        np.testing.assert_array_equal(settled, start)

    def test_the_callers_network_keeps_its_state(self):
        before = self.net.mp_layers[0].M.clone()
        with patch("builtins.print"):
            grad_fixed_points.settle_on_held_input(self.net, self.start, self.held, 5)
        torch.testing.assert_close(self.net.mp_layers[0].M, before)


class SettledSolveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = _tiny_network()
        cls.recorded = _recorded_modulation(cls.net)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        folder = Path(cls._tmp.name)
        (folder / "default").mkdir()
        (folder / "settled").mkdir()
        cls.default = _solve(cls.net, folder / "default")
        cls.settled = _solve(cls.net, folder / "settled", settle_ms=3 * DT_MS)

    def test_probes_solved(self):
        self.assertEqual(
            set(self.default["results"]),
            set(PERIOD_SEEDED) | {"longfixation_trajseed", "longstimulus_trajseed",
                                  "longresponse_trajseed"})

    def test_default_starts_at_the_end_of_the_period(self):
        self.assertEqual(self.default["settle_steps"], 0)
        self.assertEqual(self.default["settle_ms"], 0.0)
        for name in PERIOD_SEEDED:
            entry = self.default["results"][name]
            np.testing.assert_array_equal(entry["init_M"], self.recorded[:, entry["t_seed"]])
            self.assertEqual(entry["settle_steps"], 0)
            self.assertIsNone(entry["settle_rel_step_undamped"])

    def test_settled_solve_starts_where_the_held_input_leads(self):
        self.assertEqual(self.settled["settle_steps"], 3)
        self.assertEqual(self.settled["settle_ms"], 3.0 * DT_MS)
        for name in PERIOD_SEEDED:
            entry = self.settled["results"][name]
            expected = _run_network(
                self.net, self.recorded[:, entry["t_seed"]], entry["const_input"], 3)
            np.testing.assert_allclose(entry["init_M"], expected, atol=1e-6, err_msg=name)
            self.assertFalse(np.allclose(entry["init_M"], self.recorded[:, entry["t_seed"]]))
            self.assertEqual(entry["settle_steps"], 3)

    def test_memory_seed_probe_is_held_on_its_own_input(self):
        entry = self.settled["results"]["longfixation_memseed"]
        self.assertEqual(entry["t_seed"], PERIOD_WIN["longdelay"][1] - 1)
        np.testing.assert_array_equal(
            entry["const_input"], _template()["batch"][:, entry["t_input"]])
        self.assertLess(entry["t_input"], PERIOD_WIN["longfixation"][1])

    def test_residual_after_settling_is_the_solvers_measure(self):
        # No optimisation step is taken here, so the saved residual of the
        # candidates is the residual of the settled states.
        for name in PERIOD_SEEDED:
            entry = self.settled["results"][name]
            self.assertEqual(entry["settle_rel_step_undamped"].shape, (N_ANGLES,))
            np.testing.assert_allclose(
                entry["settle_rel_step_undamped"], entry["rel_step_undamped"], rtol=1e-4)

    def test_synthesized_seeds_are_not_settled(self):
        for name in ("longfixation_trajseed", "longstimulus_trajseed",
                     "longresponse_trajseed"):
            entry = self.settled["results"][name]
            self.assertEqual(entry["settle_steps"], 0)
            self.assertIsNone(entry["settle_rel_step_undamped"])
            np.testing.assert_array_equal(
                entry["init_M"], self.default["results"][name]["init_M"])

    def test_settle_time_is_rounded_to_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = _solve(self.net, tmp, settle_ms=3 * DT_MS + 10,
                          cross_seed_probes=False, traj_seed_probes=False)
        self.assertEqual(data["settle_steps"], 3)
        self.assertEqual(data["settle_ms"], 3.0 * DT_MS)

    def test_negative_settle_time_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            _solve(self.net, tmp, settle_ms=-DT_MS)


class AdamAfterSettlingTests(unittest.TestCase):
    """Adam's first step moves every entry by the learning rate, so it runs
    only where a settled state is still above the criterion."""

    def _adam_settings(self, residual):
        """(steps, loss_tol) the optimizer receives per solve, in the solver's
        order, when every settled state has the given normalized residual."""
        received = []
        real_solver = grad_fixed_points.find_modulation_fixed_points

        def recording_solver(network, init_M, inputs, **options):
            received.append((options["steps"], options["loss_tol"]))
            return real_solver(network, init_M, inputs, **{**options, "steps": 0})

        def settle(net, init_M, const_input, n_steps, device=None):
            return np.asarray(init_M), np.full(len(init_M), residual)

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(grad_fixed_points, "find_modulation_fixed_points",
                             recording_solver), \
                patch.object(grad_fixed_points, "settle_on_held_input", settle):
            _solve(_tiny_network(), tmp, settle_ms=DT_MS, steps=7, loss_tol=1e-8)
        return received

    def test_adam_is_skipped_where_every_settled_state_converged(self):
        received = self._adam_settings(residual=0.0)
        self.assertEqual(received[:len(PERIOD_SEEDED)], [(0, 0)] * len(PERIOD_SEEDED))
        self.assertEqual(received[len(PERIOD_SEEDED):], [(7, 1e-8)] * 3)

    def test_adam_runs_where_a_settled_state_is_above_the_criterion(self):
        self.assertEqual(self._adam_settings(residual=1.0), [(7, 1e-8)] * 8)


class ResolveSettleMsTests(unittest.TestCase):
    """The settle time of an analysis that is given none follows the network's
    modulation time constant."""

    def test_a_given_value_is_kept(self):
        for given in (0.0, 2500, 100000.0):
            for time_scale in (400, 4000, 1234, None):
                with self.subTest(given=given, time_scale=time_scale):
                    self.assertEqual(
                        grad_fixed_points.resolve_settle_ms(given, time_scale), float(given))

    def test_the_fast_retention_starts_at_the_period_end(self):
        self.assertEqual(grad_fixed_points.resolve_settle_ms(None, 400), 0.0)

    def test_the_slow_retention_starts_from_settled_states(self):
        self.assertEqual(grad_fixed_points.resolve_settle_ms(None, 4000), 100000.0)
        self.assertEqual(grad_fixed_points.resolve_settle_ms(None, 4000.0), 100000.0)

    def test_another_time_constant_needs_a_value(self):
        for time_scale in (2000, 40000, None, "slow"):
            with self.subTest(time_scale=time_scale), \
                    self.assertRaisesRegex(ValueError, "--fp-settle-ms"):
                grad_fixed_points.resolve_settle_ms(None, time_scale)


def _calls(tree, name):
    """Calls of the function `name` in `tree`, in source order."""
    return sorted((node for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and getattr(node.func, "id", "") == name), key=lambda node: node.lineno)


class AnalysisOptionTests(unittest.TestCase):
    """Both analysis scripts pass --fp-settle-ms to the solver; without it they
    take the value of the run's time constant, before the run's folder is
    cleared (read from the source: importing two_task_analysis.py creates its
    output folders)."""

    SCRIPTS = {"two_task": REPO_ROOT / "two_task" / "two_task_analysis.py",
               "one_task": REPO_ROOT / "one_task" / "one_task_analysis.py"}

    @classmethod
    def setUpClass(cls):
        cls.trees = {name: ast.parse(path.read_text()) for name, path in cls.SCRIPTS.items()}

    def _main(self, name):
        return next(node for node in self.trees[name].body
                    if isinstance(node, ast.FunctionDef) and node.name == "main")

    def test_main_follows_the_run_unless_given_a_value(self):
        for name in self.SCRIPTS:
            with self.subTest(script=name):
                main = self._main(name)
                names = [arg.arg for arg in main.args.args]
                default = main.args.defaults[names.index("fp_settle_ms") - len(names)]
                self.assertIsNone(ast.literal_eval(default))
                resolved = _calls(main, "resolve_settle_ms")
                self.assertEqual(len(resolved), 1)
                self.assertEqual(resolved[0].args[0].id, "fp_settle_ms")

    def test_two_task_main_passes_the_value_on(self):
        solves = _calls(self._main("two_task"), "solve_period_modulation_fixed_points")
        self.assertEqual(len(solves), 1)
        passed = {keyword.arg: keyword.value for keyword in solves[0].keywords}
        self.assertEqual(passed["settle_ms"].id, "fp_settle_ms")

    def test_two_task_value_is_settled_before_the_folder_is_cleared(self):
        main = self._main("two_task")
        resolved = _calls(main, "resolve_settle_ms")[0]
        cleared = _calls(main, "clear_analysis_outputs")
        self.assertEqual(len(cleared), 1)
        self.assertLess(resolved.lineno, cleared[0].lineno)

    def test_command_line_option_has_no_fixed_default(self):
        for name in self.SCRIPTS:
            with self.subTest(script=name):
                options = [node for node in ast.walk(self.trees[name])
                           if isinstance(node, ast.Call)
                           and getattr(node.func, "attr", "") == "add_argument"
                           and node.args
                           and ast.literal_eval(node.args[0]) == "--fp-settle-ms"]
                self.assertEqual(len(options), 1)
                settings = {keyword.arg: keyword.value for keyword in options[0].keywords}
                self.assertIsNone(ast.literal_eval(settings["default"]))


if __name__ == "__main__":
    unittest.main()
