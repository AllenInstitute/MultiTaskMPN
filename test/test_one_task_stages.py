"""The single-task scripts save networks, not states: one_task.py writes the
final checkpoint and the snapshot of every monitored training stage, and
one_task_analysis.py draws the test trials and recomputes the states
(core/stage_snapshots.py, core/evaluation_trials.py). Runs saved with the
states themselves are converted by one_task/migrate_one_task_traces.py."""

import copy
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import _bootstrap  # noqa: F401
import numpy as np
import torch

import evaluation_trials
import mpn
import stage_snapshots

N_INPUT = 6
N_HIDDEN = 5
TRACE_KEYS = ("M1", "hidden1", "b1", "input1")


def _tiny_network(seed=0, eta_train=True):
    """A real one-layer MPN with random weights and its parameter dict."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net_params = {
        "n_neurons": [N_INPUT, N_HIDDEN, 2], "linear_embed": 4, "input_layer_add": True,
        "input_layer_add_trainable": True, "input_layer_bias": False, "output_bias": False,
        "activation": "tanh", "output_matrix": "", "loss_type": "MSE", "acc_measure": "angle",
        "dt": 40,
        "ml_params": {"bias": True, "mp_type": "mult", "m_update_type": "hebb_assoc",
                      "eta_type": "scalar", "eta_train": eta_train, "lam_type": "scalar",
                      "m_time_scale": 400, "lam_train": False, "W_freeze": False,
                      "m_bounds": [-1.0, 1.0]},
    }
    with patch("builtins.print"):
        model = mpn.DeepMultiPlasticNet(net_params, verbose=False, forzihan=True)
    model.eval()
    return model, net_params


def _write_trace_run(out_dir, aname, etas, eta_train=True, input_scale=1.0):
    """A run as one_task.py used to save it: the final checkpoint and a trace
    file with the states of three training stages (each with its own weights
    and eta). Returns the state_dict of every stage."""
    model, net_params = _tiny_network(eta_train=eta_train)
    rng = np.random.default_rng(5)
    inputs = (input_scale * rng.normal(size=(7, 9, N_INPUT))).astype(np.float32)
    trained = ("W_output", "W_initial_linear.weight", "mp_layer1.W", "mp_layer1.b")

    stage_states, traces, outputs = [], {key: [] for key in TRACE_KEYS}, None
    for stage, eta in enumerate(etas):
        state = {k: v.clone() for k, v in model.state_dict().items()}
        for name in trained:
            state[name] = state[name] + 0.05 * stage * torch.randn_like(state[name])
        state["mp_layer1.eta"] = torch.tensor(eta, dtype=state["mp_layer1.eta"].dtype)
        model.load_state_dict(state)
        outputs, states = stage_snapshots.record_states(model, inputs)
        for key in TRACE_KEYS:
            traces[key].append(states[key])
        stage_states.append(state)

    torch.save({"state_dict": stage_states[-1], "net_params": net_params},
               out_dir / f"savednet_{aname}.pt")
    np.savez(
        out_dir / f"param_{aname}_result.npz",
        Ms_orig_stages=np.stack(traces["M1"]), hs_stages=np.stack(traces["hidden1"]),
        bs_stages=np.stack(traces["b1"]), xs_stages=np.stack(traces["input1"]),
        Wall_stages=np.stack([s["mp_layer1.W"].numpy() for s in stage_states]),
        Woutput_stages=np.stack([s["W_output"].numpy() for s in stage_states]),
        Winput_stages=np.stack([s["W_initial_linear.weight"].numpy() for s in stage_states]),
        test_input_np=inputs, test_output_np=np.zeros((7, 9, 2), dtype=np.float32),
        net_out_final=outputs, labels=np.arange(7).reshape(-1, 1),
        counter_lst=np.array([0, 1, 8]), loss_lst=np.array([0.3, 0.2, 0.1]),
        acc_lst=np.array([0.1, 0.5, 0.9]),
        net_hist=np.array({"train_acc": np.array([0.1, 0.5, 0.9])}, dtype=object),
        all_breaks=np.array([[2, 5, 7, 9]], dtype=object),
        response_start=7, stimulus_start=2, stimulus_end=5)
    return stage_states


class TraceMigrationTests(unittest.TestCase):
    """migrate_one_task_traces rebuilds the network of each stage from a
    trace file, inside a temporary directory."""

    def setUp(self):
        from one_task import migrate_one_task_traces as migration

        self.migration = migration
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out_dir = Path(tmp.name) / "onetask"
        self.out_dir.mkdir()
        patcher = patch.object(migration, "OUT_DIR", self.out_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _migrate(self, aname, **kwargs):
        with patch("builtins.print"):
            return self.migration.migrate(aname, **kwargs)

    def test_learned_eta_is_recovered_for_every_stage(self):
        etas = [1.0, 0.8, 1.3]
        stage_states = _write_trace_run(self.out_dir, "run_seed1", etas)
        self.assertTrue(self._migrate("run_seed1"))
        stages = stage_snapshots.load_stages(
            stage_snapshots.stages_path(self.out_dir, "run_seed1"))

        self.assertEqual(stages["counters"], [0, 1, 8])
        self.assertEqual(stages["source"], "traces")
        for eta, saved, rebuilt in zip(etas, stage_states, stages["state_dicts"]):
            self.assertAlmostEqual(float(rebuilt["mp_layer1.eta"]), eta, places=5)
            for name in ("W_output", "W_initial_linear.weight", "mp_layer1.W", "mp_layer1.b"):
                torch.testing.assert_close(rebuilt[name], saved[name])

    def test_eta_is_recovered_when_the_bounds_clip_the_update(self):
        # Large inputs drive part of the first update to the bounds of M; the
        # clipped entries carry no information on eta and are left out.
        etas = [2.5, 3.0, 2.0]
        _write_trace_run(self.out_dir, "run_seed2", etas, input_scale=4.0)
        with np.load(self.out_dir / "param_run_seed2_result.npz", allow_pickle=True) as data:
            clipped = np.abs(data["Ms_orig_stages"][:, :, 1]) >= 1.0 - 1e-6
        self.assertTrue(clipped.any())
        self.assertTrue(self._migrate("run_seed2"))
        stages = stage_snapshots.load_stages(
            stage_snapshots.stages_path(self.out_dir, "run_seed2"))
        for eta, rebuilt in zip(etas, stages["state_dicts"]):
            self.assertAlmostEqual(float(rebuilt["mp_layer1.eta"]), eta, places=4)

    def test_fixed_eta_keeps_the_checkpoint_value(self):
        _write_trace_run(self.out_dir, "run_seed3", [1.0, 1.0, 1.0], eta_train=False)
        self.assertTrue(self._migrate("run_seed3"))
        stages = stage_snapshots.load_stages(
            stage_snapshots.stages_path(self.out_dir, "run_seed3"))
        self.assertEqual([float(s["mp_layer1.eta"]) for s in stages["state_dicts"]], [1.0] * 3)

    def test_test_set_and_training_curves_are_carried_over(self):
        _write_trace_run(self.out_dir, "run_seed4", [1.0, 0.9, 1.1])
        self._migrate("run_seed4")
        stages = stage_snapshots.load_stages(
            stage_snapshots.stages_path(self.out_dir, "run_seed4"))
        with np.load(self.out_dir / "param_run_seed4_result.npz", allow_pickle=True) as data:
            np.testing.assert_array_equal(stages["test_set"]["input"], data["test_input_np"])
            np.testing.assert_array_equal(stages["test_set"]["labels"], data["labels"])
            np.testing.assert_array_equal(stages["loss_lst"], data["loss_lst"])
            np.testing.assert_array_equal(stages["acc_lst"], data["acc_lst"])
        self.assertEqual(stages["test_set"]["all_breaks"], [[2, 5, 7, 9]])
        self.assertEqual((stages["test_set"]["stimulus_start"],
                          stages["test_set"]["stimulus_end"],
                          stages["test_set"]["response_start"]), (2, 5, 7))
        # The analysis reads the carried test set, not a redrawn one.
        self.assertIs(evaluation_trials.one_task_test_set(None, None, stages),
                      stages["test_set"])

    def test_states_the_networks_cannot_reproduce_write_no_stages_file(self):
        _write_trace_run(self.out_dir, "run_seed5", [1.0, 0.9, 1.1])
        trace_path = self.out_dir / "param_run_seed5_result.npz"
        with np.load(trace_path, allow_pickle=True) as data:
            traces = {key: data[key] for key in data.files}
        traces["hs_stages"] = traces["hs_stages"].copy()
        traces["hs_stages"][1] += 0.05      # states of another network
        np.savez(trace_path, **traces)

        self.assertFalse(self._migrate("run_seed5"))
        self.assertFalse(stage_snapshots.stages_path(self.out_dir, "run_seed5").exists())

    def test_existing_stages_file_is_kept_unless_overwritten(self):
        _write_trace_run(self.out_dir, "run_seed6", [1.0, 0.9, 1.1])
        self._migrate("run_seed6")
        stages_file = stage_snapshots.stages_path(self.out_dir, "run_seed6")
        written = stages_file.stat().st_mtime_ns
        os.utime(stages_file, ns=(written - 10 ** 9, written - 10 ** 9))

        self.assertTrue(self._migrate("run_seed6"))
        self.assertEqual(stages_file.stat().st_mtime_ns, written - 10 ** 9)
        self.assertTrue(self._migrate("run_seed6", overwrite=True))
        self.assertGreater(stages_file.stat().st_mtime_ns, written - 10 ** 9)

    def test_migration_leaves_the_checkpoint_and_trace_file_untouched(self):
        _write_trace_run(self.out_dir, "run_seed7", [1.0, 0.9, 1.1])
        before = {p.name: p.read_bytes() for p in self.out_dir.iterdir()}
        self._migrate("run_seed7")
        for name, content in before.items():
            self.assertEqual((self.out_dir / name).read_bytes(), content, name)


class OneTaskRunTests(unittest.TestCase):
    """One small single-task network trained by one_task.run_trial and
    analyzed by one_task_analysis.main, entirely inside a temporary
    directory."""

    @classmethod
    def setUpClass(cls):
        cls._cwd = os.getcwd()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.addClassCleanup(os.chdir, cls._cwd)
        # Both scripts write to paths relative to the working directory, and
        # one_task.py creates its output folder when imported.
        os.chdir(cls._tmp.name)
        from one_task import one_task as training
        from one_task import one_task_analysis as analysis

        cls.analysis = analysis
        cls.root = Path(cls._tmp.name)
        cls.out_dir = cls.root / "onetask"
        cls.data_dir = cls.root / "onetask_data"
        real_params = training.current_basic_params

        def small_params(hyp_dict):
            task_params, train_params, net_params = real_params(hyp_dict)
            train_params.update(n_datasets=10, n_batches=16, batch_size=16)
            net_params.update(n_neurons=[1, 12, 1], linear_embed=12, cuda=False)
            return task_params, train_params, net_params

        with patch.object(training, "current_basic_params", small_params), \
                patch.object(training, "OUT_DIR", cls.out_dir), \
                patch("builtins.print"):
            cls.aname = training.run_trial(7)
        cls.training_files = sorted(p.name for p in cls.out_dir.iterdir())
        cls.checkpoint = torch.load(cls.out_dir / f"savednet_{cls.aname}.pt",
                                    map_location="cpu", weights_only=False)
        cls.stages = stage_snapshots.load_stages(
            stage_snapshots.stages_path(cls.out_dir, cls.aname))

        with patch.object(analysis, "ONETASK_DIR", cls.out_dir), \
                patch.object(analysis, "ONETASK_DATA_DIR", cls.data_dir), \
                patch("builtins.print"):
            analysis.main(cls.aname, run_fixed_points=False)
        cls.save_dir = cls.out_dir / cls.aname

    def _pickle(self, prefix):
        with open(self.save_dir / f"{prefix}_{self.aname}.pkl", "rb") as f:
            return pickle.load(f)

    def _test_set(self):
        return evaluation_trials.one_task_test_set(
            self.checkpoint["task_params"], self.checkpoint["train_params"], self.stages)

    def test_training_writes_networks_and_no_states(self):
        self.assertEqual(self.training_files, sorted([
            f"savednet_{self.aname}.pt", f"stages_{self.aname}.pt",
            f"param_{self.aname}_param.json"]))
        self.assertEqual(self.checkpoint["seed"], 7)
        self.assertIn("seed", self.checkpoint["task_params"]["hp"])

    def test_one_snapshot_per_monitored_stage(self):
        # Datasets 0, 1 and 8 (powers of the record frequency) and the last one.
        self.assertEqual(self.stages["counters"], [0, 1, 8, 9])
        self.assertEqual(len(self.stages["state_dicts"]), 4)
        self.assertEqual(len(self.stages["loss_lst"]), 4)
        self.assertEqual(len(self.stages["acc_lst"]), 4)
        self.assertNotIn("test_set", self.stages)
        first, last = self.stages["state_dicts"][0], self.stages["state_dicts"][-1]
        self.assertFalse(torch.equal(first["mp_layer1.W"], last["mp_layer1.W"]))

    def test_test_set_is_drawn_from_the_task_seed(self):
        first, second = self._test_set(), self._test_set()
        n_trials = self.checkpoint["train_params"]["valid_n_batch"]
        self.assertEqual(first["input"].shape[0], n_trials)
        self.assertEqual(first["labels"].shape, (n_trials, 1))
        np.testing.assert_array_equal(first["input"], second["input"])
        np.testing.assert_array_equal(first["labels"], second["labels"])

        other_params = dict(self.checkpoint["task_params"])
        other_params["hp"] = dict(other_params["hp"], seed=other_params["hp"]["seed"] + 1)
        other = evaluation_trials.one_task_test_set(
            other_params, self.checkpoint["train_params"], self.stages)
        self.assertFalse(np.array_equal(first["labels"], other["labels"]))

    def test_period_boundaries_follow_the_trial(self):
        test_set = self._test_set()
        n_steps = test_set["input"].shape[1]
        breaks = test_set["all_breaks"]
        self.assertEqual(len(breaks), 1)
        self.assertEqual(breaks[0], sorted(breaks[0]))
        self.assertEqual(breaks[0][-1], n_steps)
        self.assertEqual((test_set["stimulus_start"], test_set["stimulus_end"],
                          test_set["response_start"]), tuple(breaks[0][:3]))
        # The fixation input (channel 0) is on until the response starts.
        fixation = test_set["input"][0, :, 0]
        self.assertTrue((fixation[:test_set["response_start"]] > 0.5).all())
        self.assertTrue((fixation[test_set["response_start"]:] < 0.5).all())

    def test_example_trial_is_the_last_snapshot_on_the_test_set(self):
        example = self._pickle("example_trial")
        net = self.analysis._rebuild_net(self.checkpoint["net_params"])
        net.load_state_dict(self.stages["state_dicts"][-1])
        net.eval()
        outputs, _ = stage_snapshots.record_states(net, self._test_set()["input"], keys=())
        np.testing.assert_allclose(example["net_output"], outputs[0], atol=1e-5)

    def test_analysis_writes_its_pickles(self):
        for prefix in ("example_trial", "show", "cancel", "modulation_heatmap",
                       "h_pca_fulltrial", "m_pca_fulltrial", "long_fixed_points",
                       "d_combine", "modulation_magnitude"):
            self.assertTrue((self.save_dir / f"{prefix}_{self.aname}.pkl").exists(), prefix)

    def test_long_period_trials_are_the_same_at_every_analysis(self):
        first = self._pickle("long_fixed_points")
        with (self.out_dir / f"param_{self.aname}_param.json").open() as f:
            import json
            cfg = json.load(f)
        with tempfile.TemporaryDirectory(dir=self.root) as again, \
                patch.object(self.analysis, "ONETASK_DIR", self.out_dir), \
                patch("builtins.print"):
            self.analysis.long_period_fixed_points(
                self.aname, Path(again), cfg, self.checkpoint["seed"],
                run_fixed_points=False)
            with open(Path(again) / f"long_fixed_points_{self.aname}.pkl", "rb") as f:
                second = pickle.load(f)
        for rep in first["data"]:
            for period in first["data"][rep]:
                np.testing.assert_allclose(first["data"][rep][period]["proj"],
                                           second["data"][rep][period]["proj"], atol=1e-5)

    def test_analysis_keeps_the_training_files(self):
        self.assertEqual(sorted(p.name for p in self.out_dir.iterdir() if p.is_file()),
                         self.training_files)

    def test_settle_and_plateau_options_reach_the_solver(self):
        """--fp-settle-ms and --fp-plateau-window are the gradient solver's
        settle_ms and plateau_window. Without a value the settle time follows
        the run's modulation time constant (400 ms here: none); the plateau
        stop is off."""
        with (self.out_dir / f"param_{self.aname}_param.json").open() as f:
            import json
            cfg = json.load(f)
        self.assertEqual(cfg["net_params"]["ml_params"]["m_time_scale"], 400)
        slow_cfg = copy.deepcopy(cfg)
        slow_cfg["net_params"]["ml_params"]["m_time_scale"] = 4000
        for run_cfg, options, expected in (
                (cfg, {}, (0.0, 0)),
                (cfg, {"fp_settle_ms": 100000.0, "fp_plateau_window": 5000}, (100000.0, 5000)),
                (slow_cfg, {}, (100000.0, 0)),
                (slow_cfg, {"fp_settle_ms": 0.0}, (0.0, 0))):
            with self.subTest(options=options), \
                    tempfile.TemporaryDirectory(dir=self.root) as folder, \
                    patch.object(self.analysis, "ONETASK_DIR", self.out_dir), \
                    patch.object(self.analysis, "solve_period_modulation_fixed_points") as solve, \
                    patch.object(self.analysis, "export_fixed_point_pca"), \
                    patch("builtins.print"):
                self.analysis.long_period_fixed_points(
                    self.aname, Path(folder), run_cfg, self.checkpoint["seed"], **options)
                solve.assert_called_once()
                self.assertEqual((solve.call_args.kwargs["settle_ms"],
                                  solve.call_args.kwargs["plateau_window"]), expected)

    def test_a_run_without_a_default_settle_time_keeps_its_folder(self):
        """A full analysis clears the run's folder first. A run whose time
        constant has no default settle time stops before that."""
        before = sorted(p.name for p in self.save_dir.iterdir())
        self.assertTrue(before)
        with patch.object(self.analysis, "ONETASK_DIR", self.out_dir), \
                patch.object(self.analysis, "ONETASK_DATA_DIR", self.data_dir), \
                patch.object(self.analysis, "resolve_settle_ms",
                             side_effect=ValueError("no default")) as resolve, \
                patch("builtins.print"), \
                self.assertRaisesRegex(ValueError, "no default"):
            self.analysis.main(self.aname, run_fixed_points=True)
        resolve.assert_called_once_with(None, 400)
        self.assertEqual(sorted(p.name for p in self.save_dir.iterdir()), before)


if __name__ == "__main__":
    unittest.main()
