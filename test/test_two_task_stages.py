"""The two-task scripts save networks, not states: two_task.py writes the
final checkpoint and the snapshot of every monitored training stage, and
two_task_analysis.py draws the test trials and recomputes the states
(core/stage_snapshots.py, core/evaluation_trials.py)."""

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


def _tiny_network(seed=0, hidden=5):
    """A real one-layer MPN with random weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net_params = {
        "n_neurons": [N_INPUT, hidden, 2], "linear_embed": 4, "input_layer_add": True,
        "input_layer_add_trainable": True, "input_layer_bias": False, "output_bias": False,
        "activation": "tanh", "output_matrix": "", "loss_type": "MSE", "acc_measure": "angle",
        "dt": 40,
        "ml_params": {"bias": True, "mp_type": "mult", "m_update_type": "hebb_assoc",
                      "eta_type": "scalar", "eta_train": False, "lam_type": "scalar",
                      "m_time_scale": 400, "lam_train": False, "W_freeze": False,
                      "m_bounds": [-1.0, 1.0]},
    }
    with patch("builtins.print"):
        model = mpn.DeepMultiPlasticNet(net_params, verbose=False, forzihan=True)
    model.eval()
    return model


class RecordStatesTests(unittest.TestCase):
    def setUp(self):
        self.model = _tiny_network()
        rng = np.random.default_rng(3)
        # 11 trials: two mini-batches of unequal size.
        self.inputs = rng.normal(size=(11, 6, N_INPUT)).astype(np.float32)

    def test_states_equal_one_uninterrupted_run(self):
        with torch.no_grad():
            direct_out, _, direct_db = self.model.iterate_sequence_batch(
                torch.as_tensor(self.inputs), run_mode="track_states")
        outputs, states = stage_snapshots.record_states(self.model, self.inputs)
        np.testing.assert_allclose(outputs, direct_out.numpy(), atol=1e-6)
        self.assertEqual(states["M1"].shape, (11, 6, 5, 4))
        for key in ("M1", "hidden1", "b1", "input1"):
            np.testing.assert_allclose(states[key], direct_db[key].numpy(), atol=1e-6)

    def test_keys_select_the_states_kept(self):
        full_out, _ = stage_snapshots.record_states(self.model, self.inputs)
        hidden_out, hidden_only = stage_snapshots.record_states(
            self.model, self.inputs, keys=("hidden1",))
        self.assertEqual(list(hidden_only), ["hidden1"])
        np.testing.assert_array_equal(hidden_out, full_out)

        out_only, no_states = stage_snapshots.record_states(self.model, self.inputs, keys=())
        self.assertEqual(no_states, {})
        np.testing.assert_allclose(out_only, full_out, atol=1e-6)

    def test_repeated_calls_start_from_the_initial_modulation(self):
        first = stage_snapshots.record_states(self.model, self.inputs)[1]["M1"]
        second = stage_snapshots.record_states(self.model, self.inputs)[1]["M1"]
        np.testing.assert_array_equal(first, second)


class StageFileTests(unittest.TestCase):
    def test_round_trip_keeps_snapshots_and_extra_entries(self):
        model = _tiny_network()
        snapshots = [{k: v.clone() for k, v in model.state_dict().items()} for _ in range(2)]
        snapshots[1]["W_output"] += 1.0
        with tempfile.TemporaryDirectory() as tmp:
            path = stage_snapshots.stages_path(Path(tmp), "run_seed1")
            self.assertEqual(path.name, "stages_run_seed1.pt")
            stage_snapshots.save_stages(path, [0, 32], snapshots, source="bundle")
            stages = stage_snapshots.load_stages(path)
        self.assertEqual(stages["counters"], [0, 32])
        self.assertEqual(stages["source"], "bundle")
        for saved, loaded in zip(snapshots, stages["state_dicts"]):
            self.assertEqual(set(saved), set(loaded))
            torch.testing.assert_close(loaded["W_output"], saved["W_output"])

    def test_counter_and_snapshot_counts_must_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                stage_snapshots.save_stages(Path(tmp) / "stages_x.pt", [0, 1], [{}])


class TwoTaskRunTests(unittest.TestCase):
    """One small two-task network trained by two_task.run_trial and analyzed
    by two_task_analysis.main, entirely inside a temporary directory."""

    @classmethod
    def setUpClass(cls):
        cls._cwd = os.getcwd()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.addClassCleanup(os.chdir, cls._cwd)
        # Both scripts write to paths relative to the working directory, and
        # two_task.py creates its output folder when imported.
        os.chdir(cls._tmp.name)
        from two_task import two_task as training
        from two_task import two_task_analysis as analysis

        cls.root = Path(cls._tmp.name)
        cls.out_dir = cls.root / "twotasks"
        real_params = training.current_basic_params

        def small_params(hyp_dict):
            task_params, train_params, net_params = real_params(hyp_dict)
            train_params.update(n_datasets=3, n_batches=16, batch_size=16)
            net_params.update(n_neurons=[1, 12, 1], linear_embed=12, cuda=False)
            return task_params, train_params, net_params

        with patch.object(training, "current_basic_params", small_params), \
                patch.object(training, "OUT_DIR", cls.out_dir), \
                patch("builtins.print"):
            cls.aname = training.run_trial(7)
        cls.run_dir = cls.out_dir / cls.aname
        cls.training_files = sorted(p.name for p in cls.run_dir.iterdir())
        cls.checkpoint = torch.load(cls.run_dir / f"savednet_{cls.aname}.pt",
                                    map_location="cpu", weights_only=False)
        cls.stages = stage_snapshots.load_stages(
            stage_snapshots.stages_path(cls.run_dir, cls.aname))

        with patch.object(analysis, "OUT_DIR", cls.out_dir), \
                patch.object(analysis, "DATA_DIR", cls.root / "twotasks_data"), \
                patch("builtins.print"):
            analysis.main(cls.aname, run_fixed_points=False)

    def test_training_writes_networks_and_no_states(self):
        self.assertEqual(self.training_files, sorted([
            f"savednet_{self.aname}.pt", f"stages_{self.aname}.pt",
            f"param_{self.aname}_param.json", "loss_delaygofamily_seed7_reg1e3+hidden200.png"]))
        self.assertEqual(self.checkpoint["seed"], 7)
        self.assertIn("seed", self.checkpoint["task_params"]["hp"])

    def test_one_snapshot_per_monitored_stage(self):
        # Datasets 0 and 1 (powers of the record frequency) and the last one.
        self.assertEqual(self.stages["counters"], [0, 1, 2])
        self.assertEqual(len(self.stages["state_dicts"]), 3)
        self.assertEqual(len(self.stages["loss_lst"]), 3)
        self.assertEqual(len(self.stages["acc_lst"]), 3)
        self.assertNotIn("test_sets", self.stages)
        final = self.checkpoint["state_dict"]
        for snapshot in self.stages["state_dicts"]:
            self.assertEqual(set(snapshot), set(final))
            self.assertEqual(snapshot["mp_layer1.W"].device.type, "cpu")
        first, last = self.stages["state_dicts"][0], self.stages["state_dicts"][-1]
        self.assertFalse(torch.equal(first["mp_layer1.W"], last["mp_layer1.W"]))
        # The last snapshot precedes the update of the last dataset.
        self.assertFalse(torch.equal(last["mp_layer1.W"], final["mp_layer1.W"]))

    def test_test_sets_are_redrawn_identically_from_the_task_seed(self):
        task_params = self.checkpoint["task_params"]
        seed = task_params["hp"]["seed"]
        rng_before = task_params["hp"]["rng"].get_state()[1].copy()
        first = evaluation_trials.build_two_task_test_sets(task_params, 60, seed)
        second = evaluation_trials.build_two_task_test_sets(task_params, 60, seed)
        np.testing.assert_array_equal(task_params["hp"]["rng"].get_state()[1], rng_before)
        self.assertEqual(tuple(first), evaluation_trials.VARIANTS)
        for variant in evaluation_trials.VARIANTS:
            for key in ("input", "output", "mask", "task", "label_task_comb"):
                np.testing.assert_array_equal(first[variant][key], second[variant][key])
        other = evaluation_trials.build_two_task_test_sets(task_params, 60, seed + 1)
        self.assertFalse(
            first["normal"]["input"].shape == other["normal"]["input"].shape
            and np.array_equal(first["normal"]["input"], other["normal"]["input"]))

    def test_test_sets_hold_both_rules_on_one_timeline(self):
        task_params = self.checkpoint["task_params"]
        sets = evaluation_trials.build_two_task_test_sets(
            task_params, 60, task_params["hp"]["seed"])
        normal_steps = sets["normal"]["input"].shape[1]
        for variant, test_set in sets.items():
            self.assertEqual(test_set["input"].shape[0], 120)
            np.testing.assert_array_equal(test_set["task"], np.repeat([0, 1], 60))
            np.testing.assert_array_equal(test_set["label_task_comb"][:, 1], test_set["task"])
            # The fixation input (channel 0) drops at the response onset.
            onset = (test_set["input"][:, :, 0] < 0.5).argmax(axis=1)
            self.assertEqual(len(set(onset.tolist())), 1, variant)
            if variant != "normal":
                self.assertGreater(test_set["input"].shape[1], normal_steps)

    def test_stored_test_sets_take_precedence(self):
        stored = {"normal": {"input": np.zeros((2, 3, 7))}}
        chosen = evaluation_trials.two_task_test_sets(
            self.checkpoint["task_params"], self.checkpoint["train_params"],
            {"test_sets": stored})
        self.assertIs(chosen, stored)

    def test_analysis_recomputes_the_stage_curves_and_final_states(self):
        with open(self.run_dir / f"attractor_first_{self.aname}.pkl", "rb") as f:
            attractor = pickle.load(f)
        over_learning = attractor["over_learning_hidden"]
        # Dataset index * epochs per dataset + 1 (stage 0 stays on a log axis).
        self.assertEqual(over_learning["counter_lst"], [1.0, 2.0, 3.0])
        self.assertEqual(np.asarray(over_learning["mean"]).shape, (4, 3))
        self.assertTrue(np.isfinite(np.asarray(over_learning["mean"])).all())

        with open(self.run_dir / "d_combine_delaygofamily_seed7_reg1e3+hidden200.pkl", "rb") as f:
            d_combine = pickle.load(f)
        self.assertTrue(d_combine)
        with open(self.run_dir / "w_gram_matrix_seed7_reg1e3+hidden200.pkl", "rb") as f:
            gram = pickle.load(f)
        self.assertEqual(gram["grams_all"].shape, (3, 7, 7))
        w_in = self.checkpoint["state_dict"]["W_initial_linear.weight"].numpy()
        np.testing.assert_allclose(gram["gram_final"], w_in.T @ w_in, rtol=1e-5)

    def test_analysis_writes_the_variance_partition_of_the_trial_states(self):
        import trial_variance_partition
        path = self.run_dir / f"variance_partition_{self.aname}.pkl"
        with open(path, "rb") as f:
            saved = pickle.load(f)
        for network in ("shares_pct", "untrained_shares_pct"):
            for representation in ("hidden", "w_modulation"):
                shares = saved[network][representation]
                self.assertEqual(tuple(shares), trial_variance_partition.MARGINALIZATIONS)
                self.assertAlmostEqual(sum(shares.values()), 100.0, places=3)
        # The periods are those of the test trials: the stimulus is on in the
        # Stimulus period only and the fixation input drops at the Response.
        inputs = evaluation_trials.two_task_test_sets(
            self.checkpoint["task_params"], self.checkpoint["train_params"],
            self.stages)["normal"]["input"]
        windows = saved["period_windows"]
        self.assertEqual(tuple(windows), trial_variance_partition.PERIODS)
        stimulus_on = np.abs(inputs[:, :, 1:5]).max(axis=(0, 2)) > 0
        np.testing.assert_array_equal(np.flatnonzero(stimulus_on),
                                      np.arange(*windows["Stimulus"]))
        np.testing.assert_array_equal(np.flatnonzero(inputs[0, :, 0] < 0.5),
                                      np.arange(*windows["Response"]))
        self.assertEqual(windows["Response"][1], inputs.shape[1])
        for network in ("period_shares_pct", "untrained_period_shares_pct"):
            for period in trial_variance_partition.PERIODS:
                for representation in ("hidden", "w_modulation"):
                    self.assertAlmostEqual(sum(saved[network][period][representation].values()),
                                           100.0, places=3)
        # The untrained network is the first snapshot, not the trained one.
        self.assertNotAlmostEqual(saved["shares_pct"]["hidden"]["s"],
                                  saved["untrained_shares_pct"]["hidden"]["s"], places=3)
        # The stand-alone command records the same states and writes the same file.
        before = path.read_bytes()
        with patch("builtins.print"):
            again = trial_variance_partition.partition_run(self.aname, runs_dir=self.out_dir)
        self.assertEqual(again, path)
        rerun = pickle.loads(path.read_bytes())
        for network in ("shares_pct", "untrained_shares_pct"):
            for representation in ("hidden", "w_modulation"):
                for key, value in pickle.loads(before)[network][representation].items():
                    self.assertAlmostEqual(rerun[network][representation][key], value, places=4)
        self.assertEqual(rerun["period_windows"], windows)
        for period in trial_variance_partition.PERIODS:
            for representation in ("hidden", "w_modulation"):
                self.assertAlmostEqual(rerun["period_variance_pct"][period][representation],
                                       saved["period_variance_pct"][period][representation],
                                       places=4)

    def test_analysis_keeps_the_training_files(self):
        remaining = {p.name for p in self.run_dir.iterdir()}
        self.assertTrue(set(self.training_files) <= remaining)

    def test_clearing_the_analysis_outputs_keeps_every_training_file(self):
        # A full run clears the run folder first. Everything two_task.py wrote
        # must stay, the training curve included: the analysis does not redraw it.
        from two_task import two_task_analysis as analysis
        stale = ["m_pca_ring.png", "view.html",
                 f"fixed_points_grad_{self.aname}_delaygo.pkl"]
        kept = self.training_files + [f"bundle_{self.aname}.pkl"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in kept + stale:
                (folder / name).write_bytes(b"")
            analysis.clear_analysis_outputs(folder, self.aname, f"stages_{self.aname}.pt")
            self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted(kept))


if __name__ == "__main__":
    unittest.main()
