"""Tests for the standalone sibling-family analysis boundary."""

import contextlib
import io
import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import _bootstrap  # noqa: F401
import mpn_tasks
import numpy as np
import sibling_cohort
import sibling_fixed_point_analysis as sibling
import torch


class SiblingDelayAnalysisTests(unittest.TestCase):
    def test_family_names_expand_to_both_rules(self):
        self.assertEqual(
            sibling.SIBLING_FAMILIES["delaydm1"],
            ("delaydm1", "delaydm2"),
        )
        self.assertEqual(
            sibling.SIBLING_FAMILIES["dmcgo"],
            ("dmcgo", "dmcnogo"),
        )

    def test_run_identifier_matches_existing_convention(self):
        self.assertEqual(
            sibling.build_aname(921, "L21e4"),
            "everything_seed921_L21e4+hidden300+batch128+angle",
        )
        self.assertEqual(sibling.SIBLING_ANALYSIS_DIR, Path("two_in_multiples"))

    def test_cleanup_is_scoped_to_selected_family(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            delay_paths = [
                root / "fixed_points_grad_run_delaydm1.pkl",
                root / "fixed_points_grad_run_delaydm2.pkl",
                root / "delaydm1_delay_pc_projections_run.pkl",
            ]
            retained_paths = [
                root / "fixed_points_grad_run_dmcgo.pkl",
                root / "cluster_info_run.pkl",
            ]
            for path in delay_paths + retained_paths:
                path.touch()

            removed = sibling._clean_stale_sibling_artifacts(
                root, ("delaydm1",))

            self.assertEqual(set(removed), set(delay_paths))
            self.assertTrue(all(not path.exists() for path in delay_paths))
            self.assertTrue(all(path.exists() for path in retained_paths))

    def test_method_cleanup_preserves_the_other_fixed_point_method(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gradient_basis = root / "delaydm1_delay_trajectory_pca_run.pkl"
            gradient = root / "delaydm1_delay_pc_projections_run.pkl"
            endpoint_basis = (
                root
                / "delaydm1_long_delay_endpoint_delay_trajectory_pca_run.pkl"
            )
            legacy_endpoint_basis = (
                root / "delaydm1_delay_trajectory_pca_delaydm1_only_run.pkl"
            )
            endpoint = root / "delaydm1_long_delay_endpoints_run.pkl"
            for path in (gradient_basis, gradient, endpoint_basis, endpoint):
                path.touch()
            with legacy_endpoint_basis.open("wb") as stream:
                pickle.dump(
                    {"pca_strategy": "randomized_candidates"}, stream)

            removed = sibling._clean_stale_sibling_artifacts(
                root, ("delaydm1",), method="long_delay_endpoint")

            self.assertEqual(
                set(removed),
                {endpoint_basis, legacy_endpoint_basis, endpoint})
            self.assertTrue(gradient_basis.exists())
            self.assertTrue(gradient.exists())

    def test_artifact_ownership_covers_both_families(self):
        self.assertTrue(sibling.is_sibling_artifact(
            "fixed_points_grad_run_delaydm2.pkl"))
        self.assertTrue(sibling.is_sibling_artifact(
            "dmcgo_delay_pc_projections_run.pkl"))
        self.assertFalse(sibling.is_sibling_artifact("cluster_info_run.pkl"))

    def test_cli_requires_an_explicit_family(self):
        parser = sibling.build_arg_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([
                "--seed", "921", "--feature", "L21e4",
                "--method", "gradient",
            ])
        args = parser.parse_args([
            "--seed", "921", "--feature", "L21e4",
            "--families", "delaydm1",
            "--method", "long_delay_endpoint",
        ])
        self.assertEqual(args.families, ["delaydm1"])
        self.assertEqual(args.method, "long_delay_endpoint")

    def test_cli_requires_an_explicit_method(self):
        parser = sibling.build_arg_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([
                "--seed", "921", "--feature", "L21e4",
                "--families", "delaydm1",
            ])

    def test_long_delay_endpoint_tracks_only_the_last_delay_frames(self):
        class FakeModel:
            def __init__(self):
                self.calls = []

            def reset_state(self, B=1):
                self.batch_size = B

            def network_step(self, current_input, run_mode="minimal", seq_idx=None):
                self.calls.append((seq_idx, run_mode))
                db = None
                if run_mode == "track_states":
                    db = {
                        "M1": torch.full((self.batch_size, 2, 3), float(seq_idx)),
                        "hidden1": torch.full(
                            (self.batch_size, 2), float(seq_idx + 1)),
                    }
                return None, None, db

        model = FakeModel()
        modulation, hidden, residual, n_settle = (
            sibling._run_to_settled_endpoint(
                model, torch.zeros(4, 9, 5), period_stop=6, layer_index=1,
                leak=0.5, max_settle_steps=0))

        # The last two delay frames give the residual; no settling allowed.
        self.assertEqual(model.calls, [
            (0, "minimal"), (1, "minimal"), (2, "minimal"),
            (3, "minimal"), (4, "track_states"), (5, "track_states"),
        ])
        np.testing.assert_array_equal(modulation, np.full((4, 2, 3), 5.0))
        np.testing.assert_array_equal(hidden, np.full((4, 2), 6.0))
        # ||M5 - M4|| / ||M4|| / leak = (1 / 4) / 0.5.
        np.testing.assert_allclose(residual, np.full(4, 0.5))
        self.assertEqual(n_settle, 0)

    def test_settling_runs_on_the_last_delay_input_until_the_criterion(self):
        class SettlingModel:
            """M approaches 1 as 1 + 0.5 ** seq_idx; hidden is seq_idx."""

            def __init__(self):
                self.inputs = []

            def reset_state(self, B=1):
                self.batch_size = B

            def network_step(self, current_input, run_mode="minimal", seq_idx=None):
                self.inputs.append((seq_idx, float(current_input[0, 0])))
                db = None
                if run_mode == "track_states":
                    db = {
                        "M1": torch.full((self.batch_size, 2, 3),
                                         1.0 + 0.5 ** seq_idx),
                        "hidden1": torch.full(
                            (self.batch_size, 6), float(seq_idx)),
                    }
                return None, None, db

        inputs = torch.arange(6, dtype=torch.float)[None, :, None].repeat(2, 1, 4)
        # With leak 0.5 the residual after step t is 0.5**(t-1) / (1 + 0.5**(t-1)),
        # first at most 1e-2 at t = 8: five settling steps past the last delay
        # step, t = 3.
        model = SettlingModel()
        modulation, hidden, residual, n_settle = (
            sibling._run_to_settled_endpoint(
                model, inputs, period_stop=4, layer_index=1, leak=0.5,
                max_settle_steps=50))
        self.assertEqual(n_settle, 5)
        np.testing.assert_allclose(modulation, np.full((2, 2, 3), 1 + 0.5 ** 8))
        np.testing.assert_array_equal(hidden, np.full((2, 6), 8.0))
        self.assertTrue(np.all(residual <= sibling.DEFAULT_REL_TOL_UNDAMPED))
        # Settling repeats the last delay input (3) at the next sequence indices.
        self.assertEqual(model.inputs[4:], [(t, 3.0) for t in range(4, 9)])

        # The cap stops it early and the residual says so.
        modulation, _, residual, n_settle = sibling._run_to_settled_endpoint(
            SettlingModel(), inputs, period_stop=4, layer_index=1, leak=0.5,
            max_settle_steps=2)
        self.assertEqual(n_settle, 2)
        np.testing.assert_allclose(modulation, np.full((2, 2, 3), 1 + 0.5 ** 5))
        self.assertTrue(np.all(residual > sibling.DEFAULT_REL_TOL_UNDAMPED))

        # The projected trajectory runs from delay onset to the settled end.
        identity = np.eye(6, dtype=np.float32)
        basis = {"representations": {
            key: {"mean": np.zeros(6, dtype=np.float32), "components": identity}
            for key in ("fixed_hidden", "fixed_WM")}}
        modulation, _, trajectories, sample_indices, residual, n_settle = (
            sibling._run_long_period_projected_trajectory(
                SettlingModel(), inputs, 1, 4, 1,
                np.ones((2, 3), dtype=np.float32), basis, leak=0.5,
                max_settle_steps=50, max_samples=20))
        self.assertEqual(n_settle, 5)
        np.testing.assert_array_equal(sample_indices, np.arange(1, 9))
        np.testing.assert_allclose(
            trajectories["fixed_WM"][0, :, 0], 1 + 0.5 ** np.arange(1, 9))
        np.testing.assert_allclose(
            trajectories["fixed_WM"][0, -1, 0], modulation[0, 0, 0])

    def test_long_delay_trajectory_is_projected_during_forward_pass(self):
        class FakeModel:
            def reset_state(self, B=1):
                self.batch_size = B

            def network_step(self, current_input, run_mode="minimal", seq_idx=None):
                db = None
                if run_mode == "track_states":
                    db = {
                        "M1": torch.full(
                            (self.batch_size, 2, 3), float(seq_idx)),
                        "hidden1": torch.full(
                            (self.batch_size, 6), float(seq_idx + 1)),
                    }
                return None, None, db

        identity = np.eye(6, dtype=np.float32)
        basis = {"representations": {
            key: {"mean": np.zeros(6, dtype=np.float32),
                  "components": identity}
            for key in ("fixed_hidden", "fixed_WM")
        }}
        modulation, hidden, trajectories, sample_indices, _, n_settle = (
            sibling._run_long_period_projected_trajectory(
                FakeModel(), torch.zeros(2, 8, 4), 2, 7, 1,
                np.ones((2, 3), dtype=np.float32), basis, leak=1.0,
                max_settle_steps=0, max_samples=3))

        self.assertEqual(n_settle, 0)
        np.testing.assert_array_equal(sample_indices, [2, 4, 6])
        np.testing.assert_array_equal(modulation, np.full((2, 2, 3), 6.0))
        np.testing.assert_array_equal(hidden, np.full((2, 6), 7.0))
        self.assertEqual(trajectories["fixed_hidden"].shape, (2, 3, 6))
        self.assertEqual(trajectories["fixed_WM"].shape, (2, 3, 6))
        np.testing.assert_array_equal(
            trajectories["fixed_hidden"][0, :, 0], [3.0, 5.0, 7.0])
        np.testing.assert_array_equal(
            trajectories["fixed_WM"][0, :, 0], [2.0, 4.0, 6.0])

    def test_normal_delay_streams_small_batches_into_incremental_pca(self):
        class FakeModel:
            acc_measure = "angle"

            def __init__(self):
                self.max_batch = 0

            def reset_state(self, B=1):
                self.batch_size = B
                self.max_batch = max(self.max_batch, B)

            def network_step(self, current_input, run_mode="minimal", seq_idx=None):
                value = current_input[:, :1] + float(seq_idx)
                output = value.repeat(1, 3)
                db = None
                if run_mode == "track_states":
                    db = {
                        "M1": value[:, None, :].repeat(1, 2, 3),
                        "hidden1": value.repeat(1, 6),
                    }
                return output, None, db

            def compute_acc(self, *args, **kwargs):
                return torch.tensor(0.75), None

        n_trials, time_steps = 12, 5
        norm_input = torch.zeros(n_trials, time_steps, 4)
        norm_input[:, :, 0] = torch.arange(n_trials)[:, None]
        norm_output = torch.zeros(n_trials, time_steps, 3)
        norm_mask = torch.ones(n_trials, time_steps, 3)
        norm_task = np.repeat([0, 1], n_trials // 2)
        trials = [SimpleNamespace(epochs={"delay1": (1, 4)}),
                  SimpleNamespace(epochs={"delay1": (1, 4)})]

        with tempfile.TemporaryDirectory() as directory:
            model = FakeModel()
            acc, per_task, preview = sibling.stream_normal_period_analysis(
                "run", Path(directory), "delaydm1",
                ("delaydm1", "delaydm2"), model, torch.device("cpu"),
                norm_input, norm_output, norm_mask, trials, norm_task,
                np.ones((2, 3), dtype=np.float32), gpu_batch_size=4,
                pca_chunk_samples=8, n_components=2)

            self.assertEqual(model.max_batch, 4)
            self.assertEqual(acc, 0.75)
            self.assertEqual(per_task, {"delaydm1": 0.75, "delaydm2": 0.75})
            self.assertEqual(tuple(preview.shape), (4, time_steps, 3))
            with (Path(directory)
                  / "delaydm1_delay_trajectory_pca_run.pkl").open("rb") as stream:
                artifact = pickle.load(stream)
            self.assertEqual(
                artifact["trial_counts"], {"delaydm1": 6, "delaydm2": 6})
            self.assertEqual(artifact["gpu_batch_size"], 4)

        self.assertEqual(sibling.SIBLING_NORMAL_TRIALS_PER_RULE, 100)
        self.assertEqual(sibling.SIBLING_NORMAL_GPU_BATCH_SIZE, 200)

    def test_randomized_pca_strategy_fits_one_seeded_basis(self):
        class FakeModel:
            acc_measure = "angle"

            def reset_state(self, B=1):
                self.batch_size = B

            def network_step(self, current_input, run_mode="minimal", seq_idx=None):
                value = current_input[:, :1] + float(seq_idx)
                db = None
                if run_mode == "track_states":
                    db = {
                        "M1": value[:, None, :].repeat(1, 2, 3),
                        "hidden1": value.repeat(1, 6),
                    }
                return value.repeat(1, 3), None, db

            def compute_acc(self, *args, **kwargs):
                return torch.tensor(0.75), None

        n_trials, time_steps = 12, 5
        norm_input = torch.zeros(n_trials, time_steps, 4)
        norm_input[:, :, 0] = torch.arange(n_trials)[:, None]
        trials = [SimpleNamespace(epochs={"delay1": (1, 4)}),
                  SimpleNamespace(epochs={"delay1": (1, 4)})]
        with tempfile.TemporaryDirectory() as directory:
            sibling.stream_normal_period_analysis(
                "run", Path(directory), "delaydm1",
                ("delaydm1", "delaydm2"), FakeModel(), torch.device("cpu"),
                norm_input, torch.zeros(n_trials, time_steps, 3),
                torch.ones(n_trials, time_steps, 3), trials,
                np.repeat([0, 1], n_trials // 2),
                np.ones((2, 3), dtype=np.float32), gpu_batch_size=4,
                pca_chunk_samples=8, n_components=2,
                pca_strategy="randomized")

            with (Path(directory)
                  / "delaydm1_long_delay_endpoint_delay_trajectory_pca_run.pkl"
                  ).open("rb") as stream:
                artifact = pickle.load(stream)
            self.assertEqual(artifact["version"], 7)
            self.assertEqual(artifact["pca_strategy"], "randomized")
            self.assertNotIn("pca_candidates", artifact)
            for key in ("fixed_hidden", "fixed_WM"):
                record = artifact["representations"][key]
                self.assertEqual(
                    record["method"],
                    "PCA(svd_solver=randomized, random_state="
                    f"{sibling.SIBLING_SETTLED_PCA_SEED})")
                self.assertEqual(record["components"].shape[0], 2)

    def test_aligned_delay_window_validation(self):
        trials = [SimpleNamespace(epochs={"delay1": (4, 12)}),
                  SimpleNamespace(epochs={"delay1": (4, 12)})]
        self.assertEqual(
            sibling._aligned_period_window(("delaydm1", "delaydm2"), trials),
            (4, 12),
        )
        trials[1].epochs["delay1"] = (4, 13)
        with self.assertRaisesRegex(ValueError, "not aligned"):
            sibling._aligned_period_window(("delaydm1", "delaydm2"), trials)

    def test_dmc_category_split_holds_when_top_direction_is_not_drawn(self):
        # Directions 0-3 lie below pi (category 1), 4-7 above. A random DMC
        # draw without direction 7 must still split between 3 and 4.
        stim_idx = np.array([0, 3, 4, 6, 0, 3, 4, 6])
        task_idx = np.repeat([0, 1], 4)
        np.testing.assert_array_equal(
            sibling._dmc_category_labels(task_idx, stim_idx),
            [1, 1, 0, 0, 0, 0, 1, 1])

    def test_long_delay_endpoints_project_into_saved_delay_basis(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            aname = "run"
            family = "delaydm1"
            rules = ("delaydm1", "delaydm2")
            identity = np.eye(6, dtype=np.float32)
            basis = {
                "representations": {
                    key: {
                        "mean": np.zeros(6, dtype=np.float32),
                        "components": identity,
                        "explained_variance_ratio": np.arange(1, 7) / 21,
                    }
                    for key in ("fixed_hidden", "fixed_WM")
                }
            }
            basis_path = (
                root
                / f"{family}_long_delay_endpoint_delay_trajectory_pca_{aname}.pkl"
            )
            with basis_path.open("wb") as stream:
                pickle.dump(basis, stream)

            hidden = np.arange(24, dtype=np.float32).reshape(4, 6)
            effective = (100 + np.arange(24, dtype=np.float32)).reshape(4, 2, 3)
            endpoints = {
                "method": "long_delay_endpoint",
                "task_names": list(rules),
                "delay_window": (3, 103),
                "delay_steps": 100,
                "delay_ms": 4000,
                "task_idx": np.array([0, 0, 1, 1]),
                "condition_idx": np.array([0, 1, 0, 1]),
                "stim_idx": np.array([2, 5, 2, 5]),
                "stimulus_magnitude": np.ones(4),
                "trajectory_basis_scope": "joint",
                "trajectory_sample_indices": np.array([3, 53, 102]),
                "trajectory_delay_steps": np.array([0, 50, 99]),
                "trajectory_time_ms": np.array([0, 2000, 3960]),
                "representations": {
                    "fixed_hidden": hidden,
                    "fixed_WM": effective,
                },
                "projected_trajectories": {
                    "fixed_hidden": np.repeat(hidden[:, None, :], 3, axis=1),
                    "fixed_WM": np.repeat(
                        effective.reshape(4, 1, 6), 3, axis=1),
                },
            }
            endpoint_path = root / f"{family}_long_delay_endpoints_{aname}.pkl"
            with endpoint_path.open("wb") as stream:
                pickle.dump(endpoints, stream)

            with patch.object(sibling, "_save_pc_pair_gallery",
                              return_value=root / "gallery.png"):
                output_path = sibling.save_settled_endpoint_pc_projections(
                    aname, root, family, rules, endpoint_path)

            with output_path.open("rb") as stream:
                projected = pickle.load(stream)
            self.assertEqual(projected["method"], "long_delay_endpoint")
            self.assertEqual(projected["version"], 3)
            self.assertEqual(projected["delay_ms"], 4000)
            np.testing.assert_array_equal(
                projected["representations"]["hidden"]["proj"], hidden)
            np.testing.assert_array_equal(
                projected["representations"]["e_modulation"]["proj"],
                effective.reshape(4, 6))
            np.testing.assert_array_equal(
                projected["representations"]["hidden"]["condition_idx"],
                [0, 1, 0, 1])
            self.assertEqual(
                projected["representations"]["hidden"]["trajectory_proj"].shape,
                (4, 3, 6))
            np.testing.assert_array_equal(
                projected["representations"]["hidden"]["trajectory_time_ms"],
                [0, 2000, 3960])
            # An endpoint cache from before settling ends with the trial's delay.
            self.assertEqual(projected["settle_ms"], 0)
            self.assertEqual(projected["endpoint_delay_ms"], 4000)
            self.assertNotIn("is_fixed", projected["representations"]["hidden"])

            # A settled cache carries its settling time and convergence flags.
            endpoints.update(settle_ms=1200, endpoint_delay_ms=5200,
                             is_fixed=np.array([True, True, False, True]),
                             rel_step_undamped=np.array([1e-3, 2e-3, 0.5, 4e-3]))
            with endpoint_path.open("wb") as stream:
                pickle.dump(endpoints, stream)
            with patch.object(sibling, "_save_pc_pair_gallery",
                              return_value=root / "gallery.png"):
                output_path = sibling.save_settled_endpoint_pc_projections(
                    aname, root, family, rules, endpoint_path)
            with output_path.open("rb") as stream:
                projected = pickle.load(stream)
            self.assertEqual(projected["settle_ms"], 1200)
            self.assertEqual(projected["endpoint_delay_ms"], 5200)
            for plot_name in ("hidden", "e_modulation"):
                np.testing.assert_array_equal(
                    projected["representations"][plot_name]["is_fixed"],
                    [True, True, False, True])


LEVELS = sibling.DELAYDM_FP_STIM_MAGNITUDES


def _aligned_delaydm_trials(n_per_rule):
    """Long-delay DelayDM1 and DelayDM2 trials from one generator state, as
    `generate_trials_wrap(align_periods=True)` draws them: channels are
    fixation, fixation-off, then the modality 1 and modality 2 rings."""
    config = {"dt": 40, "rng": np.random.RandomState(5), "n_eachring": 8,
              "in_out_mode": "low_dim", "fixate_off": True, "n_input": 6,
              "n_output": 3, "loss_type": "lsq", "sigma_x": 0.0, "alpha": 0.2,
              "get_meta": True}
    state = config["rng"].get_state()
    trials = []
    for stim_mod in (1, 2):
        config["rng"].set_state(state)
        trials.append(mpn_tasks.delaydm_(
            config, "random", stim_mod, False, True, "long", "normal",
            "normal", "normal", False, batch_size=n_per_rule,
            balanced_stim1=True))
    inputs = torch.as_tensor(np.concatenate(
        [trial.x.transpose(1, 0, 2) for trial in trials]))
    task_idx = np.repeat([0, 1], n_per_rule)
    stim_idx = np.concatenate([trial.meta["stim1"] for trial in trials])
    return inputs, trials, task_idx, stim_idx


class LongDelayMagnitudeLevelTests(unittest.TestCase):
    RULES = ("delaydm1", "delaydm2")

    def test_delaydm_runs_one_trial_per_direction_and_level(self):
        self.assertEqual(sibling.SIBLING_STIM_MAGNITUDES,
                         {"delaydm1": (0.6, 0.8, 1.0, 1.2, 1.4)})
        self.assertEqual(sibling._long_period_trials_per_rule("delaydm1"), 40)
        self.assertEqual(sibling._long_period_trials_per_rule("dmcgo"),
                         sibling.SIBLING_LONG_PERIOD_TRIALS_PER_RULE)

    def test_levels_overwrite_only_each_rules_stim1_ring(self):
        inputs, trials, task_idx, stim_idx = _aligned_delaydm_trials(40)
        generated = inputs.clone()
        magnitude = sibling._apply_stimulus_magnitudes(
            inputs, trials, self.RULES, task_idx, stim_idx, LEVELS)
        # Aligned siblings: the same direction and level per local trial.
        np.testing.assert_allclose(magnitude[:40], magnitude[40:])
        for task, ring in ((0, (2, 3)), (1, (4, 5))):
            members = task_idx == task
            pairs = {(int(d), float(m)) for d, m in
                     zip(stim_idx[members], magnitude[members])}
            self.assertEqual(pairs, {(d, m) for d in range(8) for m in LEVELS})
            stim_on, stim_off = trials[task].epochs["stim1"]
            # The ring is found from the data, not from the leading fixation
            # channels, which the silent fixation-off channel would miscount.
            self.assertEqual(sibling._stimulus_ring_channels(
                generated[members].numpy(), (0, stim_on), (stim_on, stim_off),
                self.RULES[task]), ring)
            angles = 2 * np.pi * stim_idx[members] / 8
            expected = magnitude[members][:, None] * np.stack(
                [np.sin(angles), np.cos(angles)], axis=1)
            np.testing.assert_allclose(
                inputs[members][:, stim_on:stim_off][:, :, list(ring)].numpy(),
                np.repeat(expected[:, None, :], stim_off - stim_on, axis=1),
                atol=1e-6)
            changed = (inputs[members] != generated[members]).numpy()
            outside = changed.copy()
            outside[:, stim_on:stim_off, ring[0]:ring[1] + 1] = False
            self.assertFalse(outside.any())

    def test_a_ring_that_does_not_hold_the_generated_stimulus_raises(self):
        inputs, trials, task_idx, stim_idx = _aligned_delaydm_trials(40)
        trials[0].meta["stim1_strs"] = trials[0].meta["stim1_strs"] + 0.5
        with self.assertRaisesRegex(ValueError, "do not hold"):
            sibling._apply_stimulus_magnitudes(
                inputs, trials, self.RULES, task_idx, stim_idx, LEVELS)
        # Four trials per direction cannot take five levels.
        inputs, trials, task_idx, stim_idx = _aligned_delaydm_trials(32)
        with self.assertRaisesRegex(ValueError, "magnitude levels"):
            sibling._apply_stimulus_magnitudes(
                inputs, trials, self.RULES, task_idx, stim_idx, LEVELS)


def _memory_config():
    """A two-ring, noise-free generator configuration for the pro / anti
    families (MemoryPro/MemoryAnti, DelayPro/DelayAnti)."""
    return {"dt": 40, "rng": np.random.RandomState(5), "n_eachring": 8,
            "in_out_mode": "low_dim", "fixate_off": True, "n_input": 6,
            "n_output": 3, "loss_type": "lsq", "sigma_x": 0.0, "alpha": 0.2,
            "get_meta": True}


def _aligned_memory_trials(n_per_rule):
    """Long-stimulus MemoryPro and MemoryAnti trials from one generator state,
    as `generate_trials_wrap(align_periods=True)` draws them: one continuous
    random direction per trial, on the modality the generator picks."""
    config = _memory_config()
    state = config["rng"].get_state()
    trials = []
    for anti_response in (False, True):
        config["rng"].set_state(state)
        trials.append(mpn_tasks.delaygo_(
            config, "random", anti_response, False, True, "normal", "normal",
            "long", "normal", False, batch_size=n_per_rule))
    inputs = torch.as_tensor(np.concatenate(
        [trial.x.transpose(1, 0, 2) for trial in trials]))
    return inputs, trials, np.repeat([0, 1], n_per_rule)


class StimulusPeriodFamilyTests(unittest.TestCase):
    """MemoryPro / MemoryAnti, read in the stimulus period."""
    RULES = ("delaygo", "delayanti")

    def test_family_period_and_artifact_names(self):
        self.assertEqual(sibling.SIBLING_FAMILIES["delaygo"], self.RULES)
        self.assertEqual(sibling.SIBLING_FAMILY_PERIOD,
                         {"dmcgo": "delay1", "delaydm1": "delay1", "delaygo": "stim1",
                          "fdgo": "go1"})
        self.assertEqual(set(sibling.SIBLING_FAMILY_PERIOD), set(sibling.SIBLING_FAMILIES))
        self.assertEqual(sibling.settled_endpoint_tag("delaygo"), "long_stimulus_endpoint")
        # The delay families keep the names of their saved caches.
        for family in ("delaydm1", "dmcgo"):
            self.assertEqual(sibling.settled_endpoint_tag(family), "long_delay_endpoint")
        root = Path("root")
        names = {
            ("delaydm1", "gradient"): "delaydm1_delay_trajectory_pca_run.pkl",
            ("delaydm1", "settled_endpoint"):
                "delaydm1_long_delay_endpoint_delay_trajectory_pca_run.pkl",
            ("delaygo", "settled_endpoint"):
                "delaygo_long_stimulus_endpoint_stimulus_trajectory_pca_run.pkl",
        }
        for (family, method), name in names.items():
            self.assertEqual(sibling._period_pca_path(
                root, "run", family, sibling.SIBLING_FAMILIES[family], "joint", method).name,
                name)
        self.assertEqual(sibling._period_pca_path(
            root, "run", "delaygo", self.RULES, "first_task_only", "settled_endpoint").name,
            "delaygo_long_stimulus_endpoint_stimulus_trajectory_pca_delaygo_only_run.pkl")
        self.assertEqual(sibling.SIBLING_CUE_INTERP_BASE_RULES["delaygo"], ("delaygo",))
        # The cohort script names the caches itself (it does not import this
        # module); the two must agree.
        self.assertEqual(sibling_cohort.FAMILIES, sibling.SIBLING_FAMILIES)
        self.assertEqual(sibling_cohort.ENDPOINT_TAGS,
                         {family: sibling.settled_endpoint_tag(family)
                          for family in sibling.SIBLING_FAMILIES})
        self.assertEqual(sibling._long_period_trials_per_rule("delaygo"),
                         sibling.SIBLING_LONG_PERIOD_TRIALS_PER_RULE)
        self.assertEqual(sibling.SIBLING_LONG_PERIOD_TRIALS_PER_RULE % sibling.SIBLING_FP_N_STIM, 0)

    def test_method_names_and_the_delay_only_gradient_method(self):
        self.assertEqual(sibling.SIBLING_METHODS, ("gradient", "settled_endpoint"))
        self.assertEqual(sibling.normalize_method("long_delay_endpoint"), "settled_endpoint")
        self.assertEqual(sibling.normalize_method("settled_endpoint"), "settled_endpoint")
        self.assertEqual(sibling.normalize_method("gradient"), "gradient")
        with self.assertRaisesRegex(ValueError, "unknown sibling method"):
            sibling.normalize_method("long_stimulus_endpoint")
        parser = sibling.build_arg_parser()
        for method in ("settled_endpoint", "long_delay_endpoint"):
            args = parser.parse_args(["--seed", "921", "--feature", "L21e4",
                                      "--families", "delaygo", "--method", method])
            self.assertEqual(args.families, ["delaygo"])
        with patch.object(sibling, "_run_sibling_family_base") as base, \
                self.assertRaisesRegex(ValueError, "delay fixed points only"):
            sibling._run_sibling_family(
                aname="run", save_name="save", save_dir=Path("unused"),
                family="delaygo", method="gradient", model=None, device=None,
                task_params={}, train_params={}, net_params={},
                converted_task_params={}, W_fp=None)
        base.assert_not_called()

    def test_cleanup_of_one_family_leaves_the_others(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stimulus = [root / "delaygo_long_stimulus_endpoints_run.pkl",
                        root / "delaygo_cue_interp_long_stimulus_endpoints_run.pkl",
                        root / "delaygo_run.png"]
            delay = [root / "delaydm1_long_delay_endpoints_run.pkl",
                     root / "dmcgo_long_delay_endpoint_pc_projections_run.pkl"]
            for path in stimulus + delay:
                path.write_bytes(b"x")
            with contextlib.redirect_stdout(io.StringIO()):
                removed = sibling._clean_stale_sibling_artifacts(
                    root, ("delaygo",), method="settled_endpoint")
            self.assertEqual(sorted(removed), sorted(stimulus))
            self.assertTrue(all(path.exists() for path in delay))
            with contextlib.redirect_stdout(io.StringIO()):
                removed = sibling._clean_stale_sibling_artifacts(
                    root, ("delaydm1", "dmcgo"), method="long_delay_endpoint")
            self.assertEqual(sorted(removed), sorted(delay))

    def test_period_window_and_fields(self):
        _, trials, _ = _aligned_memory_trials(8)
        start, stop = sibling._aligned_period_window(self.RULES, trials, "stim1")
        self.assertEqual(stop - start, 10000 // 40)          # the long stimulus
        self.assertEqual((start, stop), tuple(int(v) for v in trials[0].epochs["stim1"]))
        self.assertNotEqual(sibling._aligned_period_window(self.RULES, trials), (start, stop))
        with self.assertRaisesRegex(KeyError, "no stim2 epoch"):
            sibling._aligned_period_window(self.RULES, trials, "stim2")
        fields = sibling._period_fields("delaygo", 10, 260, 40)
        self.assertEqual(fields, {"period": "stim1", "long_period_setting": "long",
                                  "stimulus_modality": sibling.SIBLING_STIMULUS_MODALITY,
                                  "period_window": (10, 260), "period_steps": 250,
                                  "period_ms": 10000})
        delay = sibling._period_fields("dmcgo", 10, 260, 40)
        self.assertEqual(delay["period"], "delay1")
        # The families whose rules leave the ring free are pinned to one ring
        # in every stage; DelayDM's rules fix their own.
        self.assertIn(sibling.SIBLING_STIMULUS_MODALITY, (1, 2))
        self.assertEqual(delay["stimulus_modality"], sibling.SIBLING_STIMULUS_MODALITY)
        self.assertIsNone(sibling._period_fields("delaydm1", 10, 260, 40)["stimulus_modality"])
        self.assertEqual(
            {family: sibling.family_stimulus_modality(family)
             for family in sibling.SIBLING_FAMILIES},
            {"dmcgo": sibling.SIBLING_STIMULUS_MODALITY, "delaydm1": None,
             "delaygo": sibling.SIBLING_STIMULUS_MODALITY,
             "fdgo": sibling.SIBLING_STIMULUS_MODALITY})
        for key in ("window", "steps", "ms"):
            self.assertEqual(delay[f"delay_{key}"], delay[f"period_{key}"])
        self.assertEqual(delay["delay_epoch"], "delay1")
        # Endpoint files written before the period_* fields are still read.
        legacy = {"delay_window": (10, 260), "delay_steps": 250, "delay_ms": 10000}
        self.assertEqual(sibling._endpoint_period_fields(legacy),
                         ((10, 260), 250, 10000, 0, 10000))
        current = {"period_window": (10, 260), "period_steps": 250, "period_ms": 10000,
                   "settle_ms": 400, "endpoint_period_ms": 10400}
        self.assertEqual(sibling._endpoint_period_fields(current),
                         ((10, 260), 250, 10000, 400, 10400))
        with self.assertRaisesRegex(KeyError, "endpoint artifact has no period_"):
            sibling._endpoint_period_fields({})

    def test_every_stage_reads_the_pinned_ring_from_the_task_parameters(self):
        """run_sibling_analysis writes the pin into the raw task parameters
        before anything is generated, so the PCA trials, the long trials, the
        sweep and the gradient template all inherit it."""
        import inspect
        source = inspect.getsource(sibling.run_sibling_analysis)
        pin = 'task_params["stimulus_modality"] = SIBLING_STIMULUS_MODALITY'
        self.assertIn(pin, source)
        self.assertLess(source.index(pin), source.index("convert_and_init_multitask_params"))
        # The generator reads that key: batches of different sizes, which
        # used to draw their ring independently, agree.
        for n_trials in (100, 32):
            config = _memory_config()
            trial = mpn_tasks.delaygo_(
                config, "random", False, True, True, "normal", "normal", "normal", "normal",
                False, batch_size=n_trials, stimulus_modality=sibling.SIBLING_STIMULUS_MODALITY)
            start, stop = trial.epochs["stim1"]
            ring = sibling._stimulus_ring_channels(
                np.transpose(trial.x, (1, 0, 2)), (0, int(trial.epochs["fix1"][1])),
                (int(start), int(stop)), "delaygo")
            first = 2 + 2 * (sibling.SIBLING_STIMULUS_MODALITY - 1)
            self.assertEqual(ring, (first, first + 1))

    def test_native_directions_replace_the_random_ones_on_the_ring(self):
        inputs, trials, task_idx = _aligned_memory_trials(32)
        generated = inputs.clone()
        stim_idx = sibling._apply_balanced_stimulus_directions(
            inputs, trials, self.RULES, task_idx)
        # Every native direction four times, in the same order for both rules.
        np.testing.assert_array_equal(stim_idx[:32], np.arange(32) % 8)
        np.testing.assert_array_equal(stim_idx[32:], stim_idx[:32])
        stim_on, stim_off = (int(v) for v in trials[0].epochs["stim1"])
        ring = sibling._stimulus_ring_channels(
            generated[:32].numpy(), (0, stim_on), (stim_on, stim_off), "delaygo")
        self.assertIn(ring, ((2, 3), (4, 5)))                 # one of the two modalities
        angles = 2 * np.pi * stim_idx / 8
        expected = np.stack([np.sin(angles), np.cos(angles)], axis=1)
        np.testing.assert_allclose(
            inputs[:, stim_on:stim_off][:, :, list(ring)].numpy(),
            np.repeat(expected[:, None, :], stim_off - stim_on, axis=1), atol=1e-6)
        # Matched conditions: the two rules see the same stimulus, and each
        # direction has its opposite among the trials.
        np.testing.assert_array_equal(inputs[:32, stim_on:stim_off, ring[0]:ring[1] + 1],
                                      inputs[32:, stim_on:stim_off, ring[0]:ring[1] + 1])
        self.assertEqual(set((stim_idx + 4) % 8), set(stim_idx))
        changed = (inputs != generated).numpy()
        self.assertTrue(changed.any())
        changed[:, stim_on:stim_off, ring[0]:ring[1] + 1] = False
        self.assertFalse(changed.any())

    def test_unexpected_stimulus_input_raises_instead_of_being_overwritten(self):
        inputs, trials, task_idx = _aligned_memory_trials(30)
        with self.assertRaisesRegex(ValueError, "equally often"):
            sibling._apply_balanced_stimulus_directions(inputs, trials, self.RULES, task_idx)
        inputs, trials, task_idx = _aligned_memory_trials(32)
        stim_on, stim_off = (int(v) for v in trials[0].epochs["stim1"])
        ring = sibling._stimulus_ring_channels(
            inputs[:32].numpy(), (0, stim_on), (stim_on, stim_off), "delaygo")
        weak = inputs.clone()
        weak[:, stim_on:stim_off, ring[0]:ring[1] + 1] *= 0.5
        with self.assertRaisesRegex(ValueError, "unit-strength"):
            sibling._apply_balanced_stimulus_directions(weak, trials, self.RULES, task_idx)
        swapped = inputs.clone()
        swapped[:, :, [ring[0], ring[1]]] = inputs[:, :, [ring[1], ring[0]]]
        with self.assertRaisesRegex(ValueError, "are not the"):
            sibling._apply_balanced_stimulus_directions(swapped, trials, self.RULES, task_idx)


def _aligned_delaypro_trials(n_per_rule, long_response="long"):
    """DelayPro and DelayAnti trials from one generator state, as
    `generate_trials_wrap(align_periods=True)` draws them: one continuous
    random direction per trial, on from stimulus onset to the end of the
    trial, on the modality the generator picks."""
    config = _memory_config()
    state = config["rng"].get_state()
    trials = []
    for anti_response in (False, True):
        config["rng"].set_state(state)
        trials.append(mpn_tasks.fdgo_(
            config, "random", anti_response, long_response, "normal", "normal", False,
            batch_size=n_per_rule))
    inputs = torch.as_tensor(np.concatenate(
        [trial.x.transpose(1, 0, 2) for trial in trials]))
    return inputs, trials, np.repeat([0, 1], n_per_rule)


class ResponsePeriodFamilyTests(unittest.TestCase):
    """DelayPro / DelayAnti, read in the response period."""
    RULES = ("fdgo", "fdanti")

    def test_family_period_and_artifact_names(self):
        self.assertEqual(sibling.SIBLING_FAMILIES["fdgo"], self.RULES)
        self.assertEqual(sibling.SIBLING_FAMILY_PERIOD["fdgo"], "go1")
        self.assertEqual(sibling.settled_endpoint_tag("fdgo"), "long_response_endpoint")
        root = Path("root")
        self.assertEqual(
            [sibling._period_pca_path(root, "run", "fdgo", self.RULES, scope,
                                      "settled_endpoint").name
             for scope in sibling.PERIOD_PCA_SCOPES],
            ["fdgo_long_response_endpoint_response_trajectory_pca_run.pkl",
             "fdgo_long_response_endpoint_response_trajectory_pca_fdgo_only_run.pkl"])
        sweep_paths = sibling.cue_interp_artifact_paths(root, "run", "fdgo", "settled_endpoint")
        self.assertEqual(
            [path.name for path in sweep_paths],
            ["fdgo_cue_interp_long_response_endpoints_run.pkl",
             "fdgo_cue_interp_long_response_endpoint_pc_projections_run.pkl"])
        for path in sweep_paths:
            self.assertEqual(sibling._artifact_method(path), "settled_endpoint")
        # The same trial design as MemoryPro / MemoryAnti: one ring, the eight
        # native directions in turn, the cue swept from the pro rule.
        self.assertEqual(sibling.SIBLING_CUE_INTERP_BASE_RULES["fdgo"], ("fdgo",))
        self.assertIn("fdgo", sibling.SIBLING_BALANCED_DIRECTION_FAMILIES)
        self.assertIn("fdgo", sibling.SIBLING_FREE_MODALITY_FAMILIES)
        self.assertEqual(sibling._long_period_trials_per_rule("fdgo"),
                         sibling.SIBLING_LONG_PERIOD_TRIALS_PER_RULE)

    def test_only_the_settled_endpoint_method_runs_the_family(self):
        parser = sibling.build_arg_parser()
        args = parser.parse_args(["--seed", "921", "--feature", "L21e4",
                                  "--families", "fdgo", "--method", "settled_endpoint"])
        self.assertEqual(args.families, ["fdgo"])
        with patch.object(sibling, "_run_sibling_family_base") as base, \
                self.assertRaisesRegex(ValueError, "delay fixed points only.*response period"):
            sibling._run_sibling_family(
                aname="run", save_name="save", save_dir=Path("unused"),
                family="fdgo", method="gradient", model=None, device=None,
                task_params={}, train_params={}, net_params={},
                converted_task_params={}, W_fp=None)
        base.assert_not_called()

    def test_cleanup_keeps_the_other_families_and_theirs_keeps_this_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            response = [root / "fdgo_long_response_endpoints_run.pkl",
                        root / "fdgo_cue_interp_long_response_endpoints_run.pkl",
                        root / "fdgo_long_response_endpoint_response_trajectory_pca_run.pkl",
                        root / "fdgo_run.png"]
            others = [root / "delaygo_long_stimulus_endpoints_run.pkl",
                      root / "delaydm1_long_delay_endpoints_run.pkl",
                      root / "dmcgo_long_delay_endpoint_pc_projections_run.pkl"]
            for path in response + others:
                path.write_bytes(b"x")
            with contextlib.redirect_stdout(io.StringIO()):
                removed = sibling._clean_stale_sibling_artifacts(
                    root, ("delaygo", "delaydm1", "dmcgo"), method="settled_endpoint")
            self.assertEqual(sorted(removed), sorted(others))
            self.assertTrue(all(path.exists() for path in response))
            for path in others:
                path.write_bytes(b"x")
            with contextlib.redirect_stdout(io.StringIO()):
                removed = sibling._clean_stale_sibling_artifacts(
                    root, ("fdgo",), method="settled_endpoint")
            self.assertEqual(sorted(removed), sorted(response))
            self.assertTrue(all(path.exists() for path in others))

    def test_period_window_is_the_lengthened_response(self):
        inputs, trials, _ = _aligned_delaypro_trials(8)
        start, stop = sibling._aligned_period_window(self.RULES, trials, "go1")
        self.assertEqual(stop - start, 5000 // 40)           # the long response
        self.assertEqual(stop, inputs.shape[1])              # which ends the trial
        self.assertEqual((start, stop), tuple(int(v) for v in trials[0].epochs["go1"]))
        with self.assertRaisesRegex(KeyError, "no delay1 epoch"):
            sibling._aligned_period_window(self.RULES, trials)
        # The response of a normal trial is 300 to 700 ms.
        _, normal, _ = _aligned_delaypro_trials(8, long_response="normal")
        start, stop = sibling._aligned_period_window(self.RULES, normal, "go1")
        self.assertTrue(300 // 40 <= stop - start <= 700 // 40)
        fields = sibling._period_fields("fdgo", 30, 155, 40)
        self.assertEqual(fields, {"period": "go1", "long_period_setting": "long",
                                  "stimulus_modality": sibling.SIBLING_STIMULUS_MODALITY,
                                  "period_window": (30, 155), "period_steps": 125,
                                  "period_ms": 5000})

    def test_the_response_input_is_constant_with_fixation_off_and_the_stimulus_on(self):
        """What the endpoints settle on: during go1 the fixation channel is
        off, the fixation-off channel on and the stimulus still on its ring,
        the same input at every step."""
        inputs, trials, _ = _aligned_delaypro_trials(8)
        start, stop = (int(v) for v in trials[0].epochs["go1"])
        stim_on, stim_off = (int(v) for v in trials[0].epochs["stim1"])
        self.assertEqual(stim_off, start)                    # stim1 runs up to the response
        response = inputs[:, start:stop].numpy()
        np.testing.assert_array_equal(response, np.repeat(response[:, :1], stop - start, axis=1))
        np.testing.assert_array_equal(response[:, 0, 0], 0.0)
        np.testing.assert_array_equal(response[:, 0, 1], 1.0)
        ring = sibling._stimulus_ring_channels(
            inputs[:8].numpy(), (0, stim_on), (stim_on, stim_off), "fdgo")
        np.testing.assert_allclose(
            np.linalg.norm(response[:, 0, ring[0]:ring[1] + 1], axis=1), 1.0, atol=1e-6)

    def test_native_directions_hold_from_stimulus_onset_to_the_end_of_the_response(self):
        inputs, trials, task_idx = _aligned_delaypro_trials(32)
        generated = inputs.clone()
        stim_idx = sibling._apply_balanced_stimulus_directions(
            inputs, trials, self.RULES, task_idx, period="go1")
        np.testing.assert_array_equal(stim_idx[:32], np.arange(32) % 8)
        np.testing.assert_array_equal(stim_idx[32:], stim_idx[:32])
        stim_on, stim_off = (int(v) for v in trials[0].epochs["stim1"])
        go_off = int(trials[0].epochs["go1"][1])
        ring = sibling._stimulus_ring_channels(
            generated[:32].numpy(), (0, stim_on), (stim_on, stim_off), "fdgo")
        self.assertIn(ring, ((2, 3), (4, 5)))
        angles = 2 * np.pi * stim_idx / 8
        expected = np.stack([np.sin(angles), np.cos(angles)], axis=1)
        np.testing.assert_allclose(
            inputs[:, stim_on:go_off][:, :, list(ring)].numpy(),
            np.repeat(expected[:, None, :], go_off - stim_on, axis=1), atol=1e-6)
        # The two rules see the same stimulus; nothing else was touched.
        np.testing.assert_array_equal(inputs[:32, :, ring[0]:ring[1] + 1],
                                      inputs[32:, :, ring[0]:ring[1] + 1])
        changed = (inputs != generated).numpy()
        self.assertTrue(changed[:, stim_off:go_off].any())     # the response too
        changed[:, stim_on:go_off, ring[0]:ring[1] + 1] = False
        self.assertFalse(changed.any())
        # With the default period only stim1 is rewritten, which would leave
        # the response on the generated random directions: the callers must
        # pass the family's period, and they do.
        only_stimulus = generated.clone()
        sibling._apply_balanced_stimulus_directions(only_stimulus, trials, self.RULES, task_idx)
        np.testing.assert_array_equal(only_stimulus[:, stim_off:], generated[:, stim_off:])
        import inspect
        for function in (sibling.extract_settled_endpoints,
                         sibling.extract_cue_interp_settled_endpoints):
            self.assertIn("long_input, trials, rules, task_idx, period=period)",
                          inspect.getsource(function))

    def test_a_period_without_the_stimulus_raises_instead_of_being_overwritten(self):
        # MemoryPro's stimulus is off in the delay and the response, so asking
        # for its directions up to the end of go1 is refused.
        inputs, trials, task_idx = _aligned_memory_trials(32)
        untouched = inputs.clone()
        with self.assertRaisesRegex(ValueError, "unit-strength.*end of go1"):
            sibling._apply_balanced_stimulus_directions(
                inputs, trials, ("delaygo", "delayanti"), task_idx, period="go1")
        np.testing.assert_array_equal(inputs, untouched)
        inputs, trials, task_idx = _aligned_delaypro_trials(32)
        with self.assertRaisesRegex(KeyError, "no delay1 epoch"):
            sibling._apply_balanced_stimulus_directions(
                inputs, trials, self.RULES, task_idx, period="delay1")

    def test_response_endpoints_save_the_readout_and_the_unmodulated_response(self):
        class FakeModel:
            """The hidden state is twice the first input channel plus the
            number of steps since the last reset, standing for the modulation
            that builds up along a trial."""
            W_output = torch.arange(12, dtype=torch.float).reshape(3, 4)
            b_output = torch.tensor([0.5, -1.0, 2.0])

            def reset_state(self, B=1):
                self.steps = 0

            def network_step(self, current_input, run_mode="minimal", seq_idx=None):
                hidden = 2 * current_input[:, :1].repeat(1, 4) + self.steps
                self.steps += 1
                db = {"hidden1": hidden} if run_mode == "track_states" else None
                return None, None, db

        model = FakeModel()
        model.steps = 600                                      # as the settling left it
        period_input = torch.tensor([[1.0, 9.0], [2.0, 9.0], [3.0, 9.0]])
        fields = sibling._readout_reference_fields(model, period_input, layer_index=1)
        self.assertEqual(set(fields), {"unmodulated_hidden", "readout_weight", "readout_bias",
                                       "readout_response_outputs"})
        # The response of a trial's first step: the state was reset first.
        np.testing.assert_array_equal(
            fields["unmodulated_hidden"], 2 * np.repeat([[1.0], [2.0], [3.0]], 4, axis=1))
        np.testing.assert_array_equal(fields["readout_weight"], np.arange(12).reshape(3, 4))
        np.testing.assert_array_equal(fields["readout_bias"], [0.5, -1.0, 2.0])
        # Every output but the first, the fixation output.
        self.assertEqual(fields["readout_response_outputs"], [1, 2])
        # The cohort script reads these fields by name.
        self.assertTrue(set(sibling_cohort.READOUT_FIELDS) <= set(fields))
        # Only the family settled in the response period saves them, from the
        # input its endpoints settled on.
        import inspect
        source = inspect.getsource(sibling.extract_settled_endpoints)
        self.assertIn('if period == "go1":', source)
        self.assertIn("model, long_input_device[:, period_stop - 1, :], layer_index)", source)
        self.assertEqual([family for family, period in sibling.SIBLING_FAMILY_PERIOD.items()
                          if period == "go1"], ["fdgo"])

    def test_the_answer_is_written_to_every_output_but_the_fixation_output(self):
        """The convention `readout_response_outputs` rests on: during the
        response the outputs after the first hold the stimulus direction
        (DelayPro) or its opposite (DelayAnti), and the first, the fixation
        output, holds no direction."""
        inputs, trials, _ = _aligned_delaypro_trials(8)
        start, stop = (int(v) for v in trials[0].epochs["go1"])
        stim_on, stim_off = (int(v) for v in trials[0].epochs["stim1"])
        ring = sibling._stimulus_ring_channels(
            inputs[:8].numpy(), (0, stim_on), (stim_on, stim_off), "fdgo")
        for trial, sign in zip(trials, (1.0, -1.0)):
            shown = trial.x[start:stop][:, :, list(ring)]
            np.testing.assert_allclose(trial.y[start:stop][:, :, 1:], sign * shown, atol=1e-6)
            self.assertEqual(np.unique(trial.y[start:stop][:, :, 0]).size, 1)

    def test_the_pinned_ring_holds_for_batches_of_every_size(self):
        for n_trials in (100, 32):
            config = _memory_config()
            trial = mpn_tasks.fdgo_(
                config, "random", False, "normal", "normal", "normal", False,
                batch_size=n_trials, stimulus_modality=sibling.SIBLING_STIMULUS_MODALITY)
            start, stop = trial.epochs["stim1"]
            ring = sibling._stimulus_ring_channels(
                np.transpose(trial.x, (1, 0, 2)), (0, int(trial.epochs["fix1"][1])),
                (int(start), int(stop)), "fdgo")
            first = 2 + 2 * (sibling.SIBLING_STIMULUS_MODALITY - 1)
            self.assertEqual(ring, (first, first + 1))


if __name__ == "__main__":
    unittest.main()
