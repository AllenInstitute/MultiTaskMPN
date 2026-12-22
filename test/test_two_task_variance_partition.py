"""Tests of the variance partition of the two-task trial states
(core/trial_variance_partition.py) and of the figures that draw it for the two
training settings and the published RNN (twotask_variance_partition_settings
and twotask_variance_partition_periods of figures/paper_plot.py). Synthetic
states and pickles in a temporary folder only."""
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba

import _bootstrap  # noqa: F401
import paper_plot
import trial_variance_partition as partition

RNG = np.random.default_rng(0)
N_FEATURE, N_STIMULUS, N_RULE, N_TIME = 6, 8, 2, 5
STIMULUS_CODE = RNG.normal(size=(N_FEATURE, N_STIMULUS, 1, 1))
# Centred over the stimuli: a code with a mean over them would give the rule
# (when the rule inverts it) and time (when it grows) a part of their own.
STIMULUS_CODE -= STIMULUS_CODE.mean(axis=1, keepdims=True)
RULE_SIGN = np.array([1.0, -1.0]).reshape(1, 1, N_RULE, 1)
RAMP = np.linspace(-1.0, 1.0, N_TIME).reshape(1, 1, 1, N_TIME)
ONES = np.ones((N_FEATURE, N_STIMULUS, N_RULE, N_TIME))

# A trial of 16 steps: Context 0-2, Stimulus 3-7, Memory 8-11, Response 12-15.
TRIAL_STEPS = 16
WINDOWS = {"Context": (0, 3), "Stimulus": (3, 8), "Memory": (8, 12), "Response": (12, 16)}
RING = slice(1, 5)


def trial_inputs(labels, stimulus=(3, 8), response=12):
    """Inputs (trial, time, 7): fixation, two ring modalities as (sin, cos),
    two rule cues. The stimulus is shown in the second modality."""
    inputs = np.zeros((len(labels), TRIAL_STEPS, 7), dtype=np.float32)
    inputs[:, :response, 0] = 1.0
    angle = np.pi / 4 * labels[:, 0]
    inputs[:, stimulus[0]:stimulus[1], 3] = np.sin(angle)[:, None]
    inputs[:, stimulus[0]:stimulus[1], 4] = np.cos(angle)[:, None]
    inputs[np.arange(len(labels)), :, 5 + labels[:, 1]] = 1.0
    return inputs


def write_partition(folder, trained, untrained=None, periods=None, untrained_periods=None,
                    sizes=None):
    """A run folder with a variance_partition pickle. `trained` and `untrained`
    are each (hidden, W.M): the seven shares in the order of
    partition.MARGINALIZATIONS. `periods` and `untrained_periods` give the
    same per period, {period: (hidden, W.M)}, and `sizes` the variance of each
    period, {period: (hidden, W.M)}."""
    def shares_of(pair):
        return None if pair is None else {
            rep: dict(zip(partition.MARGINALIZATIONS, shares))
            for rep, shares in zip(("hidden", "w_modulation"), pair)}

    def per_period(values, convert):
        return None if values is None else {period: convert(pair)
                                            for period, pair in values.items()}

    folder.mkdir(parents=True)
    saved = {"shares_pct": shares_of(trained), "untrained_shares_pct": shares_of(untrained),
             "period_shares_pct": per_period(periods, shares_of),
             "untrained_period_shares_pct": per_period(untrained_periods, shares_of),
             "period_variance_pct": per_period(
                 sizes, lambda pair: dict(zip(("hidden", "w_modulation"), pair))),
             "untrained_period_variance_pct": per_period(
                 sizes if untrained_periods is not None else None,
                 lambda pair: dict(zip(("hidden", "w_modulation"), pair)))}
    (folder / f"variance_partition_{folder.name}.pkl").write_bytes(pickle.dumps(saved))


def write_rnn_partition(folder, name, hidden, periods=None, sizes=None):
    """The variance_partition pickle of an RNN `name` in `folder`: the hidden
    activity alone. `hidden`: its seven shares; `periods`: {period: seven
    shares} and `sizes`: {period: variance of the period}, both optional."""
    def shares_of(shares):
        return {"hidden": dict(zip(partition.MARGINALIZATIONS, shares))}

    folder.mkdir(parents=True, exist_ok=True)
    saved = {"shares_pct": shares_of(hidden), "untrained_shares_pct": None,
             "period_shares_pct": None if periods is None else {
                 period: shares_of(shares) for period, shares in periods.items()},
             "period_variance_pct": None if sizes is None else {
                 period: {"hidden": size} for period, size in sizes.items()},
             "untrained_period_shares_pct": None, "untrained_period_variance_pct": None}
    (folder / f"variance_partition_{name}.pkl").write_bytes(pickle.dumps(saved))


class TestMarginalVarianceShares(unittest.TestCase):
    def assert_shares(self, states, expected):
        shares = partition.marginal_variance_shares(states)
        self.assertEqual(tuple(shares), partition.MARGINALIZATIONS)
        for key in partition.MARGINALIZATIONS:
            self.assertAlmostEqual(shares[key], expected.get(key, 0.0), places=6, msg=key)

    def test_a_code_shared_by_the_rules_is_stimulus_variance(self):
        self.assert_shares(STIMULUS_CODE * ONES + 3.0, {"s": 100.0})

    def test_a_code_the_rule_inverts_is_interaction_variance(self):
        self.assert_shares(STIMULUS_CODE * RULE_SIGN * ONES, {"sr": 100.0})

    def test_a_code_that_grows_in_time_is_split_with_its_time_interaction(self):
        # Stimulus code times (2 + ramp): the mean over time, 2, stays with the
        # stimulus and the ramp, of mean square 0.5, is its interaction with time.
        self.assert_shares(STIMULUS_CODE * (2.0 + RAMP) * ONES,
                           {"s": 100 * 4 / 4.5, "st": 100 * 0.5 / 4.5})

    def test_the_mean_of_an_inverted_code_over_the_stimuli_is_rule_variance(self):
        offset = RNG.normal(size=(N_FEATURE, 1, 1, 1))
        shares = partition.marginal_variance_shares((STIMULUS_CODE + offset) * RULE_SIGN * ONES)
        expected = 100 * N_STIMULUS * np.sum(offset ** 2) / (
            N_STIMULUS * np.sum(offset ** 2) + np.sum(STIMULUS_CODE ** 2))
        self.assertAlmostEqual(shares["r"], expected, places=6)
        self.assertAlmostEqual(shares["sr"], 100 - expected, places=6)

    def test_rule_and_time_offsets_are_their_own_parts(self):
        direction = RNG.normal(size=(N_FEATURE, 1, 1, 1))
        direction /= np.linalg.norm(direction)
        self.assert_shares(direction * (RULE_SIGN + 2.0 * RAMP) * ONES,
                           {"r": 100 * 1 / 3, "t": 100 * 2 / 3})

    def test_the_shares_add_up_to_one_hundred(self):
        shares = partition.marginal_variance_shares(
            RNG.normal(size=(N_FEATURE, N_STIMULUS, N_RULE, N_TIME)).astype(np.float32))
        self.assertAlmostEqual(sum(shares.values()), 100.0, places=3)
        self.assertTrue(all(value > 0 for value in shares.values()))

    def test_states_that_do_not_vary_are_refused(self):
        with self.assertRaises(ValueError):
            partition.marginal_variance_shares(ONES)


class TestPeriodWindows(unittest.TestCase):
    LABELS = np.array([[k, rule] for rule in range(N_RULE) for k in range(N_STIMULUS)])

    def test_the_periods_are_read_from_the_stimulus_and_the_fixation_input(self):
        # Every direction is found, also those whose sine or cosine is negative or zero.
        self.assertEqual(partition.period_windows(trial_inputs(self.LABELS), RING), WINDOWS)
        self.assertEqual(tuple(WINDOWS), partition.PERIODS)

    def test_trials_on_different_timelines_are_refused(self):
        inputs = trial_inputs(self.LABELS)
        inputs[0] = trial_inputs(self.LABELS[:1], stimulus=(4, 8))[0]
        with self.assertRaisesRegex(ValueError, "one timeline"):
            partition.period_windows(inputs, RING)
        inputs = trial_inputs(self.LABELS)
        inputs[0] = trial_inputs(self.LABELS[:1], response=13)[0]
        with self.assertRaisesRegex(ValueError, "one timeline"):
            partition.period_windows(inputs, RING)

    def test_a_trial_without_a_memory_period_is_refused(self):
        with self.assertRaisesRegex(ValueError, "fewer than two steps"):
            partition.period_windows(trial_inputs(self.LABELS, stimulus=(3, 12)), RING)
        with self.assertRaisesRegex(ValueError, "fewer than two steps"):
            partition.period_windows(trial_inputs(self.LABELS, stimulus=(3, 16)), RING)

    def test_inputs_without_a_stimulus_are_refused(self):
        inputs = trial_inputs(self.LABELS)
        inputs[:, :, RING] = 0
        with self.assertRaisesRegex(ValueError, "no stimulus"):
            partition.period_windows(inputs, RING)


class TestTwoTaskShares(unittest.TestCase):
    """Recorded states whose parts are known: the hidden activity holds a rule
    offset in the Context period, a code the rules share in the Stimulus and
    (at half size) Memory periods and a code the rule inverts in the Response
    period. The modulation holds, one step later, a rule offset, an inverted
    code, a shared code and an inverted one."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        # Two trials of every (stimulus, rule), the second one noise: only the
        # first may be read.
        self.labels = np.array([[k, rule] for _ in range(2) for rule in range(N_RULE)
                                for k in range(N_STIMULUS)])
        self.test_set = {"input": trial_inputs(self.labels), "label_task_comb": self.labels}
        code = STIMULUS_CODE[:, :, 0, 0]                                 # (unit, stimulus)
        self.code_energy = float(np.sum(code ** 2))
        self.offset = RNG.normal(size=N_FEATURE)
        n_read = N_STIMULUS * N_RULE
        self.hidden = RNG.normal(size=(len(self.labels), TRIAL_STEPS, N_FEATURE))
        self.modulation = RNG.normal(size=(len(self.labels), TRIAL_STEPS, N_FEATURE, 3))
        for trial, (k, rule) in enumerate(self.labels[:n_read]):
            sign = 1 - 2 * rule
            self.hidden[trial, 0:3] = self.offset * sign
            self.hidden[trial, 3:8] = code[:, k]
            self.hidden[trial, 8:12] = 0.5 * code[:, k]
            self.hidden[trial, 12:16] = code[:, k] * sign
            # The modulation of a period is recorded one step after its inputs.
            self.modulation[trial, 0] = 0.0
            self.modulation[trial, 1:4] = self.offset[:, None] * sign
            self.modulation[trial, 4:9] = code[:, k, None] * sign
            self.modulation[trial, 9:13] = code[:, k, None]
            self.modulation[trial, 13:16] = 2.0 * code[:, k, None] * sign
        self.weights = RNG.normal(size=(N_FEATURE, 3))
        self.network = (self.hidden, self.modulation, self.weights)

    def test_first_trial_of_each_condition(self):
        trials = partition.condition_trials(self.labels)
        self.assertEqual(trials, [[k, N_STIMULUS + k] for k in range(N_STIMULUS)])
        with self.assertRaises(ValueError):
            partition.condition_trials(self.labels[self.labels[:, 0] + self.labels[:, 1] > 0])

    def test_the_weights_enter_the_modulation_shares(self):
        # Synapses of the first input keep a rule-inverted code, those of the
        # second hold a code the rules share; the weights choose between them.
        code = STIMULUS_CODE[:, :, 0, 0]
        modulation = self.modulation.copy()
        for trial, (k, rule) in enumerate(self.labels[:N_STIMULUS * N_RULE]):
            modulation[trial, :, :, 0] = code[:, k] * (1 - 2 * rule)
            modulation[trial, :, :, 1] = code[:, k]
        for weights, key in (([1.0, 0.0, 0.0], "sr"), ([0.0, 1.0, 0.0], "s")):
            shares = partition.two_task_shares(
                self.hidden, modulation, np.tile(weights, (N_FEATURE, 1)), self.labels)
            self.assertAlmostEqual(shares["w_modulation"][key], 100.0, places=4)

    def test_each_period_is_split_on_its_own_steps(self):
        shares, _ = partition.two_task_period_shares(*self.network, self.labels, WINDOWS)
        self.assertEqual(tuple(shares), partition.PERIODS)
        for period, key in (("Context", "r"), ("Stimulus", "s"), ("Memory", "s"),
                            ("Response", "sr")):
            self.assertAlmostEqual(shares[period]["hidden"][key], 100.0, places=4, msg=period)

    def test_the_modulation_of_a_period_is_read_one_step_later(self):
        # Read at the steps of the inputs, the Stimulus period would hold a step
        # of the rule offset and the Memory period a step of the inverted code.
        shares, _ = partition.two_task_period_shares(*self.network, self.labels, WINDOWS)
        for period, key in (("Context", "r"), ("Stimulus", "sr"), ("Memory", "s"),
                            ("Response", "sr")):
            self.assertAlmostEqual(shares[period]["w_modulation"][key], 100.0, places=4,
                                   msg=period)
        self.assertEqual(partition.MODULATION_SHIFT, 1)

    def test_the_variance_of_a_period_is_given_as_a_share_of_the_trial(self):
        _, variance = partition.two_task_period_shares(*self.network, self.labels, WINDOWS)
        # Per step: the rule offset in each of the 16 conditions, or the code
        # (summed over the stimuli) under each rule.
        per_step = {"Context": N_STIMULUS * N_RULE * float(np.sum(self.offset ** 2)),
                    "Stimulus": N_RULE * self.code_energy,
                    "Memory": N_RULE * 0.25 * self.code_energy,
                    "Response": N_RULE * self.code_energy}
        energy = {period: (stop - start) * per_step[period]
                  for period, (start, stop) in WINDOWS.items()}
        for period in WINDOWS:
            self.assertAlmostEqual(variance[period]["hidden"],
                                   100 * energy[period] / sum(energy.values()), places=4)
        # No period has a mean of its own here, so the four add up to the whole.
        self.assertAlmostEqual(sum(v["hidden"] for v in variance.values()), 100.0, places=4)

    def test_a_shift_between_the_periods_is_in_none_of_them(self):
        hidden = self.hidden.copy()
        hidden[:, 8:12] += 5.0
        shares, variance = partition.two_task_period_shares(
            hidden, self.modulation, self.weights, self.labels, WINDOWS)
        self.assertAlmostEqual(shares["Memory"]["hidden"]["s"], 100.0, places=4)
        self.assertLess(sum(v["hidden"] for v in variance.values()), 60.0)

    def test_a_period_whose_states_do_not_vary_has_no_shares(self):
        hidden = self.hidden.copy()
        hidden[:, 0:3] = 1.0
        shares, variance = partition.two_task_period_shares(
            hidden, self.modulation, self.weights, self.labels, WINDOWS)
        self.assertIsNone(shares["Context"]["hidden"])
        self.assertEqual(variance["Context"]["hidden"], 0.0)
        self.assertAlmostEqual(shares["Stimulus"]["hidden"]["s"], 100.0, places=4)
        self.assertIsNotNone(shares["Context"]["w_modulation"])

    def test_the_file_holds_the_whole_trial_and_every_period(self):
        with patch("builtins.print"):
            path = partition.save_two_task_partition(
                self.folder, "run", self.network, None, self.test_set, RING)
        self.assertEqual(path, self.folder / "variance_partition_run.pkl")
        self.assertEqual([p.name for p in self.folder.iterdir()], ["variance_partition_run.pkl"])
        saved = pickle.loads(path.read_bytes())
        self.assertEqual(saved["n_time"], TRIAL_STEPS)
        self.assertEqual(saved["period_windows"], WINDOWS)
        self.assertEqual(saved["period_modulation_shift"], 1)
        self.assertAlmostEqual(sum(saved["shares_pct"]["hidden"].values()), 100.0, places=4)
        self.assertAlmostEqual(saved["period_shares_pct"]["Response"]["hidden"]["sr"], 100.0,
                               places=4)
        self.assertAlmostEqual(saved["period_shares_pct"]["Stimulus"]["w_modulation"]["sr"],
                               100.0, places=4)
        self.assertEqual(set(saved["period_variance_pct"]["Memory"]), {"hidden", "w_modulation"})
        for key in ("untrained_shares_pct", "untrained_period_shares_pct",
                    "untrained_period_variance_pct"):
            self.assertIsNone(saved[key])

    def test_the_untrained_network_is_split_on_the_same_trials(self):
        # Before training the rule inverts the hidden activity from the stimulus
        # on, so the code it shares after training is inverted and the reverse.
        untrained_hidden = self.hidden.copy()
        untrained_hidden[:, 3:] *= (1 - 2 * self.labels[:, 1])[:, None, None]
        untrained = (untrained_hidden, self.modulation, self.weights)
        with patch("builtins.print"):
            path = partition.save_two_task_partition(
                self.folder, "run", self.network, untrained, self.test_set, RING)
        saved = pickle.loads(path.read_bytes())
        for network, stimulus_key, response_key in (("", "s", "sr"), ("untrained_", "sr", "s")):
            shares = saved[network + "period_shares_pct"]
            self.assertAlmostEqual(shares["Stimulus"]["hidden"][stimulus_key], 100.0, places=4)
            self.assertAlmostEqual(shares["Response"]["hidden"][response_key], 100.0, places=4)
            self.assertAlmostEqual(shares["Stimulus"]["w_modulation"]["sr"], 100.0, places=4)
        self.assertAlmostEqual(sum(saved["untrained_shares_pct"]["w_modulation"].values()),
                               100.0, places=4)
        self.assertEqual(set(saved["untrained_period_variance_pct"]), set(partition.PERIODS))

    def test_trials_without_the_four_periods_keep_the_whole_trial_split(self):
        test_set = {"input": trial_inputs(self.labels, stimulus=(3, 12)),
                    "label_task_comb": self.labels}
        with patch("builtins.print") as printed:
            path = partition.save_two_task_partition(
                self.folder, "run", self.network, self.network, test_set, RING)
        saved = pickle.loads(path.read_bytes())
        self.assertIn("No variance partition per period for run",
                      " ".join(str(call.args[0]) for call in printed.call_args_list))
        self.assertAlmostEqual(sum(saved["shares_pct"]["hidden"].values()), 100.0, places=4)
        self.assertIsNotNone(saved["untrained_shares_pct"])
        for key in ("period_windows", "period_shares_pct", "period_variance_pct",
                    "untrained_period_shares_pct", "untrained_period_variance_pct"):
            self.assertIsNone(saved[key])

    def test_a_network_without_modulation_has_the_hidden_activity_alone(self):
        with patch("builtins.print"):
            path = partition.save_two_task_partition(
                self.folder, "rnn", (self.hidden, None, None), None, self.test_set, RING)
            both = partition.save_two_task_partition(
                self.folder, "mpn", self.network, None, self.test_set, RING)
        saved, with_modulation = (pickle.loads(file.read_bytes()) for file in (path, both))
        self.assertEqual(set(saved["shares_pct"]), {"hidden"})
        self.assertEqual(saved["shares_pct"]["hidden"], with_modulation["shares_pct"]["hidden"])
        for period in partition.PERIODS:
            self.assertEqual(saved["period_shares_pct"][period],
                             {"hidden": with_modulation["period_shares_pct"][period]["hidden"]})
            self.assertEqual(set(saved["period_variance_pct"][period]), {"hidden"})
        self.assertAlmostEqual(saved["period_shares_pct"]["Response"]["hidden"]["sr"], 100.0,
                               places=4)

    def test_the_untrained_snapshot_is_the_one_before_the_first_update(self):
        first, later = {"w": 1}, {"w": 2}
        self.assertIs(partition.untrained_state_dict(
            {"counters": [0, 4], "state_dicts": [first, later]}), first)
        self.assertIsNone(partition.untrained_state_dict(
            {"counters": [1, 4], "state_dicts": [first, later]}))


class VarianceFigureCase(unittest.TestCase):
    """Run folders of two settings in a temporary twotasks folder, and an empty
    folder for the RNN's file, which a test writes when it draws the RNN."""
    RNN = ("task_seed0_rnn", "Published RNN", "C3")       # run, legend label, color
    #                s   r   t  sr  st  rt srt
    RNN_SHARES = (16, 3, 23, 30, 8, 2, 18)
    #          s   r  t  sr  st  rt srt
    RUNS = {"task_seed1_std": ((70, 2, 6, 2, 14, 0, 6), (20, 9, 3, 50, 6, 1, 11)),
            "task_seed2_std": ((60, 4, 8, 4, 18, 0, 6), (24, 8, 5, 44, 8, 3, 8)),
            "task_seed1_other": ((40, 6, 7, 6, 32, 2, 7), (45, 16, 10, 14, 7, 2, 6))}
    # Before training, the same network on the trials of each run.
    UNTRAINED = {"task_seed1_std": ((30, 40, 10, 2, 9, 5, 4), (25, 38, 10, 10, 9, 3, 5)),
                 "task_seed2_std": ((32, 36, 12, 3, 8, 5, 4), (27, 34, 12, 11, 8, 3, 5)),
                 "task_seed1_other": ((20, 50, 14, 2, 6, 6, 2), (19, 46, 13, 8, 8, 3, 3))}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = (("task_seed1_std", "Standard", "0.6"),
                         ("task_seed1_other", "Other", "C0"))
        for target, value in (("TWOTASKS_DIR", self.root),
                              ("_TWOTASK_RING_SETTINGS", self.settings),
                              ("TWOTASK_RNN_DIR", self.root / "rnn"),
                              ("TWOTASK_DRISCOLL_ANAME", self.RNN[0]),
                              ("_TWOTASK_RING_RNN", self.RNN[1:]),
                              ("OUT_DIR", self.root / "out")):
            patcher = patch.object(paper_plot, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # Without the RNN's file every figure says that it leaves the RNN out.
        printer = patch("builtins.print")
        self.printed = printer.start()
        self.addCleanup(printer.stop)

    def printed_text(self):
        return " ".join(str(call.args[0]) for call in self.printed.call_args_list)

    def write_rnn(self, **kwargs):
        write_rnn_partition(self.root / "rnn", self.RNN[0], self.RNN_SHARES, **kwargs)

    def saved_figure(self, plot):
        """(figure, file name, save message) of a figure function."""
        with patch.object(paper_plot, "_save_fig") as save, \
                patch.object(paper_plot, "_ensure_out_dir"):
            plot()
        figure = save.call_args.args[0]
        self.addCleanup(paper_plot.plt.close, figure)
        figure.set_dpi(300)
        figure.canvas.draw()
        return figure, save.call_args.args[1].name, save.call_args.kwargs["extra"]

    def assert_panels(self, figure, ticks, legend=("Before training", "Standard", "Other")):
        for axis in figure.axes:
            box = axis.get_window_extent()
            np.testing.assert_allclose(np.array([box.width, box.height]) / figure.dpi,
                                       paper_plot._TWOTASK_PANEL_IN, atol=0.01)
            self.assertEqual([tick.get_text().replace("\n", " ")
                              for tick in axis.get_xticklabels()], ticks)
            self.assertEqual(axis.get_ylim(), (0.0, 100.0))
        self.assertEqual([text.get_text() for text in figure.legends[0].get_texts()],
                         list(legend))

    def rnn_points(self, axis):
        """The point groups of the RNN in a panel, by its color."""
        return [group for group in axis.collections
                if isinstance(group, PathCollection) and len(group.get_facecolors())
                and tuple(group.get_facecolors()[0]) == to_rgba(self.RNN[2])]

    @staticmethod
    def points(axis):
        """(values of the hollow points, values of the filled points), sorted,
        and the point groups themselves."""
        dots = [group for group in axis.collections if isinstance(group, PathCollection)]
        hollow = [group for group in dots if len(group.get_facecolors()) == 0]
        filled = [group for group in dots if len(group.get_facecolors()) > 0]

        def values(groups):
            return sorted(float(value) for group in groups for value in group.get_offsets()[:, 1])
        return values(hollow), values(filled), hollow, filled


class TestVariancePartitionSettingsFigure(VarianceFigureCase):
    def write(self, *names, untrained=True):
        for name in names:
            write_partition(self.root / name, self.RUNS[name],
                            self.UNTRAINED[name] if untrained else None)

    def series(self):
        return paper_plot._twotask_variance_series(paper_plot._twotask_variance_group_columns)

    def test_a_factor_is_summed_with_its_interaction_with_time(self):
        self.write(*self.RUNS)
        before, standard, other = self.series()
        self.assertEqual([series[:3] for series in (before, standard, other)],
                         [("Before training", "0.45", False), ("Standard", "0.6", True),
                          ("Other", "C0", True)])
        # Columns: Stimulus (s + st), Rule (r + rt), Stimulus x rule (sr + srt), Time (t).
        np.testing.assert_allclose(standard[3]["hidden"], [[84, 2, 8, 6], [78, 4, 10, 8]])
        np.testing.assert_allclose(standard[3]["w_modulation"], [[26, 10, 61, 3], [32, 11, 52, 5]])
        np.testing.assert_allclose(other[3]["w_modulation"], [[52, 18, 20, 10]])

    def test_the_untrained_networks_are_those_of_the_first_setting(self):
        # The settings start from the same networks, so one set is drawn.
        self.write(*self.RUNS)
        before = self.series()[0]
        np.testing.assert_allclose(before[3]["hidden"], [[39, 45, 6, 10], [40, 41, 7, 12]])
        np.testing.assert_allclose(before[3]["w_modulation"], [[34, 41, 15, 10], [35, 37, 16, 12]])

    def test_pickles_without_an_untrained_network_give_no_untrained_series(self):
        self.write(*self.RUNS, untrained=False)
        self.assertEqual([label for label, *_ in self.series()], ["Standard", "Other"])

    def test_a_run_without_the_pickle_is_left_out(self):
        self.write(*self.RUNS)
        (self.root / "task_seed3_std").mkdir()
        with patch("builtins.print") as printed:
            series = self.series()
        self.assertEqual(series[1][3]["hidden"].shape, (2, 4))
        self.assertIn("task_seed3_std", " ".join(str(call.args[0])
                                                 for call in printed.call_args_list))

    def test_a_setting_without_a_pickle_skips_the_figure(self):
        self.write("task_seed1_std")
        (self.root / "task_seed1_other").mkdir()
        with patch.object(paper_plot, "_save_fig") as save, patch("builtins.print"):
            paper_plot.plot_two_task_variance_partition_settings()
        save.assert_not_called()
        self.assertFalse((self.root / "out").exists())

    def test_the_panels_have_the_shared_size_and_one_point_per_network(self):
        self.write(*self.RUNS)
        figure, name, message = self.saved_figure(
            paper_plot.plot_two_task_variance_partition_settings)
        self.assertEqual(name, "twotask_variance_partition_settings.png")
        self.assert_panels(figure, ["Stimulus", "Rule", "Stimulus \u00d7 rule", "Time"])
        self.assertEqual(figure.axes[0].get_ylabel(), "Share of variance (%)")
        # Four groups, each with the two untrained networks (hollow), the two
        # networks of one setting and the one of the other (filled).
        before, trained, hollow, filled = self.points(figure.axes[1])
        self.assertEqual([len(group.get_offsets()) for group in hollow], [2, 2, 2, 2])
        self.assertEqual(sorted(len(group.get_offsets()) for group in filled),
                         [1, 1, 1, 1, 2, 2, 2, 2])
        self.assertEqual(trained, sorted([26, 10, 61, 3, 32, 11, 52, 5, 52, 18, 20, 10]))
        self.assertEqual(before, sorted([34, 41, 15, 10, 35, 37, 16, 12]))
        # The untrained rings stand left of the trained points of their group.
        self.assertLess(hollow[0].get_offsets()[:, 0].max(), filled[0].get_offsets()[:, 0].min())
        self.assertIn("Standard (n=2): Stimulus 29 (26 to 32), Rule 10 (10 to 11), "
                      "Stimulus \u00d7 rule 56 (52 to 61)", message)
        self.assertIn("Before training (n=2)", message)
        self.assertNotIn("of the trial's variance", message)
        # No file of the RNN here: it is named as left out, not drawn.
        self.assertNotIn(self.RNN[1], message)
        self.assertIn(f"{self.RNN[1]} left out", self.printed_text())
        self.assertIn("two_task_rnn/rnn_variance_partition.py", self.printed_text())

    def test_the_published_rnn_is_a_diamond_in_the_hidden_panel_only(self):
        self.write(*self.RUNS)
        self.write_rnn()
        *_, rnn = self.series()
        self.assertEqual(rnn[:3], (*self.RNN[1:], True))
        self.assertEqual(set(rnn[3]), {"hidden"})
        np.testing.assert_allclose(rnn[3]["hidden"], [[24, 5, 48, 23]])

        figure, _, message = self.saved_figure(
            paper_plot.plot_two_task_variance_partition_settings)
        self.assert_panels(figure, ["Stimulus", "Rule", "Stimulus \u00d7 rule", "Time"],
                           legend=("Before training", "Standard", "Other", self.RNN[1]))
        self.assertNotIn("left out", self.printed_text())
        hidden, synapses = figure.axes
        diamonds = self.rnn_points(hidden)
        self.assertEqual([group.get_offsets()[:, 1].tolist() for group in diamonds],
                         [[24.0], [5.0], [48.0], [23.0]])
        self.assertTrue(all(len(group.get_paths()[0].vertices) == 5 for group in diamonds))
        self.assertEqual(self.rnn_points(synapses), [])
        # It stands right of the MPN series of its group, inside the group.
        for column, diamond in enumerate(diamonds):
            others = np.concatenate([
                group.get_offsets()[:, 0] for group in hidden.collections
                if isinstance(group, PathCollection) and group not in diamonds])
            others = others[np.abs(others - column) < 0.5]
            self.assertLess(others.max(), diamond.get_offsets()[0, 0])
            self.assertLess(diamond.get_offsets()[0, 0], column + 0.5)
        # A dash for the median of the two series of two networks, in each group;
        # none for a single network.
        self.assertEqual(len(hidden.lines), 8)
        self.assertIn(f"Hidden, {self.RNN[1]} (n=1): Stimulus 24, Rule 5, "
                      "Stimulus \u00d7 rule 48, Time 23;", message)
        self.assertNotIn(f"Modulated synapses, {self.RNN[1]}", message)

    def test_the_rnn_leaves_the_synapse_panel_as_it_is_without_it(self):
        self.write(*self.RUNS)
        without = self.saved_figure(paper_plot.plot_two_task_variance_partition_settings)[0]
        self.write_rnn()
        with_rnn = self.saved_figure(paper_plot.plot_two_task_variance_partition_settings)[0]
        for before, after in zip(without.axes[1].collections, with_rnn.axes[1].collections):
            np.testing.assert_allclose(before.get_offsets(), after.get_offsets())


class TestVariancePartitionPeriodsFigure(VarianceFigureCase):
    # Per run and period, the Stimulus x rule share (sr + srt) of (hidden, W.M),
    # then the same of the untrained network and the variance of the period.
    SHARED = (60, 10, 10, 0, 10, 10, 0)

    @staticmethod
    def with_interaction(hidden, modulation):
        """Seven shares of (hidden, W.M) whose sr + srt are the given values."""
        return tuple((60 - value, 10, 10, value - 4, 10, 10, 4) for value in (hidden, modulation))

    def write(self, *names, periods=True):
        trained = {"task_seed1_std": {"Stimulus": (6, 58), "Memory": (5, 64), "Response": (54, 66)},
                   "task_seed2_std": {"Stimulus": (8, 62), "Memory": (7, 60), "Response": (56, 68)},
                   "task_seed1_other": {"Stimulus": (9, 19), "Memory": (23, 22),
                                        "Response": (55, 24)}}
        untrained = {"Stimulus": (11, 16), "Memory": (12, 18), "Response": (10, 15)}
        sizes = {"Context": (1, 2), "Stimulus": (60, 35), "Memory": (24, 45), "Response": (11, 15)}
        for name in names:
            def per_period(values):
                return {"Context": (self.SHARED, self.SHARED),
                        **{period: self.with_interaction(*pair) for period, pair in values.items()}}
            write_partition(
                self.root / name, self.RUNS[name], self.UNTRAINED[name],
                periods=per_period(trained[name]) if periods else None,
                untrained_periods=per_period(untrained) if periods else None,
                sizes=sizes if periods else None)

    def test_the_interaction_share_of_each_period_after_the_context(self):
        self.write(*self.RUNS)
        before, standard, other = paper_plot._twotask_variance_series(
            paper_plot._twotask_variance_period_columns)
        # Columns: Stimulus, Memory, Response.
        np.testing.assert_allclose(standard[3]["hidden"], [[6, 5, 54], [8, 7, 56]])
        np.testing.assert_allclose(standard[3]["w_modulation"], [[58, 64, 66], [62, 60, 68]])
        np.testing.assert_allclose(other[3]["hidden"], [[9, 23, 55]])
        np.testing.assert_allclose(before[3]["w_modulation"], [[16, 18, 15], [16, 18, 15]])

    def test_a_pickle_without_the_periods_is_left_out(self):
        self.write("task_seed1_std", "task_seed1_other")
        write_partition(self.root / "task_seed2_std", self.RUNS["task_seed2_std"])
        with patch("builtins.print") as printed:
            series = paper_plot._twotask_variance_series(
                paper_plot._twotask_variance_period_columns)
        self.assertEqual(series[1][3]["hidden"].shape, (1, 3))
        self.assertIn("task_seed2_std", " ".join(str(call.args[0])
                                                 for call in printed.call_args_list))
        # The whole-trial figure still reads that run.
        whole = paper_plot._twotask_variance_series(paper_plot._twotask_variance_group_columns)
        self.assertEqual(whole[1][3]["hidden"].shape, (2, 4))

    def test_a_run_with_a_drawn_period_that_does_not_vary_is_left_out(self):
        self.write(*self.RUNS)
        path = self.root / "task_seed2_std" / "variance_partition_task_seed2_std.pkl"
        saved = pickle.loads(path.read_bytes())
        saved["period_shares_pct"]["Memory"]["hidden"] = None
        path.write_bytes(pickle.dumps(saved))
        with patch("builtins.print"):
            series = paper_plot._twotask_variance_series(
                paper_plot._twotask_variance_period_columns)
        self.assertEqual(series[1][3]["w_modulation"].shape, (1, 3))

    def test_pickles_without_the_periods_skip_the_figure(self):
        self.write(*self.RUNS, periods=False)
        with patch.object(paper_plot, "_save_fig") as save, patch("builtins.print") as printed:
            paper_plot.plot_two_task_variance_partition_periods()
        save.assert_not_called()
        self.assertEqual(sum("Skipped" in str(call.args[0]) for call in printed.call_args_list), 1)

    def test_the_figure_follows_the_share_through_the_trial(self):
        self.write(*self.RUNS)
        figure, name, message = self.saved_figure(
            paper_plot.plot_two_task_variance_partition_periods)
        self.assertEqual(name, "twotask_variance_partition_periods.png")
        self.assert_panels(figure, ["Stimulus", "Memory", "Response"])
        self.assertEqual(figure.axes[0].get_ylabel(),
                         "Stimulus \u00d7 rule\nshare of variance (%)")
        before, trained, hollow, filled = self.points(figure.axes[0])
        self.assertEqual([len(group.get_offsets()) for group in hollow], [2, 2, 2])
        self.assertEqual(trained, sorted([6, 5, 54, 8, 7, 56, 9, 23, 55]))
        self.assertEqual(before, sorted([11, 12, 10] * 2))
        self.assertIn("Hidden, Standard (n=2): Stimulus 7 (6 to 8) [60% of the trial's variance], "
                      "Memory 6 (5 to 7) [24% of the trial's variance], "
                      "Response 55 (54 to 56) [11% of the trial's variance]", message)
        self.assertIn("Modulated synapses, Other (n=1): Stimulus 19 "
                      "[35% of the trial's variance]", message)

    RNN_PERIODS = {"Context": (0, 66, 34, 0, 0, 0, 0), "Stimulus": (30, 6, 9, 31, 12, 2, 10),
                   "Memory": (12, 1, 0, 80, 1, 0, 6), "Response": (6, 0, 22, 60, 2, 0, 10)}
    RNN_SIZES = {"Context": 2, "Stimulus": 48, "Memory": 21, "Response": 14}

    def test_the_published_rnn_joins_the_hidden_panel(self):
        self.write(*self.RUNS)
        self.write_rnn(periods=self.RNN_PERIODS, sizes=self.RNN_SIZES)
        figure, _, message = self.saved_figure(
            paper_plot.plot_two_task_variance_partition_periods)
        self.assert_panels(figure, ["Stimulus", "Memory", "Response"],
                           legend=("Before training", "Standard", "Other", self.RNN[1]))
        self.assertEqual([group.get_offsets()[:, 1].tolist()
                          for group in self.rnn_points(figure.axes[0])], [[41.0], [86.0], [70.0]])
        self.assertEqual(self.rnn_points(figure.axes[1]), [])
        self.assertIn(f"Hidden, {self.RNN[1]} (n=1): Stimulus 41 "
                      "[48% of the trial's variance], Memory 86 "
                      "[21% of the trial's variance]", message)
        # The other series keep their own period sizes.
        self.assertIn("Hidden, Standard (n=2): Stimulus 7 (6 to 8) [60% of the trial's variance]",
                      message)

    def test_an_rnn_file_without_the_periods_is_left_out_of_this_figure(self):
        self.write(*self.RUNS)
        self.write_rnn()
        figure, _, message = self.saved_figure(
            paper_plot.plot_two_task_variance_partition_periods)
        self.assert_panels(figure, ["Stimulus", "Memory", "Response"])
        self.assertNotIn(self.RNN[1], message)
        self.assertIn(f"{self.RNN[1]} left out", self.printed_text())
        # The whole-trial figure still reads it.
        whole = paper_plot._twotask_variance_series(paper_plot._twotask_variance_group_columns)
        self.assertEqual(whole[-1][0], self.RNN[1])


if __name__ == "__main__":
    unittest.main()
