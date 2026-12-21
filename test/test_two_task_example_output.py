"""Checks for the two-task example-output figure of paper_plot."""

import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

import _bootstrap  # noqa: F401
import paper_plot


def _trial_input(stimulus_deg, modality=0, n_steps=12):
    """Input of one trial without the fixation-off channel: fixation on
    channel 0 until step 9, the stimulus on steps 3 to 5 of one modality."""
    trial = np.zeros((n_steps, 7))
    trial[:9, 0] = 1.0
    first = 1 + 2 * modality
    trial[3:6, first:first + 2] = [np.sin(np.radians(stimulus_deg)),
                                   np.cos(np.radians(stimulus_deg))]
    return trial


class TwoTaskExampleOutputTests(unittest.TestCase):
    def test_picks_take_the_rules_in_turn_at_spread_directions(self):
        # Two trials of every [direction, rule] pair, the rule 0 block first.
        labels = np.array([[stim, rule] for rule in (0, 1)
                           for stim in range(8) for _ in range(2)])
        picks = paper_plot._twotask_example_picks(labels, n_stim=8, n_trials=5)

        self.assertEqual(labels[picks].tolist(),
                         [[0, 0], [1, 1], [3, 0], [4, 1], [6, 0]])
        # The first trial of each pair.
        self.assertEqual(picks, [0, 18, 6, 24, 12])

    def test_a_direction_not_drawn_for_its_rule_is_left_out(self):
        labels = np.array([[0, 0], [3, 0], [6, 0], [4, 1]])   # no [1, 1]
        picks = paper_plot._twotask_example_picks(labels, n_stim=8, n_trials=5)

        self.assertEqual(labels[picks].tolist(), [[0, 0], [3, 0], [4, 1], [6, 0]])

    def test_periods_are_read_from_the_input(self):
        spans = paper_plot._twotask_trial_periods(_trial_input(115), shift_index=1)

        self.assertEqual([(start, end) for start, end, _ in spans],
                         [(0, 3), (3, 6), (6, 9), (9, None)])
        self.assertEqual([color for _, _, color in spans],
                         list(paper_plot._ONETASK_PERIOD_COLORS))

    def test_a_trial_without_stimulus_or_response_has_no_periods(self):
        no_stimulus = _trial_input(0)
        no_stimulus[:, 1:5] = 0.0
        no_response = _trial_input(0)
        no_response[:, 0] = 1.0

        self.assertEqual(paper_plot._twotask_trial_periods(no_stimulus, 1), [])
        self.assertEqual(paper_plot._twotask_trial_periods(no_response, 1), [])

    def test_stimulus_angle_comes_from_the_modality_that_carries_it(self):
        self.assertEqual(
            paper_plot._twotask_stimulus_angle(_trial_input(225, modality=1), 1), 225.0)
        self.assertEqual(
            paper_plot._twotask_stimulus_angle(_trial_input(135, modality=0), 1), 135.0)
        # A direction of 0 degrees does not come out as 360.
        self.assertEqual(
            paper_plot._twotask_stimulus_angle(_trial_input(-1e-9), 1), 0.0)

    def test_figure_has_one_column_per_trial_in_ms(self):
        rng = np.random.default_rng(3)
        trials = []
        for rule, angle in (("MemoryPro", 0.0), ("MemoryAnti", 45.0), ("MemoryPro", 135.0)):
            target = rng.uniform(-1, 1, size=(12, 3))
            trials.append({
                "rule": rule, "stimulus_angle": angle,
                "periods": paper_plot._twotask_trial_periods(_trial_input(angle), 1),
                "target": target, "output": target + 0.1})
        trials[1]["output"] = trials[1]["output"] * 2.0      # an overshooting network

        with patch.object(paper_plot, "_save_fig") as save_fig:
            paper_plot._draw_twotask_example_output(
                {"dt": 40, "trials": trials}, "unused.png")
        fig = save_fig.call_args[0][0]
        self.addCleanup(plt.close, fig)
        axs = np.array(fig.axes).reshape(2, 3)

        self.assertEqual([ax.get_title() for ax in axs[0]],
                         ["MemoryPro\nstimulus 0°", "MemoryAnti\nstimulus 45°",
                          "MemoryPro\nstimulus 135°"])
        self.assertEqual([ax.get_ylabel() for ax in axs[:, 0]], ["Fixation", "Response"])
        # Fixation: target and output; response: target and output of cos and sin.
        self.assertEqual([len([line for line in ax.lines if len(line.get_xdata()) == 12])
                          for ax in axs[:, 0]], [2, 4])
        # Time axis in ms, and the y range covers the overshooting output.
        self.assertEqual(axs[1, 0].get_xlim(), (0.0, 11 * 40.0))
        self.assertGreaterEqual(axs[0, 0].get_ylim()[1],
                                float(np.abs(trials[1]["output"]).max()))
        # The dashed period lines sit at the period starts, in ms.
        boundaries = sorted(line.get_xdata()[0] for line in axs[0, 0].lines
                            if len(line.get_xdata()) == 2 and line.get_xdata()[0] > 0)
        self.assertEqual(boundaries, [3 * 40, 6 * 40, 9 * 40])


if __name__ == "__main__":
    unittest.main()
