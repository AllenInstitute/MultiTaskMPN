"""The names paper_plot gives to direction channels, periods and seeds."""

import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import _bootstrap  # noqa: F401
import paper_plot
from core import mpn_tasks

CONFIG = {"n_eachring": 8}


def _direction_channels(label):
    """The two input channels the task generator writes for direction `label`."""
    prefs = mpn_tasks.get_prefs(CONFIG)
    trial = SimpleNamespace(pref=prefs, in_out_mode="low_dim")
    return mpn_tasks.Trial.add_x_loc(trial, prefs[label])


def _response_channels(label):
    """The two output channels the task generator writes for direction `label`."""
    prefs = mpn_tasks.get_prefs(CONFIG)
    trial = SimpleNamespace(pref=prefs, in_out_mode="low_dim", config={"loss_type": "lsq"})
    return mpn_tasks.Trial.add_y_loc(trial, prefs[label])


class DirectionChannelNameTests(unittest.TestCase):
    """Stimulus 2 is at 90 degrees, so its sin channel holds 1 and its cos
    channel 0; every name is checked against the generator's own channels."""

    def _saved_figures(self, function, **patches):
        with patch.multiple(paper_plot, **patches), \
                patch.object(paper_plot, "_ensure_out_dir"), \
                patch.object(paper_plot, "_save_fig") as save:
            function()
        for call in save.call_args_list:
            self.addCleanup(paper_plot.plt.close, call.args[0])
        return [call.args[0] for call in save.call_args_list]

    def test_the_generator_writes_sin_then_cos(self):
        for channels in (_direction_channels, _response_channels):
            np.testing.assert_allclose(channels(2), [1, 0], atol=1e-12)
            np.testing.assert_allclose(channels(4), [0, -1], atol=1e-12)

    def test_example_trial_lines_are_named_after_their_channel(self):
        n_steps = 12
        inputs = np.zeros((n_steps, 6))
        inputs[3:6, 3:5] = _direction_channels(2)        # modality 2
        output = np.zeros((n_steps, 3))
        output[8:, 1:] = _response_channels(2)
        trial = {"dt": 40, "input": inputs, "net_output": output, "target_output": output,
                 "output_labels": ["Fixation", "Output Sin", "Output Cos"],
                 "stimulus_start": 3, "stimulus_end": 6, "response_start": 8}
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            run_dir.mkdir()
            (run_dir / "example_trial_run.pkl").write_bytes(pickle.dumps(trial))
            input_figure, output_figure = self._saved_figures(
                paper_plot.plot_onetask_example_trial, ONETASK_DIR=Path(directory),
                ONETASK_INPUT_ANAME="run", ONETASK_OUTPUT_ANAME="run")

        def last_values(figure, step):
            return {line.get_label(): float(line.get_ydata()[step])
                    for axis in figure.axes for line in axis.lines
                    if len(line.get_ydata()) == n_steps}

        stimulus = last_values(input_figure, 4)
        self.assertAlmostEqual(stimulus["Mod2 sin"], 1.0)
        self.assertAlmostEqual(stimulus["Mod2 cos"], 0.0)
        response = last_values(output_figure, -1)
        self.assertAlmostEqual(response[r"$\sin\theta$"], 1.0)
        self.assertAlmostEqual(response[r"$\cos\theta$"], 0.0)

    def test_stimulus_angle_is_the_generators_direction(self):
        for label in range(8):
            trial = np.zeros((4, 7))
            trial[1:3, 1:3] = _direction_channels(label)
            self.assertEqual(paper_plot._twotask_stimulus_angle(trial, 1), 45.0 * label)

    def test_gram_matrix_names_follow_the_channel_order_of_old_and_new_pickles(self):
        named_right = ["Fixon", "Stim 1 Sin", "Stim 1 Cos", "Stim 2 Sin", "Stim 2 Cos",
                       "Task 1", "Task 2"]
        saved_before = ["Fixon", "Stim 1 Cos", "Stim 1 Sin", "Stim 2 Cos", "Stim 2 Sin",
                        "Task 1", "Task 2"]
        for keys in (named_right, saved_before):
            self.assertEqual(paper_plot._sin_cos_channel_names(keys), named_right)


class PeriodAndSeedNameTests(unittest.TestCase):
    def test_period_display_keeps_the_note_in_parentheses(self):
        for saved, shown in (("Fixation (memory seed)", "Context (memory seed)"),
                             ("Delay (naive seeds)", "Memory (naive seeds)"),
                             ("Delay", "Memory"), ("Response", "Response"),
                             ("Stimulus (trajectory seeds)", "Stimulus (trajectory seeds)")):
            self.assertEqual(paper_plot._period_display(saved), shown)
        self.assertEqual(paper_plot._period_key_display("longdelay"), "Memory")
        self.assertEqual(paper_plot._period_key_display("longresponse"), "Response")

    def test_seed_legend_shows_no_saved_key(self):
        for source, shown in (("longdelay", "Memory seed"), ("naive_rank1", "naive seeds"),
                              ("naive_random", "naive seeds"),
                              ("traj_noise", "trajectory seeds")):
            entry = {"is_diagonal": False, "seed_source": source}
            self.assertEqual(paper_plot._grad_fp_seed_label(entry), shown)

    def test_sibling_delay_period_is_named_as_in_the_heatmaps(self):
        self.assertEqual(paper_plot._SIBLING_DELAY_PERIOD_NAME,
                         paper_plot._PHASE_DISPLAY["delay1"])

    def test_two_task_cumulative_variance_names_the_tasks(self):
        entry = {"cumvar": np.linspace(0, 1, 2 * 4 * 5).reshape(2, 4, 5),
                 "period_names": ["context", "stim", "delay", "resp"],
                 "task_names": ["Go", "Anti"]}
        with patch.object(paper_plot, "_ensure_out_dir"), \
                patch.object(paper_plot, "_load_twotask_glob_or_skip",
                             return_value={"hidden": entry}), \
                patch.object(paper_plot, "_save_fig") as save:
            paper_plot.plot_two_task_pc_cumvar()
        figure = save.call_args.args[0]
        self.addCleanup(paper_plot.plt.close, figure)
        self.assertEqual([axis.get_title() for axis in figure.axes],
                         ["MemoryPro", "MemoryAnti"])


if __name__ == "__main__":
    unittest.main()
