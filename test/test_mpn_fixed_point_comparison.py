"""Tests of two_task_rnn/mpn_fixed_point_comparison.py: the comparison of the
two tasks' rings and the summary over the runs.

The script only reads and prints. The tests give it rings built here; the one
test that runs `main` points it at an empty temporary folder.
"""
import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
N_FEATURES = 6
ANGLES = 2 * np.pi * np.arange(8) / 8


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "mpn_fixed_point_comparison",
        REPO_ROOT / "two_task_rnn" / "mpn_fixed_point_comparison.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ring(axes=(0, 1), radius=1.0, centre=0.0):
    """Eight points on a circle in the plane of two feature axes."""
    points = np.full((len(ANGLES), N_FEATURES), float(centre))
    points[:, axes[0]] += radius * np.cos(ANGLES)
    points[:, axes[1]] += radius * np.sin(ANGLES)
    return points


def stimulus_input(channels):
    """Held Stimulus input of eight angles with the stimulus in two channels."""
    inputs = np.zeros((len(ANGLES), 7))
    inputs[:, channels[0]] = np.cos(ANGLES)
    inputs[:, channels[1]] = np.sin(ANGLES)
    return inputs


def dense_file(anti_memory, anti_channels=(1, 2)):
    """Dense fixed points of the two rules: MemoryPro on the ring of axes
    (0, 1) in both periods, MemoryAnti there in the Stimulus period and on
    `anti_memory` in the Memory period."""
    def rule(memory, channels):
        entry = {"stim": np.arange(len(ANGLES))}
        return {"results": {
            "longstimulus": dict(entry, fixed_hidden=ring(),
                                 const_input=stimulus_input(channels)),
            "longdelay": dict(entry, fixed_hidden=memory, const_input=np.zeros((8, 7)))}}
    return {"delaygo": rule(ring(), (1, 2)), "delayanti": rule(anti_memory, anti_channels)}


def interpolation_file(anti_memory):
    """Interpolation fixed points at alpha 0 (MemoryAnti) and 1 (MemoryPro),
    the same rings in the three representations."""
    def period(anti):
        return {key: np.stack([anti, ring()]) for key in ("fixed_hidden", "fixed_WM", "fixed_M")}
    return {"results": {"longstimulus": period(ring()), "longdelay": period(anti_memory)}}


class TestPairValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = _load_script()

    def test_the_same_ring_has_cosine_one_and_no_offset(self):
        values = self.script.pair_values(ring(), ring())
        self.assertAlmostEqual(values["cos_same"], 1.0)
        self.assertAlmostEqual(values["cos_opp"], -1.0)
        self.assertAlmostEqual(values["offset"], 0.0)

    def test_rings_in_orthogonal_planes_have_cosine_zero(self):
        values = self.script.pair_values(ring(), ring(axes=(2, 3)))
        self.assertAlmostEqual(values["cos_same"], 0.0)

    def test_the_offset_is_the_distance_of_the_centres_in_ring_radii(self):
        # The centres differ by 3 in each of the 6 features; both radii are 2.
        values = self.script.pair_values(ring(radius=2.0), ring(radius=2.0, centre=3.0))
        self.assertAlmostEqual(values["offset"], 3.0 * np.sqrt(N_FEATURES) / 2.0)
        self.assertAlmostEqual(values["cos_same"], 1.0)

    def test_one_point_for_every_stimulus_is_not_a_ring(self):
        point = np.ones((len(ANGLES), N_FEATURES))
        self.assertIsNone(self.script.pair_values(point, point))
        self.assertIn("no ring", self.script.pair_line(point, point))


class TestSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = _load_script()
        cls.headers = [column[0] for column in cls.script.SUMMARY_COLUMNS]

    def row(self, anti_memory, anti_channels=(1, 2)):
        return self.script.summary_row(dense_file(anti_memory, anti_channels),
                                       interpolation_file(anti_memory), i_pro=1, i_anti=0)

    def test_stimulus_channels_are_those_that_change_between_stimulus_and_memory(self):
        results = dense_file(ring(), anti_channels=(3, 4))["delayanti"]["results"]
        self.assertEqual(self.script.stimulus_channels(results), (3, 4))

    def test_a_row_holds_the_cosines_of_both_solvers(self):
        values, same_channels = self.row(ring(axes=(2, 3)))
        row = dict(zip(self.headers, values))
        self.assertTrue(same_channels)
        for header in ("I hid Stim", "I W.M Stim", "I M Stim", "D hid Stim"):
            self.assertAlmostEqual(row[header], 1.0, msg=header)
        for header in ("I hid Mem", "I W.M Mem", "I M Mem", "D hid Mem"):
            self.assertAlmostEqual(row[header], 0.0, msg=header)
        self.assertAlmostEqual(row["I offs Mem"], 0.0)

    def test_templates_in_different_channels_are_marked(self):
        self.assertFalse(self.row(ring(), anti_channels=(3, 4))[1])

    def test_the_setting_lines_leave_the_marked_runs_out_of_the_dense_columns(self):
        rows = {"task_seed1_tagA": self.row(ring()),                               # cosine 1
                "task_seed2_tagA": self.row(ring(axes=(2, 3))),                    # cosine 0
                "task_seed3_tagA": self.row(ring(axes=(1, 0)), anti_channels=(3, 4)),
                "task_seed1_tagB": self.row(ring())}
        self.assertAlmostEqual(dict(zip(self.headers, rows["task_seed3_tagA"][0]))["D hid Mem"],
                               0.0)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.script.print_summary(rows)
        lines = printed.getvalue().splitlines()

        run_lines = [line for line in lines if line.startswith("task_seed")]
        self.assertEqual(len(run_lines), len(rows) + 1)       # four runs, one setting line
        self.assertTrue(run_lines[2].endswith("different channels"))
        self.assertIn("task_seed*_tagA: 3 runs, D columns over the 2 with templates",
                      "\n".join(lines))
        self.assertNotIn("task_seed*_tagB", "\n".join(lines))  # one run is not a range

        memory = {label: dict(zip(self.headers, map(float, line.split()[1:])))
                  for label in ("lowest", "median", "highest")
                  for line in lines if line.strip().startswith(label)}
        # Interpolation, three runs: cosines 1, 0 and 0 (the ring of swapped axes
        # runs the other way round, which the mean cosine of 8 angles gives as 0).
        self.assertEqual([memory[label]["I hid Mem"] for label in ("lowest", "median", "highest")],
                         [0.0, 0.0, 1.0])
        # Dense, the two runs with templates in the same channels: 1 and 0.
        self.assertEqual([memory[label]["D hid Mem"] for label in ("lowest", "median", "highest")],
                         [0.0, 0.5, 1.0])

    def test_no_run_gives_no_summary(self):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.script.print_summary({})
        self.assertEqual(printed.getvalue(), "")


class TestMain(unittest.TestCase):
    def test_a_run_without_pickles_is_named_and_left_out_of_the_summary(self):
        script = _load_script()
        with tempfile.TemporaryDirectory() as folder:
            script.RUN_DIR = Path(folder)
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                script.main(["task_seed1_tagA"])
        text = printed.getvalue()
        self.assertIn("-- delaygo: pickle not there yet", text)
        self.assertIn("INTERPOLATION SOLVER: pickle not there yet", text)
        self.assertNotIn("SUMMARY", text)


if __name__ == "__main__":
    unittest.main()
