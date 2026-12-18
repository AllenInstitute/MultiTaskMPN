"""The fixed-point analyses run on the GPU by default (core/compute_device.py).

A process that sees no GPU stops instead of solving on the CPU, unless the
CPU is allowed with --allow-cpu. The scripts that solve fixed points take
their device from that one function, and the two-task analysis stops before
it touches a run folder."""

import argparse
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import _bootstrap  # noqa: F401
import torch

import compute_device

REPO_ROOT = Path(__file__).resolve().parents[1]
# Every script that solves fixed points with the shared solvers.
FIXED_POINT_SCRIPTS = (
    "two_task/two_task_analysis.py",
    "one_task/one_task_analysis.py",
    "one_task/one_task_rnn_analysis.py",
    "multiple_task/sibling_fixed_point_analysis.py",
    "two_task_rnn/rnn_two_task_fixed_points.py",
    "two_task_rnn/rnn_two_task_interp_fixed_points.py",
    "two_task_rnn/mpn_settle_check.py",
    "two_task_rnn/mpn_context_hold.py",
    "two_task_rnn/mpn_plateau_stop_check.py",
)


class FixedPointDeviceTests(unittest.TestCase):
    def test_gpu_is_returned_when_one_is_visible(self):
        with patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(compute_device.fixed_point_device(), torch.device("cuda"))
            self.assertEqual(compute_device.fixed_point_device(allow_cpu=True),
                             torch.device("cuda"))

    def test_without_gpu_it_raises_and_names_the_option(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "--allow-cpu"):
                compute_device.fixed_point_device()

    def test_without_gpu_the_cpu_is_used_only_when_allowed(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(compute_device.fixed_point_device(allow_cpu=True),
                             torch.device("cpu"))


class AllowCpuOptionTests(unittest.TestCase):
    def test_parser_option_is_off_by_default(self):
        parser = argparse.ArgumentParser()
        compute_device.add_allow_cpu_argument(parser)
        self.assertFalse(parser.parse_args([]).allow_cpu)
        self.assertTrue(parser.parse_args(["--allow-cpu"]).allow_cpu)

    def test_positional_arguments_are_split_from_the_option(self):
        self.assertEqual(compute_device.split_allow_cpu(["run_a", "3"]),
                         (["run_a", "3"], False))
        self.assertEqual(compute_device.split_allow_cpu(["run_a", "--allow-cpu", "3"]),
                         (["run_a", "3"], True))
        self.assertEqual(compute_device.split_allow_cpu([]), ([], False))


class ScriptWiringTests(unittest.TestCase):
    def test_every_fixed_point_script_takes_its_device_from_the_helper(self):
        for script in FIXED_POINT_SCRIPTS:
            with self.subTest(script=script):
                source = (REPO_ROOT / script).read_text()
                self.assertIn("fixed_point_device(allow_cpu=", source)

    def test_pipelines_forward_the_option_to_the_analysis(self):
        for script in ("two_task/run_two_task_pipeline.py",
                       "one_task/run_one_task_pipeline.py"):
            with self.subTest(script=script):
                source = (REPO_ROOT / script).read_text()
                self.assertIn('analysis_args.append("--allow-cpu")', source)

    def test_two_task_analysis_stops_without_a_gpu_before_touching_a_run(self):
        """Run from an empty folder with the GPUs hidden: the script exits
        with an error that names the option and creates nothing."""
        with tempfile.TemporaryDirectory() as tmp:
            completed = subprocess.run(
                [sys.executable, str(REPO_ROOT / "two_task" / "two_task_analysis.py"),
                 "--aname", "no_such_run"],
                cwd=tmp, text=True, capture_output=True, timeout=600,
                env={**os.environ, "MPLBACKEND": "Agg", "CUDA_VISIBLE_DEVICES": ""})
            self.assertNotEqual(completed.returncode, 0,
                                completed.stdout + completed.stderr)
            self.assertIn("--allow-cpu", completed.stderr)
            self.assertNotIn("Analyzing", completed.stdout)
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
