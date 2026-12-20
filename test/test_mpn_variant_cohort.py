"""Tests of two_task_rnn/run_mpn_variant_cohort.py: the driver that trains and
analyzes the two-task MPN variant one network after the other.

Every test works in a temporary directory with the trainer and the analysis
replaced by stand-ins, so no real output folder is touched and nothing is
trained.
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_driver():
    spec = importlib.util.spec_from_file_location(
        "run_mpn_variant_cohort", REPO_ROOT / "two_task_rnn" / "run_mpn_variant_cohort.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StandIns:
    """Stand-ins for the two commands: the trainer writes the run's four
    files, the analysis prints one line. Each exits with a given code."""

    def __init__(self, driver, train_code=0, analysis_code=0, analysis_text="analysis ran"):
        self.driver = driver
        self.train_code, self.analysis_code = train_code, analysis_code
        self.analysis_text = analysis_text

    def train_command(self, seed):
        run = self.driver.run_name(seed)
        names = [template.format(run=run) for template in self.driver.RUN_FILES]
        write = "".join(f"open(r'{self.driver.TRAIN_DIR / name}', 'w').write('x');"
                        for name in names) if self.train_code == 0 else ""
        return [sys.executable, "-c", f"{write}print('trained'); raise SystemExit({self.train_code})"]

    def analysis_command(self, seed):
        return [sys.executable, "-c",
                f"print({self.analysis_text!r}); raise SystemExit({self.analysis_code})"]


class CohortDriverTests(unittest.TestCase):
    def setUp(self):
        self.driver = _load_driver()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._cwd = os.getcwd()
        os.chdir(self._tmp.name)                    # before anything is written
        self.addCleanup(os.chdir, self._cwd)
        self.driver.TRAIN_DIR.mkdir()

    def _use(self, **kwargs):
        stand_ins = _StandIns(self.driver, **kwargs)
        self.driver.train_command = stand_ins.train_command
        self.driver.analysis_command = stand_ins.analysis_command

    def test_run_name_and_commands_follow_the_variant_setting(self):
        self.assertEqual(self.driver.run_name(21), "delaygofamily_seed21_mpnw1e6a01+hidden200")
        train = self.driver.train_command(21)
        self.assertEqual(train[2:], ["two_task_rnn/mpn_two_task_variant.py", "--seed", "21",
                                     "--tag", "w1e6a01", "--reg", "1e-6", "--act-reg", "0.1"])
        analysis = self.driver.analysis_command(21)
        self.assertEqual(analysis[2:], ["two_task/two_task_analysis.py", "--aname",
                                        "delaygofamily_seed21_mpnw1e6a01+hidden200",
                                        "--fp-settle-ms", "100000"])

    def test_default_seeds_are_those_of_the_standard_networks(self):
        self.assertEqual(self.driver.STANDARD_SEEDS,
                         (21, 353, 487, 591, 593, 597, 613, 665, 800, 922))

    def test_a_seed_is_trained_copied_and_analyzed(self):
        self._use()
        self.assertEqual(self.driver.process_seed(21), "done")
        run = self.driver.run_name(21)
        for template in self.driver.RUN_FILES:
            self.assertTrue((self.driver.ANALYSIS_DIR / run / template.format(run=run)).exists())
        self.assertTrue(self.driver.finished_cleanly(self.driver.train_log(21)))
        self.assertTrue(self.driver.finished_cleanly(self.driver.analysis_log(21)))
        self.assertIn("analysis ran", self.driver.analysis_log(21).read_text())

    def test_a_finished_seed_is_not_run_again(self):
        self._use()
        self.driver.process_seed(21)
        self._use(train_code=3, analysis_code=3)       # would fail if they ran
        self.assertEqual(self.driver.process_seed(21), "done before")

    def test_a_failed_analysis_is_run_again_without_retraining(self):
        self._use(analysis_code=1)
        self.assertEqual(self.driver.process_seed(21), "analysis failed")
        self.assertFalse(self.driver.finished_cleanly(self.driver.analysis_log(21)))
        self._use(train_code=3)                        # the trainer must not run
        self.assertEqual(self.driver.process_seed(21), "done")

    def test_a_failed_training_stops_that_seed(self):
        self._use(train_code=2)
        self.assertEqual(self.driver.process_seed(21), "training failed")
        self.assertFalse(self.driver.analysis_log(21).exists())
        self.assertFalse((self.driver.ANALYSIS_DIR / self.driver.run_name(21)).exists())

    def test_skip_analysis_trains_only_and_a_later_run_analyzes(self):
        self._use(analysis_code=3)                     # the analysis must not run
        self.assertEqual(self.driver.process_seed(21, skip_analysis=True), "trained")
        self.assertFalse(self.driver.analysis_log(21).exists())
        self.assertEqual(self.driver.process_seed(21, skip_analysis=True), "trained")
        self._use(train_code=3)                        # the trainer must not run
        self.assertEqual(self.driver.process_seed(21), "done")

    def test_dry_run_runs_nothing(self):
        self._use()
        self.assertEqual(self.driver.process_seed(21, dry_run=True), "would train and analyze")
        self.assertEqual(list(self.driver.TRAIN_DIR.iterdir()), [])
        self.assertFalse(self.driver.ANALYSIS_DIR.exists())

    def test_failure_lines_are_counted_in_a_clean_log(self):
        self._use(analysis_text="template 2 failed: CUBLAS_STATUS_ALLOC_FAILED")
        self.assertEqual(self.driver.process_seed(21), "done")
        self.assertEqual(self.driver.count_failures(self.driver.analysis_log(21)), 1)

    def test_an_interrupted_log_does_not_count_as_finished(self):
        log = self.driver.analysis_log(21)
        log.parent.mkdir(parents=True)
        log.write_text("solving ...\n")
        self.assertFalse(self.driver.finished_cleanly(log))
        log.write_text("solving ...\n\nEXIT=1\n")
        self.assertFalse(self.driver.finished_cleanly(log))


if __name__ == "__main__":
    unittest.main()
