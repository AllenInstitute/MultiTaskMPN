"""Train and analyze a cohort of the two-task MPN under the two penalties of
the paper-setting RNN, one network after the other (study script of
docs/two_task_rnn.md).

For each seed, in order:
  1. train     mpn_two_task_variant.py --seed S --tag w1e6a01 --reg 1e-6
               --act-reg 0.1, into twotasks_rnn/ (skipped when the network is
               saved);
  2. copy      the run's network, stage, settings and training-history files
               into its own folder twotasks/{run}/, where the two-task
               analysis reads its runs;
  3. analyze   two_task/two_task_analysis.py --aname {run} --fp-settle-ms
               100000, the setting of the ten standard networks (skipped when
               its log ends with a clean exit).
One process runs at a time. Each step writes its own log in
twotasks_rnn/logs/, and a rerun continues after the last finished step, so
the cohort can be completed in a later job. A failed step is reported and the
next seed goes on. The default seeds are those of the ten standard two-task
networks, so every network has a standard one of the same seed beside it.
--skip-analysis stops each seed after the training, to train the cohort
first and analyze it in a later run.

Run from the repository root, on a GPU:

    python -u two_task_rnn/run_mpn_variant_cohort.py [--seed S ...] [--skip-analysis] [--dry-run]
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

TAG = "w1e6a01"                       # the variant's name in the run name
WEIGHT_REG, ACTIVITY_REG = "1e-6", "0.1"
SETTLE_MS = "100000"                  # --fp-settle-ms of the analysis
STANDARD_SEEDS = (21, 353, 487, 591, 593, 597, 613, 665, 800, 922)
TRAIN_DIR = Path("twotasks_rnn")      # where the trainer writes (gitignored)
ANALYSIS_DIR = Path("twotasks")       # one folder per analyzed run (gitignored)
LOG_DIR = TRAIN_DIR / "logs"
RUN_FILES = ("savednet_{run}.pt", "stages_{run}.pt", "param_{run}_param.json",
             "training_history_{run}.json")
EXIT_LINE = "EXIT={}"                 # last line a step's log gets


def run_name(seed):
    """The name mpn_two_task_variant.py saves the run of `seed` under."""
    return f"delaygofamily_seed{seed}_mpn{TAG}+hidden200"


def train_command(seed):
    return [sys.executable, "-u", "two_task_rnn/mpn_two_task_variant.py", "--seed", str(seed),
            "--tag", TAG, "--reg", WEIGHT_REG, "--act-reg", ACTIVITY_REG]


def analysis_command(seed):
    return [sys.executable, "-u", "two_task/two_task_analysis.py", "--aname", run_name(seed),
            "--fp-settle-ms", SETTLE_MS]


def train_log(seed):
    return LOG_DIR / f"mpn_variant_{TAG}_seed{seed}.log"


def analysis_log(seed):
    return LOG_DIR / f"two_task_analysis_mpn{TAG}_seed{seed}_settled.log"


def finished_cleanly(log_path):
    """True when the step that wrote `log_path` ran to its end and exited 0."""
    if not log_path.exists():
        return False
    lines = log_path.read_text(errors="replace").splitlines()
    return bool(lines) and lines[-1].strip() == EXIT_LINE.format(0)


def count_failures(log_path):
    """Lines of a log that report a failure. The solver catches an error per
    template or stage and goes on, so a clean exit does not rule one out."""
    text = log_path.read_text(errors="replace")
    return sum(("failed" in line.lower()) or ("Traceback" in line) for line in text.splitlines())


def run_step(command, log_path):
    """Run `command` with its output in `log_path`; return (exit code, seconds)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with log_path.open("w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    with log_path.open("a") as log:
        log.write("\n" + EXIT_LINE.format(code) + "\n")
    return code, time.time() - start


def copy_run_files(seed):
    """Copy the run's files into its analysis folder; return those still missing
    from the training folder."""
    run = run_name(seed)
    target = ANALYSIS_DIR / run
    missing = []
    for template in RUN_FILES:
        name = template.format(run=run)
        source = TRAIN_DIR / name
        if not source.exists():
            missing.append(name)
        elif not (target / name).exists():
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / name)
    return missing


def process_seed(seed, dry_run=False, skip_analysis=False):
    """Train, copy and analyze the network of `seed`; return its final state.
    With `skip_analysis` the seed ends after the training."""
    run = run_name(seed)
    net_path = TRAIN_DIR / RUN_FILES[0].format(run=run)
    if not net_path.exists():
        print(f"[{run}] training", flush=True)
        if dry_run:
            return "would train" if skip_analysis else "would train and analyze"
        code, seconds = run_step(train_command(seed), train_log(seed))
        print(f"[{run}] training: exit {code} after {seconds / 60:.1f} min, "
              f"{count_failures(train_log(seed))} failure lines", flush=True)
        if code != 0 or not net_path.exists():
            return "training failed"
    if skip_analysis:
        return "trained"
    if finished_cleanly(analysis_log(seed)):
        return "done before"
    if dry_run:
        return "would analyze"
    missing = copy_run_files(seed)
    if missing:
        print(f"[{run}] not analyzed, missing {missing}", flush=True)
        return "files missing"
    print(f"[{run}] analysis", flush=True)
    code, seconds = run_step(analysis_command(seed), analysis_log(seed))
    print(f"[{run}] analysis: exit {code} after {seconds / 3600:.2f} h, "
          f"{count_failures(analysis_log(seed))} failure lines", flush=True)
    return "done" if code == 0 else "analysis failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", "--seeds", type=int, nargs="+", default=list(STANDARD_SEEDS),
                        help="seeds to train and analyze, in this order "
                             "(default: those of the ten standard two-task networks)")
    parser.add_argument("--skip-analysis", action="store_true",
                        help="train only; the analysis is left to a later run")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what each seed still needs and run nothing")
    args = parser.parse_args()
    print(f"seeds {args.seed}; weight L2 {WEIGHT_REG}, activity L2 {ACTIVITY_REG}, "
          f"analysis --fp-settle-ms {SETTLE_MS}", flush=True)
    states = {seed: process_seed(seed, dry_run=args.dry_run, skip_analysis=args.skip_analysis)
              for seed in args.seed}
    print("\nsummary:")
    for seed, state in states.items():
        print(f"   seed {seed}: {state}")


if __name__ == "__main__":
    main()
