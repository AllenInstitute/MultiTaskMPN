"""Variance partition of the hidden states of a two-task RNN (study script of
docs/two_task_rnn.md): the RNN counterpart of the partition that
two_task_analysis.py writes for an MPN (core/trial_variance_partition.py), read
by the Hidden panel of the paper figures twotask_variance_partition_settings
and twotask_variance_partition_periods.

The network is run on the test trials of the RNN study (rnn_trials.py: those of
one MPN run, every step repeated for a network with a shorter time step). The
states of the first trial of each stimulus and rule are split into the parts
that depend on the stimulus, the rule, time and their interactions, over the
whole trial and within each period. An RNN has no modulation, so the file holds
the hidden activity alone.

    python two_task_rnn/rnn_variance_partition.py [NAME ...]

NAME defaults to the published network of Driscoll et al. 2024 as
paper_network/convert_to_project_rnn.py writes it. Writes
twotasks_rnn/variance_partition_{NAME}.pkl, the only file it touches, and
prints the shares.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent                 # two_task_rnn/: the sibling scripts
sys.path[:0] = [str(HERE), "one_task"]
import one_task_rnn_analysis as rnn_analysis  # noqa: E402
import rnn_trials  # noqa: E402
import stage_snapshots  # noqa: E402
import trial_variance_partition  # noqa: E402

DEFAULT_NAME = "delaygofamily_seed0_rnndriscoll+hidden256"   # paper_plot.TWOTASK_DRISCOLL_ANAME


def hidden_states(name):
    """(hidden states (trial, time, unit), inputs (trial, time, channel), saved
    settings) of the RNN `name` of twotasks_rnn/ on the study's test trials."""
    with open(rnn_trials.RNN_DIR / f"param_{name}_param.json") as f:
        cfg = json.load(f)
    checkpoint = torch.load(rnn_trials.RNN_DIR / f"savednet_{name}.pt", map_location="cpu",
                            weights_only=False)
    net = rnn_analysis._rebuild_rnn(checkpoint["net_params"])
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    inputs, _ = rnn_trials.test_trials_for(name)
    _, states = stage_snapshots.record_states(net, inputs, keys=("hidden",))
    return states["hidden"], inputs, cfg


def partition_rnn(name):
    """Write the variance partition of the RNN `name` and return its path."""
    hidden, inputs, cfg = hidden_states(name)
    shift_index = 0 if cfg["task_params"]["fixate_off"] else 1
    return trial_variance_partition.save_two_task_partition(
        rnn_trials.RNN_DIR, name, (hidden, None, None), None,
        {"input": inputs, "label_task_comb": rnn_trials.test_trial_labels()},
        slice(2 - shift_index, 6 - shift_index))


def print_shares(path):
    """The saved shares of the hidden activity, whole trial and per period."""
    with open(path, "rb") as f:
        saved = pickle.load(f)

    def line(shares):
        return ", ".join(f"{key} {value:.1f}" for key, value in shares.items())

    print(f"  whole trial, % of the variance: {line(saved['shares_pct']['hidden'])}")
    for period, shares in (saved["period_shares_pct"] or {}).items():
        size = saved["period_variance_pct"][period]["hidden"]
        print(f"  {period} ({size:.1f}% of the trial's variance): "
              + ("no variance" if shares["hidden"] is None else line(shares["hidden"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", default=[DEFAULT_NAME], metavar="NAME",
                        help="Two-task RNN(s) in ./twotasks_rnn/ (default: the published "
                             "network of Driscoll et al. 2024).")
    for run_name in parser.parse_args().names:
        print(f"== {run_name}")
        print_shares(partition_rnn(run_name))
