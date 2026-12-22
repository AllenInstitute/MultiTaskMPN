"""Noise-free test trials for the two-task RNN study, at the network's time step.

The 120 test trials are those of one MPN run, recorded at 40 ms per step. A
network trained at another step (the --dt option of rnn_two_task_variant.py)
gets the same trials with every step repeated, so each period keeps its
length in ms. The inputs are constant within a period and carry no noise, so
the repetition is exact.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from d_combine_seeds import normal_trials_of

RNN_DIR = Path("twotasks_rnn")
TRIALS = "delaygofamily_seed593_reg1e3+hidden200"


@lru_cache(maxsize=None)
def _base_trials():
    normal, task_params, _ = normal_trials_of(TRIALS)
    return (np.asarray(normal["input"], dtype=float), float(task_params["dt"]),
            np.asarray(normal["label_task_comb"]))


def network_dt(aname):
    """Time step (ms) the network `aname` was trained with."""
    with open(RNN_DIR / f"param_{aname}_param.json") as f:
        return float(json.load(f)["task_params"].get("dt", 40))


def test_trials_for(aname):
    """Inputs (trials, steps, channels) of the test trials and the time step (ms) for `aname`."""
    x, trial_dt, _ = _base_trials()
    net_dt = network_dt(aname)
    repeat = trial_dt / net_dt
    if repeat < 1 or repeat != int(repeat):
        raise ValueError(f"{aname}: time step {net_dt} ms does not divide the trials' {trial_dt} ms")
    return np.repeat(x, int(repeat), axis=1), net_dt


def test_trial_labels():
    """[stimulus label, rule index] of every test trial, (trials, 2)."""
    return _base_trials()[2]
