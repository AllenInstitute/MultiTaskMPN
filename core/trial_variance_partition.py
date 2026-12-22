"""Share of the variance of a network's trial states in each marginalization.

The states of one trial per stimulus and rule, X(stimulus, rule, time), are
split as dPCA splits them before it fits its components (Kobak et al. 2016):
the part that depends on the stimulus alone, on the rule alone, on time alone,
and their interactions. The seven parts are orthogonal, so their shares of the
variance add up to 100%. This is not the `exp_var_pct` of the dPCA pickle of
two_task_analysis.py, which is the variance its fitted components capture: at
most 100 per marginalization, so it lacks part of the interactions with time
(up to 24 points of a group in the two-task networks).

The same split is made within each trial period (Context, Stimulus, Memory,
Response), on the steps of the period alone, which says when a part of the
variance is there: for example that the hidden activity of the standard
two-task networks holds the stimulus in a form that depends on the rule in the
Response period only.

two_task_analysis.py writes the partition of a run with its other outputs. For
a run analyzed before 2026-12-22, from the repository root:

    python core/trial_variance_partition.py --aname <run> [<run> ...]

which records the final network and the run's untrained snapshot on the run's
test trials and writes twotasks/{aname}/variance_partition_{aname}.pkl, the
only file it touches. A network without modulation (the two-task RNNs of
two_task_rnn/rnn_variance_partition.py) has the hidden activity alone.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np

MARGINALIZATIONS = ("s", "r", "t", "sr", "st", "rt", "srt")
PERIODS = ("Context", "Stimulus", "Memory", "Response")
# A recorded modulation is the state before the update that its step's input
# drives (SCHEME.md), so the modulation of a period is read one step later.
MODULATION_SHIFT = 1


def _centred_energy(states):
    """(states minus each feature's mean over conditions and time, their summed square)."""
    x = np.asarray(states)
    x = x - x.mean(axis=(1, 2, 3), keepdims=True)
    return x, float(np.sum(np.square(x, dtype=np.float64)))


def marginal_variance_shares(states):
    """% of the variance of `states`, (feature, stimulus, rule, time), in each
    marginalization: {"s": stimulus, "r": rule, "t": time, "sr", "st", "rt",
    "srt": their interactions}. The mean of a feature over all conditions and
    time steps is removed first; the shares add up to 100."""
    x, total = _centred_energy(states)
    n_stimulus, n_rule, n_time = x.shape[1:]
    if total == 0:
        raise ValueError("The states do not vary.")

    def energy(part):
        return float(np.sum(np.square(part, dtype=np.float64)))

    s, r, t = (x.mean(axis=axes, keepdims=True) for axes in ((2, 3), (1, 3), (1, 2)))
    st = x.mean(axis=2, keepdims=True) - s - t
    rt = x.mean(axis=1, keepdims=True) - r - t
    sr = x.mean(axis=3, keepdims=True) - s - r
    srt = x - (s + r + t + st + rt + sr)
    # (part, number of copies of it in the full array)
    parts = {"s": (s, n_rule * n_time), "r": (r, n_stimulus * n_time),
             "t": (t, n_stimulus * n_rule), "sr": (sr, n_time), "st": (st, n_rule),
             "rt": (rt, n_stimulus), "srt": (srt, 1)}
    return {key: 100.0 * copies * energy(part) / total for key, (part, copies) in parts.items()}


def condition_trials(label_task_comb):
    """[stimulus][rule] index of the first trial of each (stimulus, rule), from
    the (trial, 2) labels of a test set."""
    labels = np.asarray(label_task_comb)
    trials = []
    for stimulus in np.unique(labels[:, 0]):
        row = []
        for rule in np.unique(labels[:, 1]):
            found = np.flatnonzero((labels[:, 0] == stimulus) & (labels[:, 1] == rule))
            if not found.size:
                raise ValueError(f"No trial of stimulus {stimulus} under rule {rule}.")
            row.append(int(found[0]))
        trials.append(row)
    return trials


def period_windows(inputs, ring_channels):
    """{period: (start, stop)}: the steps [start, stop) of the four periods of a
    test set whose trials share one timeline, read from its inputs (trial,
    time, channel). The stimulus is on where a ring channel (`ring_channels`, a
    slice) is; the response starts where the fixation input (channel 0) drops.
    ValueError when the trials differ in timing or a period has fewer than two
    steps (a ruleset without a Memory period, for example)."""
    inputs = np.asarray(inputs)
    stimulus_on = np.abs(inputs[:, :, ring_channels]).max(axis=2) > 0.5     # (trial, time)
    fixation_off = inputs[:, :, 0] < 0.5
    if (stimulus_on != stimulus_on[0]).any() or (fixation_off != fixation_off[0]).any():
        raise ValueError("the trials do not share one timeline")
    on_steps, off_steps = np.flatnonzero(stimulus_on[0]), np.flatnonzero(fixation_off[0])
    if not on_steps.size or not off_steps.size:
        raise ValueError("the inputs have no stimulus or no response period")
    edges = [0, int(on_steps[0]), int(on_steps[-1]) + 1, int(off_steps[0]), inputs.shape[1]]
    if min(np.diff(edges)) < 2:
        raise ValueError(f"a period has fewer than two steps (period edges {edges})")
    return {period: (edges[i], edges[i + 1]) for i, period in enumerate(PERIODS)}


def _condition_states(hidden, modulation, weights, label_task_comb):
    """{"hidden": states, "w_modulation": states}, each (feature, stimulus,
    rule, time), of the first trial of each (stimulus, rule).

    hidden: (trial, time, unit) and modulation: (trial, time, post, pre) are the
    states recorded on a test set, weights: (post, pre) the plastic layer's W,
    label_task_comb: the (trial, 2) labels of the set. w_modulation is W ⊙ M,
    every synapse a feature; a network without modulation (`modulation` None,
    an RNN) has "hidden" alone."""
    trials = condition_trials(label_task_comb)

    def states_of(per_trial):
        return np.stack([np.stack([per_trial(trial) for trial in row], axis=1)
                         for row in trials], axis=1).astype(np.float32)

    hidden = np.asarray(hidden)
    states = {"hidden": states_of(lambda trial: hidden[trial].T)}
    if modulation is not None:
        modulation, weights = np.asarray(modulation), np.asarray(weights)
        states["w_modulation"] = states_of(
            lambda trial: (modulation[trial] * weights[None]).reshape(modulation.shape[1], -1).T)
    return states


def two_task_shares(hidden, modulation, weights, label_task_comb):
    """{"hidden": shares, "w_modulation": shares} of one network (each as
    marginal_variance_shares returns them), over every time step of the
    trials. The arguments are those of _condition_states."""
    states = _condition_states(hidden, modulation, weights, label_task_comb)
    return {rep: marginal_variance_shares(x) for rep, x in states.items()}


def two_task_period_shares(hidden, modulation, weights, label_task_comb, windows):
    """(shares, variance) of one network within each period of `windows`
    (period_windows); the other arguments are those of _condition_states.

    shares[period][representation]: marginal_variance_shares of the steps of the
    period alone, so the mean is removed and the shares add up to 100 within
    the period. variance[period][representation]: the variance of those steps as
    a % of the variance over the whole trial; the differences between the
    periods' means are in none of them, so they add up to less than 100. The
    shares of a period whose states do not vary are None. The modulation of a
    period is read MODULATION_SHIFT step later than its inputs (the last period
    loses its last step)."""
    states = _condition_states(hidden, modulation, weights, label_task_comb)
    shifts = {"hidden": 0, "w_modulation": MODULATION_SHIFT}
    shares = {period: {} for period in windows}
    variance = {period: {} for period in windows}
    for rep, x in states.items():
        n_time, whole = x.shape[-1], _centred_energy(x)[1]
        for period, (start, stop) in windows.items():
            steps = x[..., min(start + shifts[rep], n_time):min(stop + shifts[rep], n_time)]
            energy = _centred_energy(steps)[1]
            shares[period][rep] = marginal_variance_shares(steps) if energy > 0 else None
            variance[period][rep] = 100.0 * energy / whole
    return shares, variance


def save_two_task_partition(save_dir, aname, final, untrained, test_set, ring_channels):
    """Write variance_partition_{aname}.pkl into `save_dir` and return its path.

    final: (hidden, modulation, weights) of the trained network on the trials
    of `test_set` (its "input" and "label_task_comb" are read), as
    _condition_states takes them, (hidden, None, None) for a network without
    modulation; untrained: the same of the network before its first update, or
    None when the run has no such snapshot; ring_channels: the stimulus
    channels of the input, a slice.

    The file holds "shares_pct" (whole trial), "period_shares_pct" and
    "period_variance_pct" (two_task_period_shares, with "period_windows"), and
    their "untrained_" twins (None without an untrained network). The period
    entries are None, with a message, when the trials have no four periods on
    one timeline."""
    labels = test_set["label_task_comb"]
    try:
        windows = period_windows(test_set["input"], ring_channels)
    except ValueError as error:
        print(f"  No variance partition per period for {aname}: {error}.")
        windows = None
    data = {"n_time": int(np.asarray(final[0]).shape[1]),
            "marginalizations": "s: stimulus, r: rule, t: time; the others their interactions",
            "period_windows": windows, "period_modulation_shift": MODULATION_SHIFT}
    for prefix, network in (("", final), ("untrained_", untrained)):
        data[prefix + "shares_pct"] = (
            None if network is None else two_task_shares(*network, labels))
        data[prefix + "period_shares_pct"], data[prefix + "period_variance_pct"] = (
            (None, None) if network is None or windows is None
            else two_task_period_shares(*network, labels, windows))
    path = Path(save_dir) / f"variance_partition_{aname}.pkl"
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("  Saved data: " + str(path))
    return path


def untrained_state_dict(stages):
    """The network before its first update, from the stage snapshots of a run
    (core/stage_snapshots.py: the snapshot of dataset 0 precedes its update), or
    None when the first snapshot is a later one."""
    return stages["state_dicts"][0] if stages["counters"][0] == 0 else None


def partition_run(aname, runs_dir=Path("twotasks")):
    """Record the final network of the two-task run `aname` and its untrained
    snapshot on the run's test trials and save their partitions (the states
    two_task_analysis.py analyzes)."""
    import torch

    import evaluation_trials
    import mpn
    import stage_snapshots

    run_dir = Path(runs_dir) / aname
    checkpoint = torch.load(run_dir / f"savednet_{aname}.pt", map_location="cpu",
                            weights_only=False)
    net_params = checkpoint["net_params"]
    if net_params["net_type"] != "dmpn":
        raise ValueError(f"{aname}: a {net_params['net_type']} network has no modulation.")
    stages = stage_snapshots.load_stages(stage_snapshots.stages_path(run_dir, aname))
    test = evaluation_trials.two_task_test_sets(
        checkpoint["task_params"], checkpoint["train_params"], stages)["normal"]
    layer = 1 if net_params["input_layer_add"] else 0
    net = mpn.DeepMultiPlasticNet(net_params, verbose=False)
    net.eval()

    def states_of(state_dict):
        net.load_state_dict(state_dict)
        _, states = stage_snapshots.record_states(
            net, test["input"], keys=(f"hidden{layer}", f"M{layer}"))
        return (states[f"hidden{layer}"], states[f"M{layer}"],
                getattr(net, f"mp_layer{layer}").W.detach().cpu().numpy().copy())

    first = untrained_state_dict(stages)
    shift_index = 0 if checkpoint["task_params"]["fixate_off"] else 1
    return save_two_task_partition(
        run_dir, aname, states_of(checkpoint["state_dict"]),
        None if first is None else states_of(first), test,
        slice(2 - shift_index, 6 - shift_index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--aname", nargs="+", required=True,
                        help="Two-task run(s) in ./twotasks/ to write the partition of.")
    for run_name in parser.parse_args().aname:
        partition_run(run_name)
