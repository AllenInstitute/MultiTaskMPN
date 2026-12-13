"""Evaluation trials of a trained run, drawn when the run is analyzed.

A training script saves the trained network (and its snapshots across
training), not the states it produces; the analysis draws the test trials
here and runs the network on them (`stage_snapshots.record_states`).

Two-task runs (two_task.py / two_task_analysis.py): a test set is the normal
trial timing plus four variants with one period extended ("long"), each as a
dict of NumPy arrays:
    input, output, mask   (trials, time, channels)
    task                  (trials,) rule index of each trial
    label_task_comb       (trials, 2) [stimulus label, rule index]
(the sets a migrated run carries hold the loss mask of the normal variant
only, the one the analysis uses).

Single-task runs (one_task.py / one_task_analysis.py): one test set with the
normal timing; see the second half of this module.
"""
import copy

import numpy as np

import helper
import mpn_tasks

# Variant name -> the task parameter set to "long" for it ("normal" has none).
LONG_PERIOD_KEYS = {
    "longfixation": "long_fixation",
    "longstimulus": "long_stimulus",
    "longdelay": "long_delay",
    "longresponse": "long_response",
}
VARIANTS = ("normal", *LONG_PERIOD_KEYS)


def make_label_task_comb(task_params, test_trials, test_task):
    """[stimulus label, rule index] of every trial."""
    labels_stim = np.concatenate(
        [test_trials[rule_idx].meta['stim1'] for rule_idx in range(len(task_params['rules']))])
    return np.column_stack((labels_stim, test_task))


def build_two_task_test_sets(task_params, n_per_rule, seed):
    """Draw the five test sets of a two-task network from `seed`.

    task_params: the run's converted task parameters (its checkpoint's).
    n_per_rule: trials per rule in each set.

    The timing of a set is one draw shared by the two rules
    (`align_periods`), so their periods coincide and the analysis can use one
    timeline for both. The normal set is drawn first; every long variant then
    starts from the generator state the normal set left, as the training
    script did when it still drew these sets itself, so `seed` = the task
    seed of such a run redraws the sets its recorded states belonged to.
    """
    task_params = copy.deepcopy(task_params)
    for key in LONG_PERIOD_KEYS.values():
        task_params[key] = "normal"
    task_params['hp']['rng'] = np.random.RandomState(int(seed))
    task_params['hp']['batch_size_train'] = n_per_rule
    shift_index = 0 if task_params['fixate_off'] else 1

    def one_set(tp):
        data, (_, trials, _) = mpn_tasks.generate_trials_wrap(
            tp, n_per_rule, rules=tp['rules'], mode_input="random",
            device="cpu", align_periods=True)
        inputs, outputs, masks = (x.detach().cpu().numpy() for x in data)
        task = np.asarray(helper.find_task(tp, inputs, shift_index))
        return {"input": inputs, "output": outputs, "mask": masks, "task": task,
                "label_task_comb": make_label_task_comb(tp, trials, task)}

    test_sets = {"normal": one_set(task_params)}
    for variant, key in LONG_PERIOD_KEYS.items():
        long_params = copy.deepcopy(task_params)
        long_params[key] = "long"
        test_sets[variant] = one_set(long_params)
    return test_sets


def two_task_test_sets(task_params, train_params, stages):
    """The test sets a run is analyzed on.

    A run migrated from recorded states carries the sets those states were
    recorded on (`stages["test_sets"]`), so its figures keep their trials;
    any other run draws its sets from its own task seed, the same sets at
    every analysis.
    """
    stored = stages.get("test_sets")
    if stored is not None:
        return stored
    return build_two_task_test_sets(
        task_params, train_params["valid_n_batch"], task_params['hp']['seed'])


# ─── Single-task runs (one_task.py / one_task_analysis.py) ───────────────────
# A test set is one dict of NumPy arrays and trial timing:
#     input, output, mask   (trials, time, channels)
#     labels                (trials, 1) stimulus of each trial
#     all_breaks            per distinct trial timing, the end step of every
#                           period: [[stimulus_start, stimulus_end,
#                           response_start, trial_end]]
#     stimulus_start, stimulus_end, response_start   steps of the first timing

def _period_breaks(trials, n_steps):
    """End step of every period, once per distinct timing of the rules'
    trials (a period that runs to the end of the trial ends at `n_steps`)."""
    timings = [tuple(n_steps if end is None else int(end)
                     for _, end in rule_trials.epochs.values())
               for rule_trials in trials]
    return [list(timing) for timing in dict.fromkeys(timings)]


def build_one_task_test_set(task_params, n_trials, seed):
    """Draw the test set of a single-task network from `seed`.

    task_params: the run's converted task parameters (its checkpoint's).
    Every trial shares one timing (mode "random"), so the period boundaries
    are single steps the analysis can use for all trials.
    """
    task_params = copy.deepcopy(task_params)
    task_params['hp']['rng'] = np.random.RandomState(int(seed))
    task_params['hp']['batch_size_train'] = n_trials
    data, (_, trials, _) = mpn_tasks.generate_trials_wrap(
        task_params, n_trials, rules=task_params['rules'], mode_input="random",
        device="cpu")
    inputs, outputs, masks = (x.detach().cpu().numpy() for x in data)

    label_key = 'matches' if task_params['ruleset'] in ('dmsgo', 'dmcgo') else 'stim1'
    labels = np.concatenate(
        [trials[rule_idx].meta[label_key] for rule_idx in range(len(task_params['rules']))],
        axis=0).reshape(-1, 1)

    all_breaks = _period_breaks(trials, inputs.shape[1])
    return {"input": inputs, "output": outputs, "mask": masks, "labels": labels,
            "all_breaks": all_breaks,
            "stimulus_start": all_breaks[0][0], "stimulus_end": all_breaks[0][1],
            "response_start": all_breaks[0][-2]}


def one_task_test_set(task_params, train_params, stages):
    """The test set a single-task run is analyzed on: the one its stages file
    carries (a run migrated from recorded states keeps the trials those
    states were recorded on), otherwise the one drawn from its task seed."""
    stored = stages.get("test_set")
    if stored is not None:
        return stored
    return build_one_task_test_set(
        task_params, train_params["valid_n_batch"], task_params['hp']['seed'])
