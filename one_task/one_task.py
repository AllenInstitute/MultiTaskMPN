#!/usr/bin/env python
# coding: utf-8
"""
Single-task training for a DeepMultiPlasticNet.

Trains an MPN on ONE cognitive task (e.g. delaydm1) and saves the NETWORK:
the trained one and its snapshot at each monitored training stage.
one_task_analysis.py inspects how the weights and the fast modulation matrix M
evolve ACROSS training; M and the hidden activity follow from the weights and
the inputs, so that script draws its own test trials
(core/evaluation_trials.py) and recomputes them for every stage
(core/stage_snapshots.py). Nothing recorded on a test set is saved here.

Outputs (under ./onetask/):
  savednet_{aname}.pt         — final state_dict + (converted) params + hyp_dict
  stages_{aname}.pt           — state_dict of each monitored training stage and
                                the training curves (loss, accuracy)
  param_{aname}_param.json    — task/train/net hyperparameters

`aname` shared identifier:
  {ruleset}_seed{seed}_{addon}{reg_tag}+hidden{hidden}+batch{batch}+{acc_measure}
  where {reg_tag} encodes reg_lambda, e.g. 1e-4 -> "L21e4". A run trained with
  --more-stimulus or --two-task-setting ends in "+morestimulus" or
  "+twotasksetting".
"""
import gc
import json
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401  -- prepends repo-root/core to sys.path
from seed_selection import choose_seeds
import networks as nets
import net_helpers
import mpn_tasks
import helper
import mpn
import stage_snapshots

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ─── Experiment-wide configuration ───────────────────────────────────────────
# Number of independent trials (different random seeds) to train.
N_TRIALS = 3
# Fixed list of seeds, or None to draw N_TRIALS seeds that have no saved or
# started run of the current setting (core/seed_selection.py), so every
# invocation adds new trials to the cohort without overwriting a checkpoint.
# Both can be overridden on the command line: --n-trials N, --seed S [S ...].
SEED_LIST = None

RULESET = 'delaygo'
CHOSEN_NETWORK = "dmpn"
ADDON_NAME = ""
train = True
verbose = True

rules_dict = {
    'gofamily': ['fdgo', 'fdanti', 'reactgo', 'reactanti', 'delaygo', 'delayanti'],
    'delaygo': ['delaygo'],
    'delaygofamily': ['delaygo', 'delayanti'],
    'fdgo': ['fdgo'],
    'fdfamily': ['fdgo', 'fdanti'],
    'reactgo': ['reactgo'],
    'reactfamily': ['reactgo', 'reactanti'],
    'delaydm1': ['delaydm1'],
    'delaydmfamily': ['delaydm1', 'delaydm2'],
    'dmsgofamily': ['dmsgo', 'dmsnogo'],
    'dmsgo': ['dmsgo'],
    'dmcgo': ['dmcgo'],
    'contextdelaydm1': ['contextdelaydm1'],
    'contextdelayfamily': ['contextdelaydm1', 'contextdelaydm2'],
}

mpn_depth = 1
if CHOSEN_NETWORK in ("gru", "vanilla"):
    mpn_depth = 1

# The training settings of two_task.py that differ from this script's, applied
# by --two-task-setting so a single-task network can be compared with the
# two-task ones without a difference in retention, regularization or training
# length (test/test_training_seed_growth.py compares the resulting parameters
# with two_task.py's).
TWO_TASK_SETTING = {
    'train_params': {'reg_lambda': 1e-3, 'n_datasets': 6000, 'valid_n_batch': 60},
    'scheduler': {'factor': 0.5, 'patience': 10},
    'ml_params': {'m_time_scale': 4000},
}


def current_basic_params(hyp_dict):
    task_params = {
        'task_type': hyp_dict['task_type'],
        'rules': rules_dict[hyp_dict['ruleset']],
        'dt': 40,
        'ruleset': hyp_dict['ruleset'],
        # Number of trained ring directions. With in_out_mode='low_dim' this ONLY
        # sets how many evenly-spaced stimulus angles the network is exposed to
        # (get_prefs) — the input/output dim stays 2, so this doesn't change the
        # architecture. `more_stimulus` bumps it to 64 for a denser ring.
        'n_eachring': 64 if hyp_dict.get('more_stimulus') else 8,
        'in_out_mode': 'low_dim',
        'sigma_x': 0.00,
        'mask_type': 'cost',
        'fixate_off': False,
        'task_info': True,
        'randomize_inputs': False,
        'n_input': 20,
        'modality_diff': False,
        'label_strength': False,
        'long_fixation': 'normal',
        'long_stimulus': 'normal',
        'long_delay': 'normal',
        'long_response': 'normal',
        'adjust_task_prop': True,
        'adjust_task_decay': 0.9,
    }

    print(f"Fixation_off: {task_params['fixate_off']}; Task_info: {task_params['task_info']}")

    train_params = {
        'lr': 1e-3,
        'n_batches': 128,
        'batch_size': 128,
        'gradient_clip': 10,
        'valid_n_batch': 50,
        'n_datasets': 5000,
        'valid_check': None,
        'n_epochs_per_set': 1,
        'task_mask': None,
        'weight_reg': 'L2',
        'activity_reg': 'L2',
        'reg_lambda': 1e-4,

        'scheduler': {
            'type': 'ReduceLROnPlateau',  # or 'StepLR'
            'mode': 'min',                # for ReduceLROnPlateau
            'factor': 0.95,               # factor to reduce LR
            'patience': 30,               # epochs to wait before reducing LR
            'min_lr': 1e-8,
            'step_size': 30,              # for StepLR (step every 30 datasets)
            'gamma': 0.1                  # for StepLR (multiply LR by 0.1)
        },
    }

    two_task_setting = bool(hyp_dict.get('two_task_setting'))
    if two_task_setting:
        train_params.update(TWO_TASK_SETTING['train_params'])
        train_params['scheduler'].update(TWO_TASK_SETTING['scheduler'])
        print(f"two_task_setting: {TWO_TASK_SETTING}")

    # A denser ring (64 directions) needs more training data to cover it, so bump
    # n_datasets to at least 10000 for `more_stimulus` runs (keep the configured
    # value if it is already larger).
    if hyp_dict.get('more_stimulus'):
        train_params['n_datasets'] = max(train_params['n_datasets'], 10000)
        print(f"more_stimulus: n_datasets set to {train_params['n_datasets']}")

    if not train:
        assert train_params['n_epochs_per_set'] == 0

    n_hidden = 200
    linear_embed = n_hidden

    net_params = {
        'net_type': hyp_dict['chosen_network'],
        'n_neurons': [1] + [n_hidden] * mpn_depth + [1],
        'linear_embed': linear_embed,
        'output_bias': False,
        'loss_type': 'MSE',
        'activation': 'tanh',
        'cuda': True,
        'monitor_freq': train_params["n_epochs_per_set"],
        'monitor_valid_out': True,
        'output_matrix': '',
        'input_layer_add': True,
        'input_layer_add_trainable': True,
        'input_layer_bias': False,
        'input_layer': "trainable",
        'acc_measure': 'angle',
        'ml_params': {
            'bias': True,
            'mp_type': 'mult',
            'm_update_type': 'hebb_assoc',
            'eta_type': 'scalar',
            'eta_train': False,
            'lam_type': 'scalar',
            'm_time_scale': 400,
            'lam_train': False,
            'W_freeze': False,
        },
        'leaky': True,
        'alpha': 0.2,
    }
    if two_task_setting:
        net_params['ml_params'].update(TWO_TASK_SETTING['ml_params'])

    return task_params, train_params, net_params


OUT_DIR = Path("onetask")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _hyp_dict(more_stimulus, two_task_setting=False):
    """The experiment description run_trial trains from."""
    return {
        'task_type': 'multitask',
        'mode_for_all': "random_batch",
        'ruleset': RULESET,
        'run_mode': 'minimal',
        'chosen_network': CHOSEN_NETWORK,
        'addon_name': ADDON_NAME,
        'more_stimulus': more_stimulus,
        'two_task_setting': two_task_setting,
    }


def run_name(seed, hyp_dict, train_params, net_params):
    """Identifier a run is saved under (see the module docstring): ruleset,
    seed, addon, the L2 tag of the multi-task convention (reg_lambda 1e-4 ->
    "L21e4": L2 + mantissa + |exponent|), hidden size, batch count, accuracy
    measure, and "+morestimulus" for the denser 64-direction ring so those
    runs do not collide with the default 8-direction ones. The L2 tag is the
    only training setting in the name, so a run of TWO_TASK_SETTING ends in
    "+twotasksetting": without it the run would be named like one of this
    script's own setting at L2 = 1e-3."""
    n_hidden = net_params['n_neurons'][1]
    mantissa, exponent = f"{train_params['reg_lambda']:.0e}".split("e")
    reg_tag = f"L2{mantissa}e{abs(int(exponent))}"
    stim_tag = "+morestimulus" if hyp_dict.get('more_stimulus') else ""
    setting_tag = "+twotasksetting" if hyp_dict.get('two_task_setting') else ""
    return (f"{hyp_dict['ruleset']}_seed{seed}_{hyp_dict['addon_name']}{reg_tag}+"
            f"hidden{n_hidden}+batch{train_params['n_batches']}+{net_params['acc_measure']}"
            f"{stim_tag}{setting_tag}")


def setting_run_name(more_stimulus=False, two_task_setting=False):
    """`run_name(seed)` of the configured setting, built the way run_trial
    builds it, for scanning the saved runs."""
    hyp_dict = _hyp_dict(more_stimulus, two_task_setting)
    _, train_params, net_params = current_basic_params(hyp_dict)
    return lambda seed: run_name(seed, hyp_dict, train_params, net_params)


def run_trial(seed, more_stimulus=False, two_task_setting=False):
    """Train one independent network on the chosen single task and save its
    final checkpoint and its snapshot at every monitored training stage. Each
    trial uses its own random seed.

    more_stimulus: if True, train on 64 ring directions (a denser ring) instead
    of the default 8, and tag the run's aname with 'morestimulus'.
    two_task_setting: if True, train with TWO_TASK_SETTING and tag the run's
    aname with 'twotasksetting'."""
    print(f"\n{'='*70}\nTrial seed = {seed}\n{'='*70}")
    np.random.seed(seed)
    torch.manual_seed(seed)

    hyp_dict = _hyp_dict(more_stimulus, two_task_setting)

    task_params, train_params, net_params = current_basic_params(hyp_dict)

    # Shared identifier (see module docstring).
    aname = run_name(seed, hyp_dict, train_params, net_params)
    print(f"aname: {aname}")

    # Persist hyperparameters before training so a crash still leaves a record.
    config = {"task_params": task_params, "train_params": train_params, "net_params": net_params}
    with (OUT_DIR / f"param_{aname}_param.json").open("w") as f:
        json.dump(config, f, indent=4, default=helper.as_jsonable)

    if hyp_dict['task_type'] in ('multitask',):
        task_params, train_params, net_params = mpn_tasks.convert_and_init_multitask_params(
            (task_params, train_params, net_params)
        )
        net_params['prefs'] = mpn_tasks.get_prefs(task_params['hp'])
        print('Rules: {}'.format(task_params['rules']))
        print('  Input size {}, Output size {}'.format(task_params['n_input'], task_params['n_output']))
    else:
        raise NotImplementedError()

    device = torch.device('cuda') if net_params['cuda'] and torch.cuda.is_available() else torch.device('cpu')
    print(f"Using {device}")

    params = task_params, train_params, net_params

    if net_params['net_type'] == 'mpn1':
        netFunction = mpn.MultiPlasticNet
    elif net_params['net_type'] == 'dmpn':
        netFunction = mpn.DeepMultiPlasticNet
    elif net_params['net_type'] == 'vanilla':
        netFunction = nets.VanillaRNN
    elif net_params['net_type'] == 'gru':
        netFunction = nets.GRU

    task_params['dataset_name'] = 'multitask'

    # ─── Train ────────────────────────────────────────────────────────────────────
    # No test input: the monitor records no states, only the network itself
    # (stage_state_dicts) at the datasets in counter_lst.
    stage_state_dicts = []
    net, _, (counter_lst, _, _, _, _, _, _, _, loss_lst, acc_lst), _ = net_helpers.train_network(
        params, device=device, verbose=verbose, train=train, hyp_dict=hyp_dict,
        netFunction=netFunction, test_input=[], print_frequency=100,
        record_frequency=8, state_dict_lst=stage_state_dicts,
    )

    # Training-history arrays (train/valid accuracy + loss components across
    # batches). Saved for one_task_analysis.py to render the training curve.
    # Only the scalar-per-monitor-step keys the curve needs are kept; some
    # net.hist entries are ragged (variable-length per step) and would not
    # convert to a clean array.
    _hist_keys = [
        "iters_monitor", "train_acc", "valid_acc",
        "train_loss_output_label", "train_loss_reg_term",
        "valid_loss_output_label", "valid_loss_reg_term",
    ]
    net_hist = {}
    if train:
        for k in _hist_keys:
            if k in net.hist:
                try:
                    net_hist[k] = np.asarray(net.hist[k], dtype=float)
                except (ValueError, TypeError):
                    print(f"  [warn] skipping ragged net.hist['{k}']")

    if train:
        # net_eta_lambda_analysis writes to ./results/; ensure it exists.
        Path("results").mkdir(parents=True, exist_ok=True)
        net_helpers.net_eta_lambda_analysis(net, net_params, hyp_dict)

    # ─── Save checkpoint (rebuildable by one_task_analysis.py) ────────────────────
    net_path = OUT_DIR / f"savednet_{aname}.pt"
    torch.save({
        "state_dict": net.state_dict(),
        "net_params": net_params,
        "task_params": task_params,
        "train_params": train_params,
        "hyp_dict": hyp_dict,
        "seed": seed,
    }, net_path)
    print(f"Saved network: {net_path}")

    # ─── Save the network of every monitored stage and the training curves ───────
    stages_file = stage_snapshots.stages_path(OUT_DIR, aname)
    stage_snapshots.save_stages(
        stages_file, counter_lst, stage_state_dicts,
        loss_lst=np.asarray(loss_lst), acc_lst=np.asarray(acc_lst), net_hist=net_hist)
    print(f"Saved {len(stage_state_dicts)} stage snapshots: {stages_file}")
    print(f"Done trial seed={seed}!")

    # Free memory before the next trial.
    del net, stage_state_dicts
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return aname


# ─── Run K independent trials ────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--more-stimulus", action="store_true",
                        help="Train on 64 ring directions (a denser ring) "
                             "instead of the default 8; tags the aname with "
                             "'morestimulus'.")
    parser.add_argument("--two-task-setting", action="store_true",
                        help="Train with the settings of two_task.py "
                             "(TWO_TASK_SETTING: modulation time constant 4000 ms, "
                             "L2 1e-3, 6000 datasets and its learning-rate "
                             "schedule); tags the aname with 'twotasksetting'.")
    parser.add_argument("--n-trials", type=int, default=N_TRIALS,
                        help=f"number of new seeds to draw (default {N_TRIALS})")
    parser.add_argument("--seed", "--seeds", type=int, nargs="+", default=SEED_LIST,
                        help="explicit seeds instead of a draw; a seed with a saved "
                             "checkpoint of this setting is refused")
    args = parser.parse_args()

    seeds = choose_seeds(args.n_trials, args.seed, OUT_DIR,
                         setting_run_name(args.more_stimulus, args.two_task_setting))

    print(f"Running {len(seeds)} independent trials: seeds={seeds}"
          f"{' (more_stimulus: 64 ring dirs)' if args.more_stimulus else ''}"
          f"{' (two_task_setting)' if args.two_task_setting else ''}")
    anames = []
    for seed in seeds:
        try:
            anames.append(run_trial(seed, more_stimulus=args.more_stimulus,
                                    two_task_setting=args.two_task_setting))
        except Exception as exc:
            print(f"Trial seed={seed} FAILED: {exc}")
            import traceback
            traceback.print_exc()
    print(f"\nCompleted {len(anames)}/{len(seeds)} trials.")
    for a in anames:
        print(f"  {a}")

    # Manifest of the runs produced THIS invocation, so a pipeline can analyze
    # exactly what was just trained (rather than every run on disk).
    manifest_path = OUT_DIR / "last_run_anames.txt"
    with manifest_path.open("w") as mf:
        mf.write("\n".join(anames) + ("\n" if anames else ""))
    print(f"Wrote manifest: {manifest_path}")
