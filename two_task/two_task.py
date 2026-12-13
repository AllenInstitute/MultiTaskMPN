#!/usr/bin/env python
# coding: utf-8
"""
Two-task training for a DeepMultiPlasticNet.

Trains an MPN on a PAIR of cognitive tasks (a go/anti family, e.g.
`delaygofamily` = [delaygo, delayanti]) and saves the NETWORK: the trained
one and its snapshot at each monitored training stage. It records no hidden
activity or modulation: those follow from the weights and the inputs, so
two_task_analysis.py draws its own test trials (core/evaluation_trials.py)
and recomputes them (core/stage_snapshots.py), for the final network and for
every stage.

Outputs (one self-contained subfolder per trial: ./twotasks/{aname}/):
  savednet_{aname}.pt         — final state_dict + (converted) params + hyp_dict
  stages_{aname}.pt           — state_dict of each monitored training stage,
                                with the training loss and accuracy there
  param_{aname}_param.json    — human-readable hyperparameters
  loss_{ruleset}_seed{seed}_{addon}.png  — training accuracy / loss curve

`aname` shared identifier (the file-name convention of the notebook this
script and two_task_analysis.py were split from):
  {ruleset}_seed{seed}_{addon_name}      # addon_name already embeds +hidden{n}

That notebook is no longer in the tree: the "notebook cell N" comments below
give its zero-based cell index in the copy kept in the git history
(`git show 9b5ead1:two_task/two_task_analysis_archive.ipynb`).
"""
import gc
import time
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
N_TRIALS = 5
# Fixed list of seeds, or None to draw N_TRIALS seeds that have no saved or
# started run of the current setting (core/seed_selection.py), so every
# invocation adds new trials to the cohort without overwriting a checkpoint.
# Both can be overridden on the command line: --n-trials N, --seed S [S ...].
SEED_LIST = None

RULESET = 'delaygofamily'      # go/anti pair, e.g. [delaygo, delayanti]
CHOSEN_NETWORK = "dmpn"
N_HIDDEN = 200
ADDON_NAME = "reg1e3"   # +hidden{N_HIDDEN} appended automatically below
train = True
verbose = True

# Plotting palette (notebook cell 2) — kept here only for the loss curve.
c_vals = ['#e53e3e', '#3182ce', '#38a169', '#805ad5', '#dd6b20', '#319795',
          '#718096', '#d53f8c', '#d69e2e'] * 10
c_vals_l = ['#feb2b2', '#90cdf4', '#9ae6b4', '#d6bcfa', '#fbd38d', '#81e6d9',
            '#e2e8f0', '#fbb6ce', '#faf089'] * 10

rules_dict = {
    'all': ['fdgo', 'reactgo', 'delaygo', 'fdanti', 'reactanti', 'delayanti',
            'dm1', 'dm2', 'contextdm1', 'contextdm2', 'multidm',
            'delaydm1', 'delaydm2', 'contextdelaydm1', 'contextdelaydm2', 'multidelaydm',
            'dmsgo', 'dmsnogo', 'dmcgo', 'dmcnogo'],
    'low_dim': ['fdgo', 'reactgo', 'delaygo', 'fdanti', 'reactanti', 'delayanti',
                'delaydm1', 'delaydm2', 'contextdelaydm1', 'contextdelaydm2', 'multidelaydm',
                'dmsgo', 'dmsnogo', 'dmcgo', 'dmcnogo'],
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
    'contextdelayfamily': ['contextdelaydm1', 'contextdelaydm2'],
}

mpn_depth = 1
if CHOSEN_NETWORK in ("gru", "vanilla"):
    mpn_depth = 1


def current_basic_params(hyp_dict):
    """Task / training / network hyperparameters (notebook cell 3)."""
    task_params = {
        'task_type': hyp_dict['task_type'],
        'rules': rules_dict[hyp_dict['ruleset']],
        'dt': 40,
        'ruleset': hyp_dict['ruleset'],
        # Number of trained ring directions. With in_out_mode='low_dim' this ONLY
        # sets how many evenly-spaced stimulus angles the network is exposed to
        # (get_prefs) — input/output dim stays 2, so this doesn't change the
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
        'long_delay': 'normal',
        'long_response': 'normal',
        'long_stimulus': 'normal',
        'long_fixation': 'normal',
        'adjust_task_prop': True,
        'adjust_task_decay': 0.9,
    }

    print(f"Fixation_off: {task_params['fixate_off']}; Task_info: {task_params['task_info']}")

    train_params = {
        'lr': 1e-3,
        'n_batches': 128,
        'batch_size': 128,
        'gradient_clip': 10,
        'valid_n_batch': 60,
        'n_datasets': 6000,
        'valid_check': None,
        'n_epochs_per_set': 1,
        'weight_reg': 'L2',
        'activity_reg': 'L2',
        'reg_lambda': 1e-3,

        'scheduler': {
            'type': 'ReduceLROnPlateau',
            'mode': 'min',
            'factor': 0.5,
            'patience': 10,
            'min_lr': 1e-8,
            'step_size': 30,
            'gamma': 0.1,
        },
    }

    # A denser ring (64 directions) needs more training data to cover it, so bump
    # n_datasets to at least 10000 for `more_stimulus` runs (keep the configured
    # value if it is already larger).
    if hyp_dict.get('more_stimulus'):
        train_params['n_datasets'] = max(train_params['n_datasets'], 10000)
        print(f"more_stimulus: n_datasets set to {train_params['n_datasets']}")

    if not train:
        assert train_params['n_epochs_per_set'] == 0

    net_params = {
        'net_type': hyp_dict['chosen_network'],
        'n_neurons': [1] + [N_HIDDEN] * mpn_depth + [1],
        'linear_embed': 200,
        'output_bias': False,
        'loss_type': 'MSE',
        'activation': 'tanh',
        'cuda': True,
        'monitor_freq': train_params["n_epochs_per_set"],
        'monitor_valid_out': True,
        'output_matrix': '',
        'input_layer_add': True,
        'input_layer_add_trainable': True,
        'input_init_type': "xavier",
        'input_layer_bias': False,
        'input_layer': "trainable",
        'acc_measure': 'angle',

        'ml_params': {
            'bias': True,
            'mp_type': 'mult',
            'm_activation': 'linear',
            'm_update_type': 'hebb_assoc',
            'eta_type': 'scalar',
            'eta_train': False,
            'lam_type': 'scalar',
            'm_time_scale': 4000,
            'lam_train': False,
            'W_freeze': False,
        },

        'leaky': True,
        'alpha': 0.2,
    }

    assert not (task_params["randomize_inputs"] and net_params["input_layer_add"]), (
        "task_params['randomize_inputs'] and net_params['input_layer_add'] cannot both be True."
    )

    if mpn_depth > 1:
        for mpl_idx in range(mpn_depth - 1):
            assert f'ml_params{mpl_idx}' in net_params.keys()

    if hyp_dict['chosen_network'] in ("gru", "vanilla"):
        assert 'ml_params' in net_params.keys()

    return task_params, train_params, net_params


OUT_DIR = Path("twotasks")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _hyp_dict(more_stimulus):
    """The experiment description run_trial trains from."""
    return {
        'task_type': 'multitask',
        'mode_for_all': "random_batch",
        'ruleset': RULESET,
        'run_mode': 'minimal',
        'chosen_network': CHOSEN_NETWORK,
        'addon_name': ADDON_NAME + f"+hidden{N_HIDDEN}",
        'mess_with_training': False,
        'more_stimulus': more_stimulus,
    }


def run_name(seed, hyp_dict):
    """Identifier a run is saved under: ruleset, seed, addon (with the hidden
    size) and "+morestimulus" for the denser 64-direction ring, so those runs
    do not collide with the default 8-direction ones."""
    stim_tag = "+morestimulus" if hyp_dict.get('more_stimulus') else ""
    return f"{hyp_dict['ruleset']}_seed{seed}_{hyp_dict['addon_name']}{stim_tag}"


def setting_run_name(more_stimulus=False):
    """`run_name(seed)` of the configured setting, for scanning the saved runs."""
    hyp_dict = _hyp_dict(more_stimulus)
    return lambda seed: run_name(seed, hyp_dict)


def run_trial(seed, more_stimulus=False):
    """Train one independent two-task network and save its final checkpoint
    and its snapshot at every monitored training stage, which
    two_task_analysis.py rebuilds and runs on its own test trials.

    more_stimulus: if True, train on 64 ring directions (a denser ring) instead
    of the default 8, and tag the run's aname with 'morestimulus'."""
    print(f"\n{'='*70}\nTrial seed = {seed}\n{'='*70}")
    np.random.seed(seed)
    torch.manual_seed(seed)

    hyp_dict = _hyp_dict(more_stimulus)

    task_params, train_params, net_params = current_basic_params(hyp_dict)

    aname = run_name(seed, hyp_dict)
    print(f"aname: {aname}")

    # All outputs for this trial (param, loss curve, checkpoint, stages) go in a
    # per-run subfolder twotasks/{aname}/ so each trial is self-contained.
    run_dir = OUT_DIR / aname
    run_dir.mkdir(parents=True, exist_ok=True)

    # Persist human-readable hyperparameters BEFORE convert_and_init_multitask_params
    # (which injects a non-serialisable RandomState into task_params['hp']), so a
    # crash still leaves a clean record — same ordering as one_task.py.
    config = {"task_params": task_params, "train_params": train_params, "net_params": net_params}
    with (run_dir / f"param_{aname}_param.json").open("w") as f:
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

    # ─── Train ────────────────────────────────────────────────────────────────
    # No test input: the monitor records no states, only the network itself
    # (stage_state_dicts) at the datasets in counter_lst.
    start_time = time.time()
    stage_state_dicts = []
    net, _, (counter_lst, _, _, _, _, _, Wall_lst, _, loss_lst, acc_lst), _ = net_helpers.train_network(
        params, device=device, verbose=verbose, train=train, hyp_dict=hyp_dict,
        netFunction=netFunction, test_input=[], print_frequency=100,
        state_dict_lst=stage_state_dicts,
    )
    end_time = time.time()
    print(f"Running Time: {end_time - start_time}")

    # ─── Loss / accuracy curve (notebook cell 10) ──────────────────────────────
    if train:
        figl, axl = plt.subplots(1, 1, figsize=(3, 3))
        axl.plot(net.hist['iters_monitor'][1:], net.hist['train_acc'][1:], color=c_vals[0], label='Full train accuracy')
        axl.plot(net.hist['iters_monitor'][1:], net.hist['valid_acc'][1:], color=c_vals[1], label='Full valid accuracy')
        if net.weight_reg is not None:
            axl.plot(net.hist['iters_monitor'], net.hist['train_loss_output_label'], color=c_vals_l[0], zorder=-1, label='Output label')
            axl.plot(net.hist['iters_monitor'], net.hist['train_loss_reg_term'], color=c_vals_l[0], zorder=-1, label='Reg term', linestyle='dashed')
            axl.plot(net.hist['iters_monitor'], net.hist['valid_loss_output_label'], color=c_vals_l[1], zorder=-1, label='Output valid label')
            axl.plot(net.hist['iters_monitor'], net.hist['valid_loss_reg_term'], color=c_vals_l[1], zorder=-1, label='Reg valid term', linestyle='dashed')
        axl.legend()
        axl.set_ylim([0.90, 1.05])
        axl.set_ylabel('Accuracy')
        axl.set_xlabel('# Batches')
        figl.savefig(run_dir / f"loss_{hyp_dict['ruleset']}_seed{seed}_{hyp_dict['addon_name']}.png", dpi=300)
        plt.close(figl)
        print('Done!')

    # Sanity checks (notebook cell 9).
    if net_params["ml_params"]["W_freeze"]:
        assert np.allclose(Wall_lst[-1][0], Wall_lst[0][0])
    if net_params["input_layer_bias"]:
        assert net_params["input_layer_add"] is True

    if train:
        net_helpers.net_eta_lambda_analysis(net, net_params, hyp_dict)

    # ─── Save checkpoint (rebuildable by two_task_analysis.py) ─────────────────
    net_path = run_dir / f"savednet_{aname}.pt"
    torch.save({
        "state_dict": net.state_dict(),
        "net_params": net_params,
        "task_params": task_params,
        "train_params": train_params,
        "hyp_dict": hyp_dict,
        "seed": seed,
    }, net_path)
    print(f"Saved network: {net_path}")

    # ─── Save the network of every monitored stage ────────────────────────────
    stages_file = stage_snapshots.stages_path(run_dir, aname)
    stage_snapshots.save_stages(
        stages_file, counter_lst, stage_state_dicts,
        loss_lst=np.asarray(loss_lst), acc_lst=np.asarray(acc_lst))
    print(f"Saved {len(stage_state_dicts)} stage snapshots: {stages_file}")
    print(f"Done trial seed={seed}!")

    # Free memory before the next trial.
    del net, stage_state_dicts, Wall_lst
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
    parser.add_argument("--n-trials", type=int, default=N_TRIALS,
                        help=f"number of new seeds to draw (default {N_TRIALS})")
    parser.add_argument("--seed", "--seeds", type=int, nargs="+", default=SEED_LIST,
                        help="explicit seeds instead of a draw; a seed with a saved "
                             "checkpoint of this setting is refused")
    args = parser.parse_args()

    seeds = choose_seeds(args.n_trials, args.seed, OUT_DIR,
                         setting_run_name(args.more_stimulus), per_run_directory=True)

    print(f"Running {len(seeds)} independent trials: seeds={seeds}"
          f"{' (more_stimulus: 64 ring dirs)' if args.more_stimulus else ''}")
    anames = []
    for seed in seeds:
        try:
            anames.append(run_trial(seed, more_stimulus=args.more_stimulus))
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
