#!/usr/bin/env python
# coding: utf-8
"""
One-off migration of the two-task runs saved with a state bundle.

two_task.py used to write bundle_{aname}.pkl (about 30 GB per run): the
hidden activity and modulation of five test sets at every monitored training
stage. It now saves the network of each stage instead (stages_{aname}.pt) and
two_task_analysis.py recomputes the states. This script writes the stages
file of such a run from its bundle:

  - the network of each stage, rebuilt from the per-stage weights the bundle
    recorded (readout, input projection, plastic weights, layer bias);
  - the five test sets the bundle's states were recorded on, so the analysis
    of the run keeps its trials;
  - the training loss and accuracy at each monitored stage.

Before writing, it checks that every rebuilt network reproduces the hidden
activity and modulation the bundle recorded for its stage on the normal test
set (and the network output of the last stage), and it reports whether the
test sets can be redrawn from the run's task seed. A run failing the first
check gets no stages file. The checkpoint and the bundle are only read.

Usage (from the repository root):
    python two_task/migrate_two_task_bundles.py                 # every run with a bundle and no stages file
    python two_task/migrate_two_task_bundles.py --aname <name> [<name> ...]
    python two_task/migrate_two_task_bundles.py --overwrite     # rewrite existing stages files
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401  -- prepends repo-root/core to sys.path
import evaluation_trials
import mpn
import stage_snapshots

OUT_DIR = Path("twotasks")
# Largest absolute difference allowed between a recorded state and the rebuilt
# network's (hidden activity and modulation both lie in [-1, 1]; the bundle
# was recorded on the GPU, the check may run on the CPU).
STATE_TOLERANCE = 1e-3


def bundle_test_sets(bundle):
    """The five test sets of a bundle in the layout of
    `evaluation_trials.build_two_task_test_sets` (a bundle kept the loss mask
    of the normal set only)."""
    test_sets = {}
    for variant in evaluation_trials.VARIANTS:
        suffix = "" if variant == "normal" else f"_{variant}"
        test_sets[variant] = {
            "input": np.asarray(bundle[f"test_input{suffix}_np"]),
            "output": np.asarray(bundle[f"test_output{suffix}_np"]),
            "task": np.asarray(bundle[f"test_task{suffix}"]),
            "label_task_comb": np.asarray(bundle[f"label_task_comb{suffix}"]),
        }
    test_sets["normal"]["mask"] = np.asarray(bundle["test_mask_np"])
    return test_sets


def stage_state_dicts(net, final_state, bundle):
    """state_dict of the network at every recorded stage: the final
    checkpoint's, with each trained weight replaced by the stage's value.

    Raises if the network trains a parameter the bundle did not record per
    stage (for example a learned eta), since that stage cannot be rebuilt.
    """
    layer_names = [name[:-2] for name in final_state
                   if name.startswith("mp_layer") and name.endswith(".W")]
    if len(layer_names) != 1:
        raise ValueError(f"expected one plastic layer, found {layer_names}")
    layer = layer_names[0]                      # "mp_layer1"
    layer_index = layer[len("mp_layer"):]       # "1", the suffix of the db keys
    recorded = {"W_output", "W_initial_linear.weight", f"{layer}.W", f"{layer}.b"}
    trained = {name for name, p in net.named_parameters() if p.requires_grad}
    if trained != recorded:
        raise ValueError(
            f"trained parameters {sorted(trained)} differ from the ones a bundle "
            f"records per stage {sorted(recorded)}")

    def like(name, value):
        return torch.as_tensor(np.asarray(value), dtype=final_state[name].dtype).reshape(
            final_state[name].shape).clone()

    state_dicts = []
    for stage in range(len(bundle["counter_lst"])):
        state = {name: value.detach().cpu().clone() for name, value in final_state.items()}
        state["W_output"] = like("W_output", bundle["Woutput_lst"][stage])
        state["W_initial_linear.weight"] = like(
            "W_initial_linear.weight", bundle["Winput_lst"][stage])
        state[f"{layer}.W"] = like(f"{layer}.W", bundle["Wall_lst"][stage][0])
        # The layer bias is recorded with the states, repeated per trial and step.
        bias = np.asarray(bundle["db_lst"][0][stage][f"b{layer_index}"])
        state[f"{layer}.b"] = like(f"{layer}.b", bias.reshape(-1, bias.shape[-1])[0])
        state_dicts.append(state)
    return state_dicts, layer_index


def check_stages(net, state_dicts, bundle, layer_index):
    """Largest absolute difference, over the stages, between the states the
    bundle recorded on the normal test set and the rebuilt networks'."""
    worst = 0.0
    n_stage = len(state_dicts)
    for stage, state in enumerate(state_dicts):
        net.load_state_dict(state)
        outputs, states = stage_snapshots.record_states(net, bundle["test_input_np"])
        recorded = bundle["db_lst"][0][stage]
        errors = {key: float(np.abs(states[f"{key}{layer_index}"]
                                    - np.asarray(recorded[f"{key}{layer_index}"])).max())
                  for key in ("hidden", "M")}
        if stage == n_stage - 1:   # a bundle kept the outputs of the last stage only
            errors["output"] = float(np.abs(
                outputs - np.asarray(bundle["netout_lst"][0][-1])).max())
        print(f"    stage {stage} (dataset {bundle['counter_lst'][stage]}): "
              + ", ".join(f"{key} {err:.2e}" for key, err in errors.items()))
        worst = max(worst, *errors.values())
    return worst


def seed_redraws_test_sets(task_params, train_params, test_sets):
    """Whether drawing the test sets from the run's task seed gives the
    bundle's trials (informative only: the migrated run keeps the bundle's)."""
    redrawn = evaluation_trials.build_two_task_test_sets(
        task_params, train_params["valid_n_batch"], task_params["hp"]["seed"])
    differing = [
        f"{variant}/{key}"
        for variant, stored in test_sets.items() for key, value in stored.items()
        if redrawn[variant][key].shape != value.shape
        or not np.allclose(redrawn[variant][key], value)]
    return differing


def migrate(aname, overwrite=False):
    run_dir = OUT_DIR / aname
    ckpt_path = run_dir / f"savednet_{aname}.pt"
    bundle_path = run_dir / f"bundle_{aname}.pkl"
    stages_file = stage_snapshots.stages_path(run_dir, aname)
    if stages_file.exists() and not overwrite:
        print(f"[{aname}] stages file exists, skipped")
        return True
    print(f"[{aname}] reading {bundle_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    net = mpn.DeepMultiPlasticNet(ckpt["net_params"], verbose=False)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    state_dicts, layer_index = stage_state_dicts(net, ckpt["state_dict"], bundle)

    worst = check_stages(net, state_dicts, bundle, layer_index)
    if worst > STATE_TOLERANCE:
        print(f"[{aname}] FAILED: rebuilt networks differ from the recorded states "
              f"by up to {worst:.2e} (> {STATE_TOLERANCE:.0e}); no stages file written")
        return False

    test_sets = bundle_test_sets(bundle)
    differing = seed_redraws_test_sets(ckpt["task_params"], ckpt["train_params"], test_sets)
    print(f"    test sets redrawn from task seed {ckpt['task_params']['hp']['seed']}: "
          + ("identical to the bundle's" if not differing else f"differ in {differing}"))

    # A bundle stored counter * n_epochs_per_set + 1; the stages file holds
    # the dataset index itself.
    epochs = int(bundle["epoch_multiply"])
    counters = [(int(c) - 1) // epochs for c in bundle["counter_lst"]]
    # The loss and accuracy of each monitored stage come from training
    # itself: unlike the states, they cannot be recomputed from the networks.
    stage_snapshots.save_stages(
        stages_file, counters, state_dicts, test_sets=test_sets,
        loss_lst=np.asarray(bundle["loss_lst"], dtype=float),
        acc_lst=np.asarray(bundle["acc_lst"], dtype=float), source="bundle")
    print(f"[{aname}] wrote {stages_file} ({len(state_dicts)} stages, "
          f"largest state difference {worst:.2e})")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--aname", nargs="+", default=None,
                        help="runs to migrate (default: every run with a bundle)")
    parser.add_argument("--overwrite", action="store_true",
                        help="rewrite stages files that already exist")
    args = parser.parse_args()
    anames = args.aname or sorted(
        p.name for p in OUT_DIR.iterdir()
        if p.is_dir() and (p / f"bundle_{p.name}.pkl").exists())
    failed = [aname for aname in anames if not migrate(aname, args.overwrite)]
    if failed:
        raise SystemExit(f"not migrated: {failed}")


if __name__ == "__main__":
    main()
