#!/usr/bin/env python
# coding: utf-8
"""
One-off migration of the single-task runs saved with per-stage traces.

one_task.py used to write param_{aname}_result.npz (2 to 3 GB per run): the
hidden activity and modulation of the test set at every monitored training
stage. It now saves the network of each stage instead (stages_{aname}.pt) and
one_task_analysis.py recomputes the states. This script writes the stages
file of such a run from its trace file:

  - the network of each stage, rebuilt from the per-stage weights the trace
    file recorded (readout, input projection, plastic weights, layer bias);
  - a learned eta, which the trace file did not record: the value of each
    stage is solved from the first modulation update of its recorded trials,
    M[1] = clamp(lam * M_init + eta * h[0] x[0]^T);
  - the test set the traces were recorded on (a checkpoint of that time holds
    no task seed to redraw it from) and the training curves.

Before writing, it checks that every rebuilt network reproduces the hidden
activity and modulation recorded for its stage (and the network output of the
last stage). A run failing that check gets no stages file. The checkpoint and
the trace file are only read.

Usage (from the repository root):
    python one_task/migrate_one_task_traces.py                  # every run with a trace file and no stages file
    python one_task/migrate_one_task_traces.py --aname <name> [<name> ...]
    python one_task/migrate_one_task_traces.py --overwrite      # rewrite existing stages files
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401  -- prepends repo-root/core to sys.path
import mpn
import stage_snapshots

OUT_DIR = Path("onetask")
# Largest absolute difference allowed between a recorded state and the rebuilt
# network's (hidden activity and modulation both lie in [-1, 1]; the traces
# were recorded on the GPU, the check may run on the CPU).
STATE_TOLERANCE = 1e-3
# Distance from a modulation bound within which an entry counts as clipped.
BOUND_MARGIN = 1e-6


def infer_eta(modulation_1, hidden_0, pre_0, lam, modulation_init, bounds):
    """Scalar eta of one stage from the first modulation update of its trials.

    modulation_1: (trials, post, pre) recorded M after the first step.
    hidden_0, pre_0: (trials, post) and (trials, pre) activity of that step.
    bounds: (upper, lower) arrays of M, as the layer stores them.

    Least squares over the entries the bounds did not clip.
    """
    update = np.einsum("bi,bj->bij", hidden_0.astype(np.float64), pre_0.astype(np.float64))
    target = modulation_1.astype(np.float64) - lam * modulation_init
    free = ((modulation_1 < bounds[0] - BOUND_MARGIN)
            & (modulation_1 > bounds[1] + BOUND_MARGIN))
    return float((target * update)[free].sum() / (update ** 2)[free].sum())


def stage_state_dicts(net, final_state, traces):
    """state_dict of the network at every recorded stage (and the eta used
    for each): the final checkpoint's, with each trained weight replaced by
    the stage's value.

    Raises if the network trains a parameter the traces neither record nor
    determine (anything but the four weights and a scalar eta).
    """
    layer_names = [name[:-2] for name in final_state
                   if name.startswith("mp_layer") and name.endswith(".W")]
    if len(layer_names) != 1:
        raise ValueError(f"expected one plastic layer, found {layer_names}")
    layer = layer_names[0]                      # "mp_layer1"
    recorded = {"W_output", "W_initial_linear.weight", f"{layer}.W", f"{layer}.b"}
    trained = {name for name, p in net.named_parameters() if p.requires_grad}
    eta_trained = f"{layer}.eta" in trained
    if trained - {f"{layer}.eta"} != recorded:
        raise ValueError(
            f"trained parameters {sorted(trained)} differ from the ones a trace "
            f"file records per stage {sorted(recorded)} (plus eta)")
    if eta_trained and final_state[f"{layer}.eta"].ndim != 0:
        raise NotImplementedError("only a scalar learned eta can be solved from the traces")

    def like(name, value):
        return torch.as_tensor(np.asarray(value), dtype=final_state[name].dtype).reshape(
            final_state[name].shape).clone()

    lam = float(final_state[f"{layer}.lam"])
    modulation_init = final_state[f"{layer}.M_init"].numpy().astype(np.float64)
    bounds = final_state[f"{layer}.M_bounds"].numpy()
    state_dicts, etas = [], []
    for stage in range(traces["Wall_stages"].shape[0]):
        state = {name: value.detach().cpu().clone() for name, value in final_state.items()}
        state["W_output"] = like("W_output", traces["Woutput_stages"][stage])
        state["W_initial_linear.weight"] = like(
            "W_initial_linear.weight", traces["Winput_stages"][stage])
        state[f"{layer}.W"] = like(f"{layer}.W", traces["Wall_stages"][stage])
        # The layer bias is recorded with the states, repeated per trial and step.
        state[f"{layer}.b"] = like(f"{layer}.b", traces["bs_stages"][stage][0, 0])
        if eta_trained:
            eta = infer_eta(traces["Ms_orig_stages"][stage][:, 1],
                            traces["hs_stages"][stage][:, 0],
                            traces["xs_stages"][stage][:, 0],
                            lam, modulation_init, bounds)
            state[f"{layer}.eta"] = like(f"{layer}.eta", eta)
        etas.append(float(state[f"{layer}.eta"]))
        state_dicts.append(state)
    return state_dicts, etas


def check_stages(net, state_dicts, traces, etas):
    """Largest absolute difference, over the stages, between the recorded
    states and the rebuilt networks' on the recorded test set."""
    layer_index = 1 if traces["Winput_stages"].size else 0
    worst = 0.0
    n_stage = len(state_dicts)
    for stage, state in enumerate(state_dicts):
        net.load_state_dict(state)
        outputs, states = stage_snapshots.record_states(
            net, traces["test_input_np"],
            keys=(f"hidden{layer_index}", f"M{layer_index}"))
        errors = {
            "hidden": float(np.abs(states[f"hidden{layer_index}"]
                                   - traces["hs_stages"][stage]).max()),
            "M": float(np.abs(states[f"M{layer_index}"]
                              - traces["Ms_orig_stages"][stage]).max())}
        if stage == n_stage - 1:   # the traces kept the output of the last stage only
            errors["output"] = float(np.abs(outputs - traces["net_out_final"]).max())
        print(f"    stage {stage} (dataset {int(traces['counter_lst'][stage])}, "
              f"eta {etas[stage]:.6f}): "
              + ", ".join(f"{key} {err:.2e}" for key, err in errors.items()))
        worst = max(worst, *errors.values())
    return worst


def migrate(aname, overwrite=False):
    ckpt_path = OUT_DIR / f"savednet_{aname}.pt"
    trace_path = OUT_DIR / f"param_{aname}_result.npz"
    stages_file = stage_snapshots.stages_path(OUT_DIR, aname)
    if stages_file.exists() and not overwrite:
        print(f"[{aname}] stages file exists, skipped")
        return True
    print(f"[{aname}] reading {trace_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    with np.load(trace_path, allow_pickle=True) as data:
        traces = {key: data[key] for key in (
            "Ms_orig_stages", "hs_stages", "bs_stages", "xs_stages", "Wall_stages",
            "Woutput_stages", "Winput_stages", "test_input_np", "test_output_np",
            "net_out_final", "labels", "counter_lst", "loss_lst", "acc_lst",
            "net_hist", "all_breaks", "response_start", "stimulus_start", "stimulus_end")}

    net = mpn.DeepMultiPlasticNet(ckpt["net_params"], verbose=False)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    state_dicts, etas = stage_state_dicts(net, ckpt["state_dict"], traces)

    worst = check_stages(net, state_dicts, traces, etas)
    if worst > STATE_TOLERANCE:
        print(f"[{aname}] FAILED: rebuilt networks differ from the recorded states "
              f"by up to {worst:.2e} (> {STATE_TOLERANCE:.0e}); no stages file written")
        return False

    test_set = {
        "input": traces["test_input_np"], "output": traces["test_output_np"],
        "labels": traces["labels"],
        "all_breaks": [[int(step) for step in breaks]
                       for breaks in traces["all_breaks"].tolist()],
        "stimulus_start": int(traces["stimulus_start"]),
        "stimulus_end": int(traces["stimulus_end"]),
        "response_start": int(traces["response_start"])}
    stage_snapshots.save_stages(
        stages_file, traces["counter_lst"], state_dicts, test_set=test_set,
        loss_lst=traces["loss_lst"], acc_lst=traces["acc_lst"],
        net_hist=traces["net_hist"].item(), source="traces")
    print(f"[{aname}] wrote {stages_file} ({len(state_dicts)} stages, "
          f"largest state difference {worst:.2e})")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--aname", nargs="+", default=None,
                        help="runs to migrate (default: every run with a trace file)")
    parser.add_argument("--overwrite", action="store_true",
                        help="rewrite stages files that already exist")
    args = parser.parse_args()
    anames = args.aname or sorted(
        p.name[len("param_"):-len("_result.npz")]
        for p in OUT_DIR.glob("param_*_result.npz"))
    failed = [aname for aname in anames if not migrate(aname, args.overwrite)]
    if failed:
        raise SystemExit(f"not migrated: {failed}")


if __name__ == "__main__":
    main()
