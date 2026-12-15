"""Cross-period variance matrices (d_combine) of every saved two-task run.

Study script of docs/two_task_rnn.md, whose helpers the other two_task_rnn/
scripts import. It feeds the analysis' own
function (two_task_analysis._cross_task_period_pca_series) with the final
network's states on the run's test trials, the way two_task_analysis.main
does, and is checked against the analysis cache of every run that has one.
"""
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "two_task")
import two_task_analysis as tta  # noqa: E402

OUT = Path("twotasks_rnn") / "d_combine_seeds.pkl"
PERMUTE = [0, 4, 1, 5, 2, 6, 3, 7]
LABELS = ["Pro Context", "Anti Context", "Pro Stim", "Anti Stim",
          "Pro Memory", "Anti Memory", "Pro Response", "Anti Response"]


def time_stamps_of(test_input, shift_index):
    """Period boundaries of the normal trials, as two_task_analysis.main reads them."""
    stamps = {"delay_end": int(np.nonzero(test_input[0, :, 0] < 0.5)[0][0]) - 1}
    chosen = 0
    while True:
        ring = test_input[chosen, :, 2 - shift_index:6 - shift_index].sum(axis=1)
        on = np.where(ring > 0.5)[0]
        if on.size:
            break
        chosen += 1
    stamps["stimulus_start"] = int(on[0])
    stamps["stimulus_end"] = int(on[-1]) + 1
    stamps["delay_start"] = int(on[-1]) + 1
    stamps["trial_end"] = len(ring) - 1
    return stamps


def normal_trials_of(aname):
    """Normal test trials of a run and the task settings they were drawn with."""
    run_dir = tta.OUT_DIR / aname
    ckpt = torch.load(run_dir / f"savednet_{aname}.pt", map_location="cpu", weights_only=False)
    stages = tta.stage_snapshots.load_stages(tta.stage_snapshots.stages_path(run_dir, aname))
    sets = tta.evaluation_trials.two_task_test_sets(
        ckpt["task_params"], ckpt["train_params"], stages)
    return sets["normal"], ckpt["task_params"], stages


def d_combine_of(aname, trials_aname=None):
    """Matrices of the network `aname` on the test trials of `trials_aname`."""
    run_dir = tta.OUT_DIR / aname
    ckpt = torch.load(run_dir / f"savednet_{aname}.pt", map_location="cpu", weights_only=False)
    net_params = ckpt["net_params"]
    net = tta._rebuild_net(net_params)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    stages = tta.stage_snapshots.load_stages(tta.stage_snapshots.stages_path(run_dir, aname))
    normal, task_params, _ = normal_trials_of(trials_aname or aname)

    net_out, db = tta.stage_snapshots.record_states(net, normal["input"])
    layer_index = 1 if net_params["input_layer_add"] else 0
    shift_index = 0 if task_params["fixate_off"] else 1
    stamps = time_stamps_of(np.asarray(normal["input"]), shift_index)
    one_task = {"context": (0, stamps["stimulus_start"] - 1),
                "stim": (stamps["stimulus_start"], stamps["stimulus_end"]),
                "delay": (stamps["delay_start"], stamps["delay_end"] - 1),
                "resp": (stamps["delay_end"], stamps["trial_end"])}
    periods = {0: dict(one_task), 1: dict(one_task)}

    W_eff = (net.mp_layer1.W if net_params["input_layer_add"] else net.mp_layer0.W
             ).data.detach().cpu().numpy()
    series = tta._cross_task_period_pca_series(
        db[f"hidden{layer_index}"], np.asarray(db[f"M{layer_index}"]), W_eff,
        normal["task"], periods, top_k=2, max_pcs=10, center="none")
    matrices = {name: np.asarray(res["__cross_task__"]["fve_k_all"])[np.ix_(PERMUTE, PERMUTE)]
                for name, res in series}

    mask = np.asarray(normal["mask"], dtype=bool)
    error = (np.asarray(net_out) - np.asarray(normal["output"])) ** 2
    return {"matrices": matrices, "time_stamps": stamps,
            "test_mse": float(error[np.broadcast_to(mask, error.shape)].mean()),
            "train_acc_last": float(np.asarray(stages["acc_lst"])[-1]),
            "train_loss_last": float(np.asarray(stages["loss_lst"])[-1]),
            "n_trials": int(np.asarray(normal["input"]).shape[0])}


def main():
    anames = sorted(p.parent.name for p in tta.OUT_DIR.glob("*/savednet_*.pt"))
    results = {}
    for aname in anames:
        start = time.time()
        seed = int(re.search(r"_seed(\d+)", aname).group(1))
        results[seed] = d_combine_of(aname)
        r = results[seed]
        print(f"seed {seed}: {time.time() - start:5.0f} s  trials {r['n_trials']}  "
              f"stamps {r['time_stamps']}  test MSE {r['test_mse']:.5f}  "
              f"train acc {r['train_acc_last']:.4f}", flush=True)
        cache = tta.OUT_DIR / aname / f"d_combine_{aname}.pkl"
        if cache.exists():
            with open(cache, "rb") as f:
                saved = pickle.load(f)
            for name, matrix in r["matrices"].items():
                diff = np.max(np.abs(matrix - np.asarray(saved[name]["fve_k_all"])))
                print(f"    vs the analysis cache, {name}: largest difference {diff:.2e}",
                      flush=True)
        with open(OUT, "wb") as f:
            pickle.dump({"labels": LABELS, "results": results}, f)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
