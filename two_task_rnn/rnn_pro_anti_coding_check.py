"""Does the two-task RNN code the stimulus or the response during the trial?
Study script of docs/two_task_rnn.md: a check on real test trials, independent
of the fixed-point solve.

For each task and each time point, a linear map from (cos, sin) of the
stimulus angle to the hidden state is fitted over the test trials. The two
tasks' maps are then compared at the same stimulus: +1 means the same
stimulus sits at the same place in both tasks (a stimulus code), -1 at the
opposite place (a response code, since the anti response is the stimulus + pi).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent                 # two_task_rnn/: the sibling scripts
sys.path.insert(0, str(HERE))
sys.path.insert(0, "one_task")
from d_combine_seeds import normal_trials_of, time_stamps_of, tta  # noqa: E402
import one_task_rnn_analysis as rnn_analysis  # noqa: E402

RNN_DIR = Path("twotasks_rnn")                         # networks, pickles and figures (gitignored)
ANAME = "delaygofamily_seed7_rnnreg1e3+hidden200+steplr"
ckpt = torch.load(RNN_DIR / f"savednet_{ANAME}.pt", map_location="cpu", weights_only=False)
with open(RNN_DIR / f"param_{ANAME}_param.json") as f:
    cfg = json.load(f)
net_params = cfg["net_params"]
print("RNN settings: " + ", ".join(f"{k}={net_params.get(k)}" for k in
      ("net_type", "n_hidden", "alpha", "act_fn", "activation", "hidden_bias", "noise_scale")
      if k in net_params))
print("task settings: " + ", ".join(f"{k}={cfg['task_params'].get(k)}" for k in
      ("rules", "dt", "sigma_x", "fixate_off", "randomize_inputs") if k in cfg["task_params"]))
net = rnn_analysis._rebuild_rnn(ckpt["net_params"])
net.load_state_dict(ckpt["state_dict"])
net.eval()
print(f"activation module: {getattr(net, 'act_fn', None)}  "
      f"parameters: {[n for n, _ in net.named_parameters()]}")

# 1. Outputs at the response-period fixed points: was each rule solved on its own template?
for rule in ("delaygo", "delayanti"):
    with open(RNN_DIR / f"fixed_points_hidden_{ANAME}_{rule}.pkl", "rb") as f:
        d = pickle.load(f)
    e = d["results"]["longresponse"]
    angles = np.asarray(d["angles"], dtype=float)[np.asarray(e["stim"], dtype=int)]
    out = np.asarray(e["hidden_out"], dtype=float).reshape(len(angles), -1)
    target = np.stack([np.sin(angles), np.cos(angles)], axis=1)
    corr = np.corrcoef(np.hstack([out[:, 1:3], target]).T)[:2, 2:]
    print(f"{rule:10s} response fixed points, output channels 1-2 against (sin, cos) of the "
          f"stimulus: {np.round(corr, 2).tolist()}")

# 2. Trial states.
for trials_seed in (593, 21):
    normal, task_params, _ = normal_trials_of(f"delaygofamily_seed{trials_seed}_reg1e3+hidden200")
    x = np.asarray(normal["input"], dtype=float)
    net_out, db = tta.stage_snapshots.record_states(net, x)
    hidden = np.asarray(db["hidden"], dtype=float)
    stamps = time_stamps_of(x, 0 if task_params["fixate_off"] else 1)
    task = np.asarray(normal["task"]).astype(int).ravel()
    stim = x[:, stamps["stimulus_start"] + 1:stamps["stimulus_end"] - 1, 1:5].mean(axis=1)
    modality = (np.linalg.norm(stim[:, 2:], axis=1) > np.linalg.norm(stim[:, :2], axis=1)).astype(int)
    pair = np.where(modality[:, None] == 0, stim[:, :2], stim[:, 2:])
    theta = np.arctan2(pair[:, 0], pair[:, 1])           # channels are (sin, cos)
    design = np.stack([np.cos(theta), np.sin(theta), np.ones_like(theta)], axis=1)
    out_theta = np.arctan2(net_out[:, -1, 1], net_out[:, -1, 2])
    for t_id in (0, 1):
        gap = np.angle(np.exp(1j * (out_theta[task == t_id] - theta[task == t_id])))
        print(f"trials of seed {trials_seed}: task {t_id}, {int((task == t_id).sum())} trials, "
              f"modality counts {np.bincount(modality[task == t_id], minlength=2).tolist()}, "
              f"final output angle minus stimulus angle: median {np.degrees(np.median(np.abs(gap))):.0f} deg")
    probe = np.stack([np.cos(np.linspace(0, 2 * np.pi, 64, endpoint=False)),
                      np.sin(np.linspace(0, 2 * np.pi, 64, endpoint=False))], axis=1)
    times = {"end of Stimulus": stamps["stimulus_end"] - 1, "mid Memory":
             (stamps["delay_start"] + stamps["delay_end"]) // 2, "end of Memory":
             stamps["delay_end"] - 1, "end of Response": stamps["trial_end"]}
    for label, t in times.items():
        for m in np.unique(modality):
            maps, r2, offsets = [], [], []
            for t_id in (0, 1):
                keep = (task == t_id) & (modality == m)
                if keep.sum() < 6:
                    break
                coef, *_ = np.linalg.lstsq(design[keep], hidden[keep, t], rcond=None)
                resid = hidden[keep, t] - design[keep] @ coef
                total = hidden[keep, t] - hidden[keep, t].mean(axis=0)
                r2.append(1 - (resid ** 2).sum() / (total ** 2).sum())
                maps.append(coef[:2])
                offsets.append(coef[2])
            if len(maps) < 2:
                continue
            a, b = probe @ maps[0], probe @ maps[1]
            cos_same = np.mean(np.sum(a * b, axis=1)
                               / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
            radius = np.mean([np.sqrt(np.mean(np.sum(v ** 2, axis=1))) for v in (a, b)])
            print(f"  {label:16s} modality {m}: same-stimulus cosine between tasks {cos_same:+.2f}  "
                  f"(fit R2 {r2[0]:.2f}, {r2[1]:.2f}; task offset / ring radius "
                  f"{np.linalg.norm(offsets[0] - offsets[1]) / radius:.2f})")
