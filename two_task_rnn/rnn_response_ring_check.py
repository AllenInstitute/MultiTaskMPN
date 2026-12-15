"""Is there a ring of Response-period fixed points in the two-task RNN?
Study script of docs/two_task_rnn.md.

For each network and rule:
1. the Response input is held far beyond the 320 ms the task uses, and the
   output amplitude and the size of the state ring are followed over time;
2. the solved Response fixed points are compared with the trial states: ring
   size, read-out amplitude, and how much of them the plane of the MemoryAnti
   Stimulus principal components (the x-y plane of the 3D figure) holds.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent                 # two_task_rnn/: the sibling scripts
sys.path.insert(0, str(HERE))
sys.path.insert(0, "one_task")
from rnn_trials import test_trials_for  # noqa: E402
import one_task_rnn_analysis as rnn_analysis  # noqa: E402

RNN_DIR = Path("twotasks_rnn")                         # networks, pickles and figures (gitignored)
HOLD_MS = 20000                                    # extra Response input
RULE = {"P": (1.0, 0.0), "A": (0.0, 1.0)}          # channels 5, 6 = delaygo, delayanti
RULE_NAME = {"P": "delaygo", "A": "delayanti"}



def ring_size(points):
    """Root mean squared distance of the points from their mean."""
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


def plane_share(points, basis):
    """Share of the points' variance about their mean inside an orthonormal plane."""
    centred = points - points.mean(axis=0)
    return float(((centred @ basis.T) ** 2).sum() / (centred ** 2).sum())


def top_plane(points):
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return vt[:2]


for aname in sys.argv[1:]:
    x, dt = test_trials_for(aname)
    t_go, T = int(np.argmax(x[0, :, 0] < 0.5)), x.shape[1]
    HOLD_STEPS = int(HOLD_MS / dt)
    ckpt = torch.load(RNN_DIR / f"savednet_{aname}.pt", map_location="cpu", weights_only=False)
    net = rnn_analysis._rebuild_rnn(ckpt["net_params"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    W_in, W_rec, W_out = (getattr(net, n).detach().numpy().astype(float)
                          for n in ("W_input", "W_rec", "W_output"))
    b_hid = net.b_hidden.detach().numpy().astype(float)
    b_out = net.b_output.detach().numpy().astype(float)
    alpha, act = float(net.alpha), net.act_fn_np
    print(f"\n===== {aname} ({net.act})")

    pickles = {}
    for r, rule in RULE_NAME.items():
        with open(RNN_DIR / f"fixed_points_hidden_{aname}_{rule}.pkl", "rb") as f:
            pickles[r] = pickle.load(f)["results"]
    stim_plane = top_plane(np.asarray(pickles["A"]["longstimulus"]["fixed_hidden"], dtype=float))

    for r in "PA":
        xr = x.copy()
        xr[:, :, 5], xr[:, :, 6] = RULE[r]
        x_long = np.concatenate([xr, np.repeat(xr[:, -1:], HOLD_STEPS, axis=1)], axis=1)
        h = np.zeros((x.shape[0], W_rec.shape[0]))
        states = np.empty((x_long.shape[0], x_long.shape[1], W_rec.shape[0]))
        for t in range(x_long.shape[1]):
            h = alpha * h + (1 - alpha) * act(h @ W_rec.T + x_long[:, t] @ W_in.T + b_hid)
            states[:, t] = h
        out = states @ W_out.T + b_out
        amp = np.linalg.norm(out[:, :, 1:3], axis=2).mean(axis=0)
        size = np.array([ring_size(states[:, t]) for t in range(states.shape[1])])

        print(f"  {RULE_NAME[r]}: Response input held; time is measured from the start of Response")
        print(f"    {'time (ms)':>10s}{'output amplitude':>18s}{'state ring size':>17s}")
        marks = [("end of Memory", t_go - 1), ("end of the task's Response", T - 1)]
        marks += [(f"{s} s", t_go - 1 + int(round(s * 1000 / dt))) for s in (1, 2, 4, 8, 16, 20)]
        for label, t in marks:
            print(f"    {int((t - t_go + 1) * dt):10d}{amp[t]:18.3f}{size[t]:17.3f}   {label}")
        # Decay time constant of the ring from 2 s to 8 s after the start of Response.
        t1, t2 = t_go - 1 + int(2000 / dt), t_go - 1 + int(8000 / dt)
        floor = size[-1]
        if size[t1] - floor > 1e-6 and size[t2] - floor > 1e-6:
            tau = (t2 - t1) * dt / np.log((size[t1] - floor) / (size[t2] - floor))
            print(f"    ring decays toward its final size with a time constant of {tau / 1000:.1f} s")

        entry = pickles[r]["longresponse"]
        fixed = np.asarray(entry["fixed_hidden"], dtype=float)
        fp_out = np.asarray(entry["hidden_out"], dtype=float)
        trial_end = states[:, T - 1]
        print(f"    solved Response fixed points: ring size {ring_size(fixed):.3f} "
              f"(trial states at the end of Response {ring_size(trial_end):.3f}, "
              f"at the end of Memory {ring_size(states[:, t_go - 1]):.3f}); "
              f"read-out amplitude mean {np.linalg.norm(fp_out[:, 1:3], axis=1).mean():.3f}, "
              f"max {np.linalg.norm(fp_out[:, 1:3], axis=1).max():.3f}")
        print(f"    states after 20 s of Response input against the fixed points: ring size "
              f"{size[-1]:.3f}, centre distance "
              f"{np.linalg.norm(states[:, -1].mean(axis=0) - fixed.mean(axis=0)):.3f}")
        print(f"    share of the ring's variance inside the MemoryAnti Stimulus PC plane (x-y of the 3D figure): "
              f"trial states at the end of Response {plane_share(trial_end, stim_plane):.3f}, "
              f"Response fixed points {plane_share(fixed, stim_plane):.3f}; "
              f"inside their own best plane {plane_share(trial_end, top_plane(trial_end)):.3f}, "
              f"{plane_share(fixed, top_plane(fixed)):.3f}")
