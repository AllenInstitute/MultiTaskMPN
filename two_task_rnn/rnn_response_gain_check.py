"""In which regime of the nonlinearity do the units work on the Response ring?
Study script of docs/two_task_rnn.md.

A ring attractor needs the nonlinearity: around the ring the slope of each
unit's activation has to change with the angle (units switch on and off), or
the dynamics are linear and a ring can only decay or grow. For the trial
states at the end of the test trial's Response this prints, per task:
activity, the slope f'(pre) of every unit at every ring state (how many are
nearly off or nearly linear), how much each unit's slope changes around the
ring, and how many units carry the ring.

The same quantities are printed for the paper's network by
paper_network/held_input_check.py (part A).

usage: python two_task_rnn/rnn_response_gain_check.py RUN_NAME [RUN_NAME ...]
"""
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
RULE = {"P": (1.0, 0.0), "A": (0.0, 1.0)}          # channels 5, 6 = delaygo, delayanti
RULE_NAME = {"P": "delaygo", "A": "delayanti"}


def gain_summary(ring, slope):
    """One line on the slopes (state, unit) of the ring states (state, unit)."""
    variance = ring.var(axis=0)
    share = np.sort(variance)[::-1].cumsum() / variance.sum()
    depth = slope.max(axis=0) - slope.min(axis=0)       # change of each unit's slope around the ring
    return (f"slope mean {slope.mean():.3f}, below 0.1 in {np.mean(slope < 0.1):.2f} and above 0.9 in "
            f"{np.mean(slope > 0.9):.2f} of the unit-state pairs; change of a unit's slope around the ring: "
            f"median {np.median(depth):.3f}, 90% {np.quantile(depth, 0.9):.3f}, weighted by ring variance "
            f"{(variance * depth).sum() / variance.sum():.3f}; units holding 90% of the ring variance "
            f"{int(np.argmax(share >= 0.9)) + 1} of {ring.shape[1]}")


for aname in sys.argv[1:]:
    x, dt = test_trials_for(aname)
    t_go, T = int(np.argmax(x[0, :, 0] < 0.5)), x.shape[1]
    ckpt = torch.load(RNN_DIR / f"savednet_{aname}.pt", map_location="cpu", weights_only=False)
    net = rnn_analysis._rebuild_rnn(ckpt["net_params"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    W_in, W_rec, W_out = (getattr(net, n).detach().numpy().astype(float)
                          for n in ("W_input", "W_rec", "W_output"))
    b_hid = net.b_hidden.detach().numpy().astype(float)
    alpha, act = float(net.alpha), net.act_fn_np
    print(f"\n===== {aname} ({net.act}), {dt:g} ms per step; weight norms W_in {np.linalg.norm(W_in):.2f}, "
          f"W_rec {np.linalg.norm(W_rec):.2f}, W_out {np.linalg.norm(W_out):.2f}")
    for r in "PA":
        xr = x.copy()
        xr[:, :, 5], xr[:, :, 6] = RULE[r]
        h = np.zeros((x.shape[0], W_rec.shape[0]))
        states = np.empty((x.shape[0], T, W_rec.shape[0]))
        for t in range(T):
            h = alpha * h + (1 - alpha) * act(h @ W_rec.T + xr[:, t] @ W_in.T + b_hid)
            states[:, t] = h
        for label, t, u in (("end of Memory", t_go - 1, xr[0, t_go - 1]), ("end of Response", T - 1, xr[0, T - 1])):
            ring = states[:, t]
            pre = ring @ W_rec.T + u @ W_in.T + b_hid
            slope = 1.0 / (1.0 + np.exp(-pre)) if net.act == "softplus" else 1.0 - np.tanh(pre) ** 2
            print(f"  {RULE_NAME[r]}, {label}: mean(h^2) {np.mean(ring ** 2):.4f} (whole trial "
                  f"{np.mean(states ** 2):.4f}), {gain_summary(ring, slope)}")
