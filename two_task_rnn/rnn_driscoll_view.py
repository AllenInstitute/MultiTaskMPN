"""The two-task RNN in the view of Driscoll et al. 2024, Fig. 2d (study script
of docs/two_task_rnn.md).

Plane: the top two PCs of the MemoryAnti states during the Memory period
(the paper's "MemoryAnti Memory state PC1 / PC2"). Top row: the Stimulus-period
trajectories of eight stimulus directions in each task, from the state at
stimulus onset (x) to the state at stimulus offset (triangle). Bottom row: the
states at the end of the Memory period for 64 directions. Color = stimulus
direction in every panel, so a network that turns the stimulus into the
response during the Stimulus period (the paper's) shows the MemoryPro panels
rotated by 180 degrees against the MemoryAnti ones.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent                 # two_task_rnn/: the sibling scripts
sys.path.insert(0, str(HERE))
sys.path.insert(0, "one_task")
from rnn_trials import test_trials_for  # noqa: E402
import one_task_rnn_analysis as rnn_analysis  # noqa: E402

sys.path[:0] = [".", "figures"]
from paper_plot import stim_color  # noqa: E402

RNN_DIR = Path("twotasks_rnn")                         # networks, pickles and figures (gitignored)
ANAME = sys.argv[1] if len(sys.argv) > 1 else "delaygofamily_seed7_rnnreg1e3+hidden200+steplr"
LABEL = sys.argv[2] if len(sys.argv) > 2 else ANAME

ckpt = torch.load(RNN_DIR / f"savednet_{ANAME}.pt", map_location="cpu", weights_only=False)
net = rnn_analysis._rebuild_rnn(ckpt["net_params"])
net.load_state_dict(ckpt["state_dict"])
net.eval()
W_in, W_rec, W_out = (getattr(net, n).detach().numpy().astype(float)
                      for n in ("W_input", "W_rec", "W_output"))
b_hid = net.b_hidden.detach().numpy().astype(float)
b_out = net.b_output.detach().numpy().astype(float)
alpha, act = float(net.alpha), net.act_fn_np


def run(x):
    h = np.zeros((x.shape[0], W_rec.shape[0]))
    states = np.empty((x.shape[0], x.shape[1], W_rec.shape[0]))
    for t in range(x.shape[1]):
        h = alpha * h + (1 - alpha) * act(h @ W_rec.T + x[:, t] @ W_in.T + b_hid)
        states[:, t] = h
    return states, states @ W_out.T + b_out


template = test_trials_for(ANAME)[0][0]
stim_on = np.abs(template[:, 1:5]).sum(axis=1) > 0.5
t_stim, t_mem = int(np.argmax(stim_on)), int(len(stim_on) - np.argmax(stim_on[::-1]))
t_go = int(np.argmax(template[:, 0] < 0.5))
pair = (3, 4) if np.abs(template[t_stim, 3:5]).sum() > np.abs(template[t_stim, 1:3]).sum() else (1, 2)


def trials(angles, rule):
    """The test set's timing with the stimulus at `angles` and the cue of `rule` (0 pro, 1 anti)."""
    x = np.repeat(template[None], len(angles), axis=0)
    x[:, :, 1:5] = 0.0
    x[:, t_stim:t_mem, pair[0]] = np.sin(angles)[:, None]
    x[:, t_stim:t_mem, pair[1]] = np.cos(angles)[:, None]
    x[:, :, 5], x[:, :, 6] = (1.0, 0.0) if rule == 0 else (0.0, 1.0)
    return x


dense = np.linspace(0, 2 * np.pi, 64, endpoint=False)
coarse = np.linspace(0, 2 * np.pi, 8, endpoint=False)
states = {(rule, n): run(trials(a, rule)) for rule in (0, 1) for n, a in (("dense", dense), ("coarse", coarse))}

memory_anti = states[(1, "dense")][0][:, t_mem:t_go].reshape(-1, W_rec.shape[0])
mean = memory_anti.mean(axis=0)
_, sing, vt = np.linalg.svd(memory_anti - mean, full_matrices=False)
basis = vt[:2]
print(f"{ANAME}: MemoryAnti Memory plane holds {np.sum(sing[:2] ** 2) / np.sum(sing ** 2):.2f} "
      f"of the MemoryAnti Memory variance")


def project(h):
    return (h - mean) @ basis.T


names = {0: "MemoryPro", 1: "MemoryAnti"}
fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.6))
limit = 0.0
for col, rule in enumerate((1, 0)):
    hidden, out = states[(rule, "coarse")]
    ax = axes[0, col]
    for k in range(len(coarse)):
        path = project(hidden[k, t_stim - 1:t_mem])
        color = stim_color(k, len(coarse))
        ax.plot(path[:, 0], path[:, 1], color=color, lw=2.2, alpha=0.9)
        ax.scatter(path[-1, 0], path[-1, 1], color=color, marker="^", s=70, zorder=3)
        limit = max(limit, np.abs(path).max())
    start = project(hidden[:, t_stim - 1]).mean(axis=0)
    ax.scatter(start[0], start[1], color="k", marker="x", s=90, lw=2.5, zorder=4)
    ax.set_title(f"{names[rule]}\nStimulus period", fontsize=11)

    hidden, out = states[(rule, "dense")]
    ring = project(hidden[:, t_go - 1])
    ax = axes[1, col]
    ax.scatter(ring[:, 0], ring[:, 1], color=[stim_color(k, len(dense)) for k in range(len(dense))], s=28)
    limit = max(limit, np.abs(ring).max())
    ax.set_title("End of Memory", fontsize=11)
    angle = np.arctan2(out[:, -1, 1], out[:, -1, 2])
    gap = np.degrees(np.angle(np.exp(1j * (angle - dense))))
    print(f"   {names[rule]}: final response minus stimulus, median |gap| {np.median(np.abs(gap)):.0f} deg")
for ax in axes.ravel():
    ax.set_xlim(-1.12 * limit, 1.12 * limit)
    ax.set_ylim(-1.12 * limit, 1.12 * limit)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("MemoryAnti Memory PC1")
for ax in axes[:, 0]:
    ax.set_ylabel("MemoryAnti Memory PC2")
fig.suptitle(LABEL, fontsize=10)
fig.tight_layout()
out_path = RNN_DIR / f"driscoll_view_{ANAME}.png"
fig.savefig(out_path, dpi=200)
print(f"Saved {out_path}")
