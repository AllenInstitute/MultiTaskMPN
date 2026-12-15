"""Is the two-task RNN's hidden state organized like the MPN's hidden activity
or like its effective modulation? Study script of docs/two_task_rnn.md.

Part 1, trial activity: the d_combine measure of the two-task figures (uncentered
variance of one task/period's states inside the top two PCs of another's),
for the RNN's hidden state on the test trials the MPN runs share (seed
593's), beside the ten MPN networks on those same trials.

Part 2, fixed points: how the two tasks' rings of fixed points relate at the
same stimulus (the content of the twotask_*_fixed_points_3d figures), for
the RNN's hidden state and the three representations of the MPN (seed 21).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent                 # two_task_rnn/: the sibling scripts
sys.path.insert(0, str(HERE))
sys.path.insert(0, "one_task")
from d_combine_seeds import LABELS, PERMUTE, normal_trials_of, time_stamps_of, tta  # noqa: E402
import one_task_rnn_analysis as rnn_analysis  # noqa: E402

RNN_DIR = Path("twotasks_rnn")                         # networks, pickles and figures (gitignored)
RNN_ANAME = sys.argv[1] if len(sys.argv) > 1 else "delaygofamily_seed7_rnnreg1e3+hidden200+steplr"
MPN = "delaygofamily_seed{}_reg1e3+hidden200"
SHARED = 593
np.set_printoptions(precision=2, suppress=True, linewidth=200)

task = np.arange(8) % 2
period = np.arange(8) // 2
same_task = task[:, None] == task[None, :]
same_period = period[:, None] == period[None, :]
PAIR_TYPES = {"same task, other period": same_task & ~same_period,
              "other task, same period": ~same_task & same_period,
              "other task, other period": ~same_task & ~same_period}
OFF_DIAGONAL = ~np.eye(8, dtype=bool)


# ---------------------------------------------------------------- part 1
ckpt = torch.load(RNN_DIR / f"savednet_{RNN_ANAME}.pt", map_location="cpu", weights_only=False)
net = rnn_analysis._rebuild_rnn(ckpt["net_params"])
net.load_state_dict(ckpt["state_dict"])
net.eval()

normal, task_params, _ = normal_trials_of(MPN.format(SHARED))
net_out, db = tta.stage_snapshots.record_states(net, normal["input"])
hidden = np.asarray(db["hidden"])
mask = np.asarray(normal["mask"], dtype=bool)
error = (np.asarray(net_out) - np.asarray(normal["output"])) ** 2
stamps = time_stamps_of(np.asarray(normal["input"]), 0 if task_params["fixate_off"] else 1)
one_task = {"context": (0, stamps["stimulus_start"] - 1),
            "stim": (stamps["stimulus_start"], stamps["stimulus_end"]),
            "delay": (stamps["delay_start"], stamps["delay_end"] - 1),
            "resp": (stamps["delay_end"], stamps["trial_end"])}
result = tta.figure2A_pca_fve(hidden, normal["task"], {0: dict(one_task), 1: dict(one_task)},
                              k=2, max_pcs=10, center="none")
rnn_matrix = np.asarray(result["__cross_task__"]["fve_k_all"])[np.ix_(PERMUTE, PERMUTE)]
print(f"RNN {RNN_ANAME}: hidden {hidden.shape}, stamps {stamps}, "
      f"test MSE {error[np.broadcast_to(mask, error.shape)].mean():.5f}")
print("RNN hidden, rows = data, columns = PCs: " + ", ".join(LABELS))
print(rnn_matrix)

with open(RNN_DIR / "d_combine_seeds.pkl", "rb") as f:
    mpn = {seed: r["matrices"] for seed, r in pickle.load(f)["results"].items()}
with open(RNN_DIR / f"d_combine_net21_trials{SHARED}.pkl", "rb") as f:
    mpn[21] = pickle.load(f)["matrices"]
for seed in (353, 487, 591, 800):
    with open(RNN_DIR / f"d_combine_new_{seed}.pkl", "rb") as f:
        mpn[seed] = pickle.load(f)["shared"]["matrices"]
seeds = sorted(mpn)
print(f"\nMPN networks on the same trials: seeds {seeds}")

print(f"\n{'pair type':28s}{'RNN hidden':>12s}{'MPN hidden':>16s}{'MPN W.M':>16s}{'MPN M':>16s}")
for name, cells in PAIR_TYPES.items():
    line = f"{name:28s}{rnn_matrix[cells].mean():12.3f}"
    for rep in ("hidden", "w_modulation", "modulation"):
        values = [mpn[s][rep][cells].mean() for s in seeds]
        line += f"{min(values):9.2f}-{max(values):.2f}  "
    print(line)

print("\nRNN matrix against each MPN network's matrix, 56 off-diagonal cells:")
for rep in ("hidden", "w_modulation", "modulation"):
    r = [np.corrcoef(rnn_matrix[OFF_DIAGONAL], mpn[s][rep][OFF_DIAGONAL])[0, 1] for s in seeds]
    gap = [np.abs(rnn_matrix[OFF_DIAGONAL] - mpn[s][rep][OFF_DIAGONAL]).mean() for s in seeds]
    print(f"  {rep:14s} r {min(r):.2f} to {max(r):.2f} (median {np.median(r):.2f}); "
          f"mean absolute difference {min(gap):.2f} to {max(gap):.2f} (median {np.median(gap):.2f})")


# ---------------------------------------------------------------- part 2
def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)["results"]


def ring(entry, key):
    """Fixed points of one probe in stimulus order, flattened and centered."""
    points = np.asarray(entry[key], dtype=float)
    points = points.reshape(points.shape[0], -1)
    points = points[np.argsort(np.asarray(entry["stim"], dtype=int))]
    return points - points.mean(axis=0), points.mean(axis=0)


def cosine_rows(a, b):
    return float(np.mean(np.sum(a * b, axis=1)
                         / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))


def top2(points):
    s = np.linalg.svd(points, compute_uv=False) ** 2
    return float(s[:2].sum() / s.sum())


sources = {
    "RNN hidden": ({r: load(RNN_DIR / f"fixed_points_hidden_{RNN_ANAME}_{r}.pkl")
                    for r in ("delaygo", "delayanti")}, "fixed_hidden"),
}
mpn_fp = {r: load(Path("twotasks") / MPN.format(21)
                  / f"fixed_points_grad_{MPN.format(21)}_{r}.pkl")
          for r in ("delaygo", "delayanti")}
print("\nMPN fixed-point entry keys: "
      + ", ".join(k for k in mpn_fp["delaygo"]["longstimulus"] if k.startswith("fixed")))
for label, key in (("MPN hidden", "fixed_hidden"), ("MPN W.M", "fixed_WM"), ("MPN M", "fixed_M")):
    sources[label] = (mpn_fp, key)

print("\nFixed points of the two tasks at the same stimulus (64 angles):")
print(f"{'':12s}{'period':14s}{'radius Pro/Anti':>16s}{'cos same stim':>15s}"
      f"{'cos opposite':>14s}{'offset/radius':>15s}{'top-2 Pro':>11s}{'top-2 Anti':>12s}")
for label, (data, key) in sources.items():
    for probe in ("longstimulus", "longdelay", "longresponse"):
        pro, pro_mean = ring(data["delaygo"][probe], key)
        anti, anti_mean = ring(data["delayanti"][probe], key)
        n = pro.shape[0]
        radius = [np.sqrt(np.mean(np.sum(x ** 2, axis=1))) for x in (pro, anti)]
        print(f"{label:12s}{probe:14s}{radius[0] / radius[1]:16.2f}"
              f"{cosine_rows(pro, anti):15.2f}{cosine_rows(pro, np.roll(anti, -n // 2, axis=0)):14.2f}"
              f"{np.linalg.norm(pro_mean - anti_mean) / np.mean(radius):15.2f}"
              f"{top2(pro):11.2f}{top2(anti):12.2f}")
