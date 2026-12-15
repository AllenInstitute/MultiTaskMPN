"""Cell-level consistency of the d_combine matrices over the ten two-task runs.

Study script of docs/two_task_rnn.md. Extends the summary of the earlier runs
to the four networks trained on 2026-12-13: each is run on its own test trials
(checked against its analysis cache) and on the trials the five runs of
2026-09-20 share (seed 593's), so the ten networks can be compared on one
trial set.
"""
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                 # two_task_rnn/: the sibling scripts
DATA_DIR = Path("twotasks_rnn")                        # the matrices saved by the d_combine scripts
sys.path.insert(0, str(HERE))
from d_combine_seeds import LABELS, d_combine_of  # noqa: E402

FULL = "delaygofamily_seed{}_reg1e3+hidden200"
TITLES = {"hidden": "Hidden", "modulation": "Modulation", "w_modulation": "Eff. modulation"}
SHARED = 593
NEW = (353, 487, 591, 800)


def seed_path(seed):
    return DATA_DIR / f"d_combine_new_{seed}.pkl"


def compute(seed):
    """Run one new network on its own and on the shared trials; save after each."""
    result = {}
    result["own"] = d_combine_of(FULL.format(seed))
    with open(seed_path(seed), "wb") as f:
        pickle.dump(result, f)
    result["shared"] = d_combine_of(FULL.format(seed), trials_aname=FULL.format(SHARED))
    with open(seed_path(seed), "wb") as f:
        pickle.dump(result, f)
    own, shared = result["own"], result["shared"]
    with open(Path("twotasks") / FULL.format(seed) / f"d_combine_{FULL.format(seed)}.pkl",
              "rb") as f:
        cache = pickle.load(f)
    gaps = {name: float(np.max(np.abs(np.asarray(cache[name]["fve_k_all"]) - matrix)))
            for name, matrix in own["matrices"].items()}
    print(f"seed {seed}: own stamps {own['time_stamps']}, test MSE {own['test_mse']:.5f} "
          f"(shared trials {shared['test_mse']:.5f}), train acc {own['train_acc_last']:.4f}, "
          f"cache labels equal {cache['hidden']['labels'] == list(LABELS)}, "
          f"largest difference to the cache {gaps}", flush=True)


if len(sys.argv) > 1:
    for seed in map(int, sys.argv[1:]):
        compute(seed)
    sys.exit(0)

new = {}
for seed in NEW:
    with open(seed_path(seed), "rb") as f:
        new[seed] = pickle.load(f)

with open(DATA_DIR / "d_combine_seeds.pkl", "rb") as f:
    old = pickle.load(f)["results"]
with open(DATA_DIR / f"d_combine_net21_trials{SHARED}.pkl", "rb") as f:
    seed21_shared = pickle.load(f)

own = {seed: result["matrices"] for seed, result in old.items()}
own.update({seed: new[seed]["own"]["matrices"] for seed in NEW})
shared = {seed: result["matrices"] for seed, result in old.items()}
shared[21] = seed21_shared["matrices"]
shared.update({seed: new[seed]["shared"]["matrices"] for seed in NEW})
seeds = sorted(own)

task = np.arange(8) % 2
period = np.arange(8) // 2
same_task = task[:, None] == task[None, :]
same_period = period[:, None] == period[None, :]
response = period == 3
PAIR_TYPES = {"same task, other period": same_task & ~same_period,
              "other task, same period": ~same_task & same_period,
              "other task, other period": ~same_task & ~same_period}
RESPONSE_BLOCK = response[:, None] != response[None, :]
np.set_printoptions(precision=3, suppress=True, linewidth=200)


def corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


print("\nseeds: " + "".join(f"{s:>8d}" for s in seeds))
for heading, matrices in (("own test trials", own), ("shared test trials", shared)):
    print(f"\n######## {heading}")
    for name, title in TITLES.items():
        stack = np.stack([matrices[s][name] for s in seeds])
        pair_r = [corr(stack[i], stack[j]) for i, j in combinations(range(len(seeds)), 2)]
        sd = stack.std(axis=0, ddof=1)
        print(f"\n== {title}: pairwise r of the 64 cells {min(pair_r):.4f} to {max(pair_r):.4f} "
              f"(median {np.median(pair_r):.4f}); cells with SD above 0.1: "
              f"{int((sd > 0.1).sum())} of 64 (largest SD {sd.max():.3f})")
        over = np.argwhere(sd > 0.1)
        print("   cells above 0.1 (data row, PC column): "
              + "; ".join(f"{LABELS[i]} / {LABELS[j]}" for i, j in over))
        for block, cells in PAIR_TYPES.items():
            values = stack[:, cells].mean(axis=1)
            print(f"   {block:28s}" + "".join(f"{v:8.3f}" for v in values)
                  + f"   range {values.min():.3f} to {values.max():.3f}")
        values = stack[:, RESPONSE_BLOCK].mean(axis=1)
        print(f"   {'Response with non-Response':28s}" + "".join(f"{v:8.3f}" for v in values)
              + f"   range {values.min():.3f} to {values.max():.3f}")
        for row in ("Pro Context", "Anti Context"):
            for col in ("Pro Stim", "Anti Stim", "Pro Memory", "Anti Memory"):
                cell = stack[:, LABELS.index(row), LABELS.index(col)]
                print(f"   {row + ' data / ' + col + ' PCs':28s}"
                      + "".join(f"{v:8.3f}" for v in cell))

print("\n######## the same network on its own and on the shared trials")
both = {21: (old[21], seed21_shared)}
both.update({seed: (new[seed]["own"], new[seed]["shared"]) for seed in NEW})
for seed, (a, b) in both.items():
    print(f"  network {seed}: own stamps {a['time_stamps']} -> shared {b['time_stamps']}")
    for name, title in TITLES.items():
        gap = np.abs(a["matrices"][name] - b["matrices"][name])
        at = np.unravel_index(np.argmax(gap), gap.shape)
        moves = [abs(a["matrices"][name][cells].mean() - b["matrices"][name][cells].mean())
                 for cells in PAIR_TYPES.values()]
        context_rows = gap[:2].max()
        print(f"    {title:16s} r {corr(a['matrices'][name], b['matrices'][name]):.4f}, largest "
              f"cell change {gap.max():.3f} at ({LABELS[at[0]]} data, {LABELS[at[1]]} PCs), "
              f"largest in a Context row {context_rows:.3f}, "
              f"largest pair-type mean change {max(moves):.3f}")

print("\nruns: " + "; ".join(
    f"seed {s}: test MSE {r['test_mse']:.5f}, train acc {r['train_acc_last']:.4f}"
    for s, r in sorted({**old, **{k: v['own'] for k, v in new.items()}}.items())))
