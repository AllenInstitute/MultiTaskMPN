"""Matrices of one two-task network on the test trials of another run.

usage: python two_task_rnn/d_combine_cross.py NETWORK_SEED TRIALS_SEED
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d_combine_seeds import d_combine_of  # noqa: E402

FULL = "delaygofamily_seed{}_reg1e3+hidden200"
net_seed, trial_seed = int(sys.argv[1]), int(sys.argv[2])
result = d_combine_of(FULL.format(net_seed), trials_aname=FULL.format(trial_seed))
out = Path("twotasks_rnn") / f"d_combine_net{net_seed}_trials{trial_seed}.pkl"
with open(out, "wb") as f:
    pickle.dump(result, f)
print(f"network {net_seed} on the trials of {trial_seed}: stamps {result['time_stamps']}, "
      f"test MSE {result['test_mse']:.5f}; saved {out}")
