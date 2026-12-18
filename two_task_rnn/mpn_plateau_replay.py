"""Where would the plateau rule have stopped the saved Adam runs of the dense
solver? (study script of docs/two_task_rnn.md)

Reads the Adam loss history of every probe that ran Adam in the dense
fixed-point files of two-task runs
(twotasks/{run}/fixed_points_grad_{run}_{rule}.pkl) and replays the solver's
plateau rule on it (`loss_plateaued` of core/fixed_point.py, with the window
and tolerance two_task_analysis.py uses). It prints
  - the number of probes, their Adam steps and the range of their final loss
    (mean of the last FINAL_STEPS steps),
  - the last step at which the loss, averaged over FINAL_STEPS steps, is more
    than 1% from its final level (median and latest over the probes),
  - the step the rule stops at (earliest, median, latest) and the share of the
    steps it keeps,
  - the loss at the stop (mean of the window before it) over the final loss:
    median, largest, the number of probes more than 0.1% and 1% above, and
    the probes furthest above.
It is informative on files solved with every step (`plateau_window` 0 or not
recorded). A file solved with the stop holds histories that end there and is
left out. Nothing is solved or written, and no GPU is needed. Run from the
repository root:

    python -u two_task_rnn/mpn_plateau_replay.py [run ...]
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "two_task")
import _bootstrap  # noqa: E402,F401  -- puts core/ on the path
from fixed_point import loss_plateaued  # noqa: E402

RUNS = sys.argv[1:] or [f"delaygofamily_seed{seed}_reg1e3+hidden200"
                        for seed in (21, 353, 487, 591, 593, 597, 613, 665, 800, 922)]
RUN_DIR = Path("twotasks")                 # runs and their analysis pickles (gitignored)
RULES = ("delaygo", "delayanti")
PLATEAU_WINDOW = 5000                      # --fp-plateau-window of two_task_analysis.py
PLATEAU_REL_TOL = 1e-4                     # plateau_rel_tol of the solver
FINAL_STEPS = 1000                         # steps averaged for a loss level


def adam_histories():
    """(run, rule, probe, loss history) of every saved probe that ran Adam for
    at least two plateau windows, in files solved without the stop."""
    found = []
    for run in RUNS:
        for rule in RULES:
            path = RUN_DIR / run / f"fixed_points_grad_{run}_{rule}.pkl"
            if not path.exists():
                print(f"-- {path.name} not there")
                continue
            with open(path, "rb") as f:
                saved = pickle.load(f)
            if saved.get("plateau_window", 0):
                print(f"-- {path.name} was solved with the stop (window "
                      f"{saved['plateau_window']}); left out")
                continue
            for name, entry in saved["results"].items():
                loss = np.asarray(entry["loss_hist"], dtype=float)
                if loss.size >= 2 * PLATEAU_WINDOW:
                    found.append((run, rule, name, loss))
    return found


def last_step_off_final(loss, final, tolerance=0.01):
    """Last step at which the loss, in blocks of FINAL_STEPS steps, is more
    than `tolerance` (relative) from `final`; 0 when it never is."""
    blocks = loss[: loss.size // FINAL_STEPS * FINAL_STEPS].reshape(-1, FINAL_STEPS).mean(axis=1)
    off = np.flatnonzero(np.abs(blocks - final) > tolerance * final)
    return int(off[-1] + 1) * FINAL_STEPS if off.size else 0


def stop_step(loss):
    """Number of steps after which the solver's rule stops this run (all of
    them when it never does)."""
    history = loss.tolist()
    for n_steps in range(2 * PLATEAU_WINDOW, loss.size + 1, PLATEAU_WINDOW):
        if loss_plateaued(history[:n_steps], PLATEAU_WINDOW, PLATEAU_REL_TOL):
            return n_steps
    return loss.size


def main():
    histories = adam_histories()
    if not histories:
        print("no saved Adam run to replay")
        return
    final = np.array([loss[-FINAL_STEPS:].mean() for *_, loss in histories])
    settled = np.array([last_step_off_final(loss, level)
                        for (*_, loss), level in zip(histories, final)])
    stops = np.array([stop_step(loss) for *_, loss in histories])
    at_stop = np.array([loss[stop - PLATEAU_WINDOW:stop].mean() / level
                        for (*_, loss), stop, level in zip(histories, stops, final)])
    total = sum(loss.size for *_, loss in histories)

    print(f"{len(histories)} probes ran Adam, {total:,} steps "
          f"({min(loss.size for *_, loss in histories):,} to "
          f"{max(loss.size for *_, loss in histories):,} a probe); "
          f"final loss {final.min():.2e} to {final.max():.2e}")
    print(f"last step with the loss more than 1% from its final level: "
          f"median {np.median(settled):,.0f}, latest {settled.max():,}")
    print(f"plateau rule (window {PLATEAU_WINDOW}, tolerance {PLATEAU_REL_TOL:g}): stops after "
          f"{stops.min():,} to {stops.max():,} steps (median {np.median(stops):,.0f}), "
          f"keeps {stops.sum() / total:.1%} of the steps")
    print(f"loss at the stop over the final loss: median {np.median(at_stop):.6f}, "
          f"largest {at_stop.max():.5f}; more than 0.1% above in "
          f"{int(np.sum(at_stop > 1.001))} probes, more than 1% above in "
          f"{int(np.sum(at_stop > 1.01))}")
    print("probes furthest above their final loss at the stop:")
    for i in np.argsort(-at_stop)[:5]:
        run, rule, name, _ = histories[i]
        print(f"   {run} {rule} {name}: stop after {stops[i]:,} steps at "
              f"{at_stop[i]:.5f} of the final loss; within 1% of it from step {settled[i]:,}")


if __name__ == "__main__":
    main()
