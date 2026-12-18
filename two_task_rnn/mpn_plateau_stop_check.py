"""Does stopping Adam on a loss plateau change what the dense solver's
synthesized-seed probes find? (study script of docs/two_task_rnn.md)

The dense fixed-point files of the ten standard two-task networks
(twotasks/{run}/fixed_points_grad_{run}_{rule}.pkl) were solved with every
synthesized-seed probe running Adam for all of its 500,000 steps. This check
solves those probes again with the solver itself, on the trial template the
saved file selected, with the same seeds and settle time, but with Adam
stopped where its loss has stopped falling (`plateau_window` of
core/grad_fixed_points.py, the setting two_task_analysis.py now uses). The
per-candidate rescue is left out on both sides: the saved files hold the
candidates as the batch solve left them. Per probe it prints
  - the Adam steps taken and the loss at the last of them, new and saved,
  - the largest difference between the new and the saved starting states,
  - how many candidates meet the solver's criterion, new and saved,
  - how far each candidate ends from its saved end state, in radii of the
    ring of Memory fixed points (median and largest over the 64, the number
    further than MOVED_RADII, and the largest over the candidates that met
    the criterion in the saved file),
  - the median leak-normalized relative step, new and saved.
The solved files go to twotasks_rnn/plateau_check/; the run folders are only
read. Run from the repository root:

    python -u two_task_rnn/mpn_plateau_stop_check.py [run:rule ...] [--allow-cpu]
"""
import sys
from pathlib import Path

import numpy as np

# The sibling script also puts core/ on the path.
from mpn_settle_check import load_network, load_pickle
from compute_device import fixed_point_device, split_allow_cpu  # noqa: E402
from grad_fixed_points import solve_period_modulation_fixed_points  # noqa: E402

ARGS, ALLOW_CPU = split_allow_cpu(sys.argv[1:])   # --allow-cpu: run without a GPU
# Two rules whose synthesized-seed probes found fixed points (3 and 10 candidates
# of the Context probe), and the one with the probe whose saved loss still fell,
# by 1.4%, after the step the plateau rule stops at.
CASES = ARGS or ["delaygofamily_seed21_reg1e3+hidden200:delaygo",
                 "delaygofamily_seed922_reg1e3+hidden200:delayanti",
                 "delaygofamily_seed593_reg1e3+hidden200:delayanti"]
RUN_DIR = Path("twotasks")                        # runs and their analysis pickles (gitignored)
OUT_DIR = Path("twotasks_rnn") / "plateau_check"  # files solved here (gitignored)
ADAM_STEPS = 500000                               # --fp-steps of the saved files
PLATEAU_WINDOW = 5000                             # --fp-plateau-window of two_task_analysis.py
MOVED_RADII = 0.05                                # a candidate further than this ended elsewhere


def flat(points):
    """(points, features) from modulation matrices of any shape."""
    points = np.asarray(points, dtype=float)
    return points.reshape(points.shape[0], -1)


def solve_again(run, rule, saved, device):
    """The saved file's template solved again with the plateau stop; returns
    the new file's contents."""
    folder = RUN_DIR / run
    net, checkpoint = load_network(folder, run, device)
    net_params = checkpoint["net_params"]
    layer = net.mp_layer1 if net_params["input_layer_add"] else net.mp_layer0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = solve_period_modulation_fixed_points(
        run, OUT_DIR, net,
        {key: checkpoint[key] for key in ("task_params", "train_params", "net_params")},
        device, rule=rule, out_suffix=f"_{rule}",
        layer_index=1 if net_params["input_layer_add"] else 0,
        W=layer.W.data.detach().cpu().numpy(), n_interp=int(saved["n_interp"]),
        n_seeds=1, seed_base=int(saved["selected_seed"]), steps=ADAM_STEPS,
        cross_seed_probes=False, naive_seed_probes=True, traj_seed_probes=True,
        analyze_stability=False, rescue_lbfgs_steps=0,
        settle_ms=float(saved["settle_ms"]), plateau_window=PLATEAU_WINDOW)
    return load_pickle(path)


def compare(saved, new):
    """Print each synthesized-seed probe of the new solve against the saved one."""
    memory = flat(saved["results"]["longdelay"]["fixed_M"])
    radius = float(np.sqrt(np.mean(np.sum((memory - memory.mean(axis=0)) ** 2, axis=1))))
    print(f"   {'probe':24s} {'Adam steps':>18s} {'last Adam loss':>22s} {'start diff':>10s} "
          f"{'strict':>9s} {'shift: median':>13s} {'max':>6s} {'moved':>5s} "
          f"{'max strict':>10s} {'median step':>19s}")
    for name, entry in new["results"].items():
        if entry["stim_is_stimulus"]:
            continue
        old = saved["results"][name]
        shift = np.linalg.norm(flat(entry["fixed_M"]) - flat(old["fixed_M"]), axis=1) / radius
        was_strict = np.asarray(old["is_fixed"], dtype=bool)
        if int(np.sum(old["rescue_accepted"])):
            print(f"   NOTE {name}: the saved file holds {int(np.sum(old['rescue_accepted']))} "
                  f"rescued candidate(s); the new solve ran no rescue")
        print(f"   {name:24s} {len(entry['loss_hist']):8,d} /{len(old['loss_hist']):8,d} "
              f"{entry['loss_hist'][-1]:10.4e} /{old['loss_hist'][-1]:10.4e} "
              f"{np.abs(np.asarray(entry['init_M']) - np.asarray(old['init_M'])).max():10.1e} "
              f"{int(np.sum(entry['is_fixed'])):4d} /{int(was_strict.sum()):3d} "
              f"{np.median(shift):13.4f} {shift.max():6.3f} "
              f"{int(np.sum(shift > MOVED_RADII)):5d} "
              f"{(shift[was_strict].max() if was_strict.any() else float('nan')):10.4f} "
              f"{np.median(entry['rel_step_undamped']):9.3e} /"
              f"{np.median(old['rel_step_undamped']):9.3e}")
        for i in np.flatnonzero(was_strict | np.asarray(entry["is_fixed"], dtype=bool)):
            print(f"      candidate {i:2d}: step {entry['rel_step_undamped'][i]:.2e} "
                  f"(saved {old['rel_step_undamped'][i]:.2e}), {shift[i]:.4f} radii "
                  f"from its saved end state")


def main():
    device = fixed_point_device(allow_cpu=ALLOW_CPU)
    for case in CASES:
        run, rule = case.split(":")
        saved = load_pickle(RUN_DIR / run / f"fixed_points_grad_{run}_{rule}.pkl")
        print(f"\n================ {run}, {rule} ================")
        new = solve_again(run, rule, saved, device)
        print(f"\n-- {run}, {rule}: plateau window {new['plateau_window']} (tolerance "
              f"{new['plateau_rel_tol']:g}) against the saved full run; new / saved, "
              f"shifts in radii of the Memory ring")
        compare(saved, new)


if __name__ == "__main__":
    main()
