"""Hidden-state fixed points of a two-task RNN while the rule cue goes from one task
to the other (study script of docs/two_task_rnn.md): the RNN counterpart of the
task-interpolation pass of two_task/two_task_analysis.py.

At one stimulus direction the trials of the two rules differ in the rule cue only.
Their inputs are mixed as alpha * rules[0] + (1 - alpha) * rules[1] (alpha = 1 is
MemoryPro and alpha = 0 MemoryAnti, as in the MPN figures), the network is run on
the mixed trial, and for each period h* = F(h*; x) is solved under that period's
input from the state at the end of the period, with the solver, the settings and
the criterion of rnn_two_task_fixed_points.py.

Run rnn_two_task_fixed_points.py first: its MemoryAnti file gives the task seed of
the trial template and the Memory-period PCA plane of the figures.

    python -u two_task_rnn/rnn_two_task_interp_fixed_points.py NAME [FIG_TAG] [--allow-cpu]

Writes twotasks_rnn/interp_fixed_points_{NAME}.pkl, where
results[period]["fixed_hidden"] is (n_alpha, n_stim, hidden) as paper_plot's alpha
renderers read it, prints a table per period, and draws the two alpha figures with
those renderers.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "one_task")
import one_task_rnn_analysis as rnn_analysis  # noqa: E402
from compute_device import add_allow_cpu_argument, fixed_point_device  # noqa: E402
from fixed_point import find_hidden_fixed_points  # noqa: E402
from grad_fixed_points import build_dense_stimulus_template  # noqa: E402

RUN_DIR = Path("twotasks_rnn")
N_STIM = 8          # stimulus directions, 45 degrees apart
N_ALPHA = 10        # intervals of the sweep: alpha = 0, 0.1, ..., 1
# Both as in rnn_two_task_fixed_points.py: the solver's criterion
# |F(h) - h| / |h| <= REL_TOL, and the tolerance on q = 0.5 |F(h) - h|^2 of the
# fixed points stored with Driscoll et al. 2024.
REL_TOL = 0.05
PAPER_TOL_Q = 1e-6
# The rule whose fixed-point file gives the task seed and the PCA plane
# (paper_plot._TWOTASK_FP_BASIS_RULE).
REFERENCE_RULE = "delayanti"
# The defaults of one_task_rnn_analysis.solve_hidden_fixed_points.
SOLVER = dict(steps=20000, learningRate=1e-3, loss_tol=1e-8, lbfgs_steps=2000)


def load_network(name, device):
    """The saved RNN and its settings, with the input noise of the task switched off."""
    with open(RUN_DIR / f"param_{name}_param.json") as f:
        cfg = json.load(f)
    cfg["task_params"]["sigma_x"] = 0.0
    checkpoint = torch.load(RUN_DIR / f"savednet_{name}.pt", map_location="cpu",
                            weights_only=False)
    net = rnn_analysis._rebuild_rnn(checkpoint["net_params"])
    net.load_state_dict(checkpoint["state_dict"])
    net.to(device)
    net.eval()
    return net, cfg


def rule_templates(cfg, task_seed, device):
    """The trial of each rule at the N_STIM directions, from one task seed.

    The sweep mixes the two, so they must share their timing and differ in the two
    rule-cue channels only; anything else stops the script."""
    first, second = (build_dense_stimulus_template(cfg, rule, task_seed, N_STIM, device=device)
                     for rule in cfg["task_params"]["rules"])
    differing = np.flatnonzero(np.abs(first["batch"] - second["batch"]).max(axis=(0, 1)) > 0)
    if first["period_win"] != second["period_win"] or differing.size != 2:
        sys.exit(f"the two rules' trials of task seed {task_seed} differ in more than the "
                 f"rule cue (input channels {differing.tolist()}, periods "
                 f"{first['period_win']} and {second['period_win']})")
    print(f"rule-cue channels {differing.tolist()}, periods {first['period_win']}")
    return first, second


def recorded_hidden(net, batch, device):
    """Hidden states of the network on `batch`, (trial, time, unit)."""
    x = torch.as_tensor(batch, dtype=torch.float, device=device)
    with torch.no_grad():
        # The tracked states, not the second return value: see _solve_one_seed.
        _, _, tracked = net.iterate_sequence_batch(
            x, run_mode="track_states", save_to_cpu=True, detach_saved=True)
    return np.asarray(tracked["hidden"])


def readout(net, hidden, device):
    """Output of the network at the hidden states `hidden`."""
    with torch.no_grad():
        h = torch.as_tensor(hidden, dtype=torch.float, device=device)
        out = h @ net.W_output.T.to(device)
        if getattr(net, "b_output_active", False):
            out = out + net.b_output.unsqueeze(0).to(device)
    return np.asarray(out.cpu())


def solve(net, cfg, device, task_seed):
    """Fixed points of every period at every alpha, in the layout of the MPN's
    interp_fixed_points pickle."""
    first, second = rule_templates(cfg, task_seed, device)
    periods = first["period_win"]
    alphas = np.linspace(0.0, 1.0, N_ALPHA + 1)
    _, leak = rnn_analysis._leak_factor(net, cfg["net_params"])

    per_alpha = {period: [] for period in periods}
    for alpha in alphas:
        batch = alpha * first["batch"] + (1.0 - alpha) * second["batch"]
        hidden = recorded_hidden(net, batch, device)
        for period, (start, stop) in periods.items():
            seeds = hidden[:, stop - 1, :]
            held_input = batch[:, (start + stop) // 2, :]
            print(f"\n== {period}, alpha {alpha:.1f}", flush=True)
            fixed, _, speeds = find_hidden_fixed_points(
                net, seeds, held_input, printPeriod=SOLVER["steps"], device=device, **SOLVER)
            speeds = np.asarray(speeds, dtype=float)       # q = 0.5 |F(h) - h|^2
            rel_step = np.sqrt(2.0 * speeds) / np.maximum(np.linalg.norm(fixed, axis=1), 1e-12)
            per_alpha[period].append({
                "fixed_hidden": fixed.astype(np.float32),
                "init_h": seeds.astype(np.float32),
                "hidden_out": readout(net, fixed, device).astype(np.float32),
                "const_input": held_input.astype(np.float32),
                "final_speeds": speeds,
                "rel_step": rel_step,
                # The residual relative to the map without the leak, as in the dense files.
                "rel_step_undamped": rel_step / leak,
                "is_fixed": rel_step <= REL_TOL,
            })

    results = {}
    for period, (start, stop) in periods.items():
        results[period] = {key: np.stack([entry[key] for entry in per_alpha[period]])
                           for key in per_alpha[period][0]}
        results[period].update(period_title=rnn_analysis.PERIODS[period][1],
                               period=(int(start), int(stop)), rel_tol=REL_TOL)
    return {"alphas": alphas, "n_stim": N_STIM, "angles": first["angles"],
            "rules": list(cfg["task_params"]["rules"]), "task_seed": int(task_seed),
            "rel_tol": REL_TOL, "results": results}


def centred(points):
    """The candidates of one alpha in the order of their direction, minus their mean."""
    points = np.asarray(points, dtype=float)
    return points - points.mean(axis=0)


def mean_cosine(a, b):
    """Mean over the directions of the cosine between the rows of `a` and `b`."""
    return float(np.mean(np.sum(a * b, axis=1)
                         / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))


def summarize(data):
    """Print, per period and alpha: the candidates meeting the criterion and the
    paper's tolerance, the size of the ring of the directions, its cosine to the
    ring at alpha = 0 (each centred on its own mean, same direction paired), and
    the answer read out at the candidates (+1 the answer of rules[0], -1 the
    opposite direction)."""
    angles = np.asarray(data["angles"], dtype=float)
    # Outputs are (fixation, sin, cos); the answer of MemoryPro is the stimulus direction.
    answer = np.stack([np.sin(angles), np.cos(angles)], axis=1)
    n_stim = len(angles)
    for period, entry in data["results"].items():
        print(f"\n{period}: alpha | fixed | at q <= {PAPER_TOL_Q:g} | q median, max | "
              f"ring radius | cosine to alpha 0 | output along the {data['rules'][0]} answer")
        start = centred(entry["fixed_hidden"][0])
        for i, alpha in enumerate(data["alphas"]):
            ring = centred(entry["fixed_hidden"][i])
            speeds = np.asarray(entry["final_speeds"][i], dtype=float)
            radius = np.sqrt(np.mean(np.sum(ring ** 2, axis=1)))
            along = np.mean(np.sum(np.asarray(entry["hidden_out"][i])[:, 1:3] * answer, axis=1))
            print(f"  {alpha:.1f} | {int(np.sum(entry['is_fixed'][i]))}/{n_stim} | "
                  f"{int(np.sum(speeds <= PAPER_TOL_Q))}/{n_stim} | "
                  f"{np.median(speeds):.1e}, {speeds.max():.1e} | {radius:.3f} | "
                  f"{mean_cosine(ring, start):+.2f} | {along:+.2f}")


def draw(data, name, fig_tag):
    """The two alpha figures of paper_plot, in the Memory-period plane of the
    reference rule's fixed points."""
    sys.path[:0] = [".", "figures"]  # paper_plot imports core.* from the repository root
    import paper_plot

    reference = paper_plot._load_pkl_or_skip(
        RUN_DIR / f"fixed_points_hidden_{name}_{REFERENCE_RULE}.pkl")
    basis = paper_plot._load_period_grad_fp_basis(reference, "fixed_hidden", period="longdelay")
    seed_tag = name.split("_")[1]
    for view, render in (("2d", paper_plot._render_interp_alpha_fp_2d),
                         ("3d", paper_plot._render_interp_alpha_fp_3d)):
        render(data, "fixed_hidden",
               RUN_DIR / f"twotask_rnn_interp_alpha_fixed_points_{view}{fig_tag}_{seed_tag}_hidden.png",
               basis)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("name", help="run in twotasks_rnn/, e.g. "
                                     "delaygofamily_seed0_rnndriscoll+hidden256")
    parser.add_argument("fig_tag", nargs="?", default="",
                        help="keeps one variant's figures apart, e.g. _driscoll")
    add_allow_cpu_argument(parser)
    args = parser.parse_args()

    out_pkl = RUN_DIR / f"interp_fixed_points_{args.name}.pkl"
    if out_pkl.exists():
        print(f"== already solved: {out_pkl}")
        with open(out_pkl, "rb") as f:
            data = pickle.load(f)
    else:
        reference = RUN_DIR / f"fixed_points_hidden_{args.name}_{REFERENCE_RULE}.pkl"
        if not reference.exists():
            sys.exit(f"{reference} not found; run rnn_two_task_fixed_points.py first.")
        with open(reference, "rb") as f:
            task_seed = int(pickle.load(f)["selected_seed"])
        device = fixed_point_device(allow_cpu=args.allow_cpu)
        net, cfg = load_network(args.name, device)
        print(f"Loaded {type(net).__name__} on {device}; alpha {float(net.alpha):.2f}; "
              f"task seed {task_seed}")
        data = solve(net, cfg, device, task_seed)
        data["aname"] = args.name
        with open(out_pkl, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved {out_pkl}", flush=True)
    summarize(data)
    draw(data, args.name, args.fig_tag)


if __name__ == "__main__":
    main()
