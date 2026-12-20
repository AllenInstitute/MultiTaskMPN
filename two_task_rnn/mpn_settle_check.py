"""Does a two-task MPN reach a fixed point when a period's input is left on?
(study script of docs/two_task_rnn.md)

The dense solver of two_task/two_task_analysis.py starts its optimisation from
the modulation at the end of a trial period, 200 to 1600 ms long against a
modulation time constant of 4 s. This check takes those starting states and
their inputs from the solver's own files (`init_M` and `const_input` of each
period's probe in twotasks/{run}/fixed_points_grad_{run}_{rule}.pkl), leaves
the input on, and steps the network forward for HOLD_MS. Nothing is optimised.

Per rule and period it prints
  1. at a few times of the hold: how many of the 64 states meet the solver's
     criterion (leak-normalized relative step at most `rel_tol_undamped`) at
     that time and have met it by then, the median of that step, and the size
     of the ring of the 64 states relative to its size at the start (not in
     the Context period, where no stimulus has been shown and the 64 states
     are one state);
  2. four sets of states side by side: the start of the hold, the solver's
     candidates, the held states at the first step each meets the criterion
     (the others at the end of the hold), and the held states at the end of
     the hold. For each: how many meet the criterion, the ring size, the
     distance between the states of neighbouring stimulus angles (smallest,
     median, largest, in ring radii: 0.098 each on a circle of 64 evenly
     spaced states, near zero where neighbouring angles end in one state),
     the number of distinct states (neighbouring angles closer than
     SAME_STATE ring radii count as one), the answer read out, and at the 8
     trained directions the distance to the interpolation solver's fixed
     points, in radii of their ring (Context: relative to their norm). For
     the end of the hold, the runs of angles that share a state follow (with
     more than 16 runs, their sizes only);
  3. the stimulus modality (ring 1 or 2) of the solver's template and of the
     trials the interpolation solver started from: the distance of 2 compares
     like with like only where the two agree.

Nothing is written but the printout. Run from the repository root:

    python -u two_task_rnn/mpn_settle_check.py [run ...] [--allow-cpu]
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "two_task")
import _bootstrap  # noqa: E402,F401  -- puts core/ on the path
import evaluation_trials  # noqa: E402
import mpn  # noqa: E402
import stage_snapshots  # noqa: E402
from compute_device import fixed_point_device, split_allow_cpu  # noqa: E402
from fixed_point import ModulationFixedPointNetwork  # noqa: E402

ARGS, ALLOW_CPU = split_allow_cpu(sys.argv[1:])   # --allow-cpu: run without a GPU
RUNS = ARGS or ["delaygofamily_seed21_mpnw1e6a01+hidden200"]
RUN_DIR = Path("twotasks")                 # runs and their analysis pickles (gitignored)
RULES = ("delaygo", "delayanti")           # alpha = 1 and alpha = 0 of the interpolation solver
PERIODS = ("longfixation", "longstimulus", "longdelay", "longresponse")
# The settling cap of multiple_task/sibling_fixed_point_analysis.py, which holds a
# period's input in the same way on the multi-task networks.
HOLD_MS = 100000
REPORT_MS = (0, 400, 1000, 2000, 4000, 10000, 20000, 40000, 100000)
N_TRAINED = 8                              # stimulus directions of the training trials
SAME_STATE = 0.01                          # ring radii below which neighbouring angles share a state


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_network(folder, run, device):
    """The trained network of `run` and its checkpoint."""
    checkpoint = torch.load(folder / f"savednet_{run}.pt", map_location="cpu",
                            weights_only=False)
    net_class = {"mpn1": mpn.MultiPlasticNet,
                 "dmpn": mpn.DeepMultiPlasticNet}[checkpoint["net_params"]["net_type"]]
    net = net_class(checkpoint["net_params"], verbose=False)
    net.load_state_dict(checkpoint["state_dict"])
    net.to(device)
    net.eval()
    # The layer holds a modulation state only after a reset; the fixed-point module
    # saves and restores it around every step it takes.
    net.reset_state(B=1)
    return net, checkpoint


def ring_radius(points):
    """Root mean square distance of the points (array or tensor) from their mean."""
    points = torch.as_tensor(points, dtype=torch.float).flatten(1)
    return float((points - points.mean(dim=0)).square().sum(dim=1).mean().sqrt())


def normalized_step(fpn, states, next_states):
    """The solver's convergence measure, ||(F(M) - M) / (1 - lambda)|| / ||M||."""
    residual = ((next_states - states) / fpn.residual_leak.unsqueeze(0)).flatten(1)
    norm = torch.clamp(torch.linalg.vector_norm(states.flatten(1), dim=1), min=1e-12)
    return (torch.linalg.vector_norm(residual, dim=1) / norm).cpu().numpy()


def hold(fpn, seeds, held_input, n_steps, tolerance):
    """Step the network on `held_input` from `seeds` for `n_steps`.

    Returns the normalized step of every state at every step (n_steps + 1,
    points), the ring size at every step, the step at which each state first
    meets `tolerance` (-1: never), the states at that first step (the others
    at the last one), and the states at the last step."""
    device = fpn.states.device
    x = torch.as_tensor(held_input, dtype=torch.float, device=device)
    states = torch.as_tensor(seeds, dtype=torch.float, device=device)
    steps = np.empty((n_steps + 1, states.shape[0]))
    sizes = np.empty(n_steps + 1)
    first = np.full(states.shape[0], -1)
    taken = states.clone()
    with torch.no_grad():
        for i in range(n_steps + 1):
            next_states = fpn._step_M(x, states)
            steps[i] = normalized_step(fpn, states, next_states)
            sizes[i] = ring_radius(states)
            open_points = torch.as_tensor(first < 0, device=device)
            taken[open_points] = states[open_points]
            first[(first < 0) & (steps[i] <= tolerance)] = i
            if i < n_steps:
                states = next_states
    return steps, sizes, first, taken.cpu().numpy(), states.cpu().numpy()


def neighbour_spacing(states, angles):
    """Distance of every state to the state of the next stimulus angle around
    the ring, in ring radii, in the order of the angles."""
    points = np.asarray(states, dtype=float).reshape(len(angles), -1)[np.argsort(angles)]
    spacing = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    return spacing / ring_radius(points)


def shared_state_runs(spacing, angles):
    """Runs of neighbouring angles whose states lie within SAME_STATE of each
    other: (first angle of the run in degrees, number of angles), around the
    ring. One run of all angles if no two neighbours are further apart."""
    degrees = np.degrees(np.sort(angles))
    starts = [(i + 1) % len(spacing) for i in np.flatnonzero(spacing > SAME_STATE)]
    if not starts:
        return [(float(degrees[0]), len(spacing))]
    starts = sorted(starts)
    sizes = np.diff(starts + [starts[0] + len(spacing)])
    return [(float(degrees[start]), int(size)) for start, size in zip(starts, sizes)]


def hidden_and_output(fpn, states, held_input):
    """Hidden activity and output of the network with modulation `states`."""
    device = fpn.states.device
    layer = fpn.mp
    saved_M, saved_M_pre = layer.M, getattr(layer, "M_pre", None)
    with torch.no_grad():
        layer.M = torch.as_tensor(states, dtype=torch.float, device=device)
        output, activities, _ = fpn.net.forward(
            torch.as_tensor(held_input, dtype=torch.float, device=device), run_mode="minimal")
    layer.M = saved_M
    if saved_M_pre is not None:
        layer.M_pre = saved_M_pre
    return activities[-1].cpu().numpy(), output.cpu().numpy()


def stimulus_rings(inputs, reference, n_fixate):
    """Stimulus modalities (1 or 2) in which `inputs` differs from `reference`:
    the rings are (sin, cos) channel pairs after the `n_fixate` fixation
    channels. Half the stimulus amplitude counts, so input noise does not."""
    difference = np.abs(np.asarray(inputs) - np.asarray(reference))
    channels = np.flatnonzero(difference.reshape(-1, difference.shape[-1]).max(axis=0) > 0.5)
    return sorted({int((c - n_fixate) // 2 + 1) for c in channels if n_fixate <= c < n_fixate + 4})


def interpolation_trial_rings(test_set, rule_index, n_fixate):
    """Stimulus modalities of the trials the interpolation solver starts from in
    one test set: per trained direction the first trial of the rule, as
    two_task_analysis.input_interpolation picks it. The stimulus is what
    changes within such a trial in the ring channels."""
    labels = np.asarray(test_set["label_task_comb"])
    rings = set()
    for direction in range(N_TRAINED):
        trial = np.flatnonzero((labels[:, 0] == direction) & (labels[:, 1] == rule_index))[0]
        x = np.asarray(test_set["input"][trial])
        rings.update(stimulus_rings(x, np.broadcast_to(x[0], x.shape), n_fixate))
    return sorted(rings)


def check_probe(fpn, entry, reference, dt, ring):
    """Print the hold of one period's probe (`entry` of the solver's file).
    `reference` holds the interpolation solver's fixed points of the same rule
    and period at the trained directions, or is None. `ring` is False for the
    Context period, whose states do not depend on the stimulus."""
    tolerance = float(entry["rel_tol_undamped"])
    held_input = np.asarray(entry["const_input"])
    n_steps = int(round(HOLD_MS / dt))
    steps, sizes, first, taken, last = hold(
        fpn, entry["init_M"], held_input, n_steps, tolerance)
    n_points = steps.shape[1]

    print("   held ms | meet now | met by then | median step | ring size / start")
    for ms in REPORT_MS:
        i = int(round(ms / dt))
        print(f"   {ms:7d} | {int(np.sum(steps[i] <= tolerance)):5d}/{n_points} | "
              f"{int(np.sum((first >= 0) & (first <= i))):8d}/{n_points} | "
              f"{np.median(steps[i]):11.2e} | "
              + (f"{sizes[i] / max(sizes[0], 1e-12):.3f}" if ring else "-"))
    met = first >= 0
    if met.any():
        print(f"   time to the criterion: median {np.median(first[met]) * dt / 1000:.1f} s, "
              f"last {first[met].max() * dt / 1000:.1f} s ({int(met.sum())}/{n_points} states)")
    else:
        print(f"   no state meets the criterion within {HOLD_MS / 1000:.0f} s")

    # Rows of the trained directions among the solver's angles.
    angles = np.asarray(entry["stimulus_angle"], dtype=float)
    rows = [int(np.argmin(np.abs(np.angle(np.exp(1j * (angles - 2 * np.pi * k / N_TRAINED))))))
            for k in range(N_TRAINED)]
    answer_direction = np.stack([np.sin(angles), np.cos(angles)], axis=1)
    print("   states                  | meet | ring radius M | neighbour spacing | distinct | answer"
          " | to the interpolation fixed points: M, hidden ("
          + ("ring radii" if ring else "of their norm") + ")")
    runs = []
    for label, states, n_meeting in (
            ("start of the hold", np.asarray(entry["init_M"]), int(np.sum(steps[0] <= tolerance))),
            ("solver's candidates", np.asarray(entry["fixed_M"]),
             int(np.sum(np.asarray(entry["is_fixed"], dtype=bool)))),
            ("held, first passage", taken, int(met.sum())),
            ("held, end of the hold", last, int(np.sum(steps[-1] <= tolerance)))):
        hidden, output = hidden_and_output(fpn, states, held_input)
        # Outputs are (fixation, sin, cos): +1 is the stimulus direction, -1 the opposite.
        answer = float(np.mean(np.sum(output[:, 1:3] * answer_direction, axis=1)))
        spacing, distinct = "-", "-"
        if ring:
            distances = neighbour_spacing(states, angles)
            runs = shared_state_runs(distances, angles)
            spacing = (f"{distances.min():.3f} {np.median(distances):.3f} "
                       f"{distances.max():.3f}")
            distinct = f"{len(runs)}/{n_points}"
        line = (f"   {label:23s} | {n_meeting:2d}/{n_points} | {ring_radius(states):13.3f} | "
                f"{spacing:17s} | {distinct:>8s} | {answer:+6.2f} |")
        if reference is not None:
            for points, fixed in ((states, reference["fixed_M"]), (hidden, reference["fixed_hidden"])):
                fixed = np.asarray(fixed, dtype=float).reshape(N_TRAINED, -1)
                distance = np.linalg.norm(
                    np.asarray(points, dtype=float).reshape(n_points, -1)[rows] - fixed, axis=1)
                scale = ring_radius(fixed) if ring else np.linalg.norm(fixed.mean(axis=0))
                line += f" {distance.mean() / scale:6.3f}"
        print(line)
    # `runs` is now the one of the end of the hold, the last set of states.
    if ring and len(runs) <= 2 * N_TRAINED:
        print("   end of the hold, angles sharing a state (first angle in degrees: number of angles): "
              + "  ".join(f"{degree:.0f}: {size}" for degree, size in runs))
    elif ring and len(runs) < n_points:
        print("   end of the hold, angles sharing a state (numbers of angles, largest first): "
              + " ".join(str(size) for size in sorted((size for _, size in runs), reverse=True)))


def check_run(run, device):
    folder = RUN_DIR / run
    net, checkpoint = load_network(folder, run, device)
    dt = float(checkpoint["task_params"]["dt"])
    n_fixate = 2 if checkpoint["task_params"]["fixate_off"] else 1
    interp_path = folder / f"interp_fixed_points_{run}.pkl"
    interp = load_pickle(interp_path) if interp_path.exists() else None
    test_sets = evaluation_trials.two_task_test_sets(
        checkpoint["task_params"], checkpoint["train_params"],
        stage_snapshots.load_stages(stage_snapshots.stages_path(folder, run)))
    print(f"\n================ {run} ================")
    print(f"hold of {HOLD_MS / 1000:.0f} s, step {dt:.0f} ms")

    for rule_index, rule in enumerate(RULES):
        path = folder / f"fixed_points_grad_{run}_{rule}.pkl"
        if not path.exists():
            print(f"-- {rule}: {path.name} not there")
            continue
        results = load_pickle(path)["results"]
        fpn = ModulationFixedPointNetwork(net, results[PERIODS[0]]["init_M"])
        fpn.to(device)
        # alpha = 1 is the input of the first rule, alpha = 0 of the second.
        alphas = None if interp is None else np.asarray(interp["alphas"], dtype=float)
        for period in PERIODS:
            entry = results[period]
            start, stop = entry["period"]
            if entry.get("settle_steps", 0):
                print(f"\n-- {rule} {period}: NOTE the saved starting states were already "
                      f"held for {entry['settle_steps']} steps by the solve (settle_ms); "
                      f"the hold below continues from there")
            reference = None
            if interp is not None:
                i_alpha = int(np.argmax(alphas) if rule_index == 0 else np.argmin(alphas))
                found = interp["results"][period]
                reference = {key: found[key][i_alpha] for key in ("fixed_M", "fixed_hidden")}
                n_strict = int(np.sum(np.asarray(found["is_fixed"], dtype=bool)[i_alpha]))
            print(f"\n-- {rule} {period}: period of {(stop - start) * dt:.0f} ms in the template, "
                  f"criterion {float(entry['rel_tol_undamped']):g}"
                  + ("" if interp is None else
                     f"; interpolation solver {n_strict}/{N_TRAINED} strict"))
            check_probe(fpn, entry, reference, dt, ring=(period != "longfixation"))
            # The Memory input is the Stimulus input without the stimulus.
            template = stimulus_rings(results["longstimulus"]["const_input"],
                                      results["longdelay"]["const_input"], n_fixate)
            print(f"   stimulus modality: template {template}, interpolation trials "
                  f"{interpolation_trial_rings(test_sets[period], rule_index, n_fixate)}")


def main():
    device = fixed_point_device(allow_cpu=ALLOW_CPU)
    for run in RUNS:
        check_run(run, device)


if __name__ == "__main__":
    main()
