"""Where does a two-task MPN go when the Context input stays on after the
Context period? (study script of docs/two_task_rnn.md)

The Context and the Memory period of the two tasks have the same input
(fixation and rule cue), so they have the same fixed points. From the dense
solver's files of a run (twotasks/{run}/fixed_points_grad_{run}_{rule}.pkl)
this check takes the modulation of the exemplar trial at the end of its
Context period (the first recorded frame of the Stimulus period, recorded
before the first stimulus update) and the Context input, leaves the input on
for HOLD_MS and prints at a few times
  - the solver's convergence measure (leak-normalized relative step),
  - the distance of the state from the centre of the Memory fixed points, in
    all of M and within the plane of their two leading components,
  - its distance from the fixed point the solver's Context probe ended in,
in radii of the ring of Memory fixed points. Before the hold it prints the
candidate of the synthesized-seed Context probe with the smallest step: the
fixed point on the axis of the ring, where the solver found one.
Nothing is optimised or written. Run from the repository root:

    python -u two_task_rnn/mpn_context_hold.py [run ...] [--allow-cpu]
"""
import sys
from pathlib import Path

import numpy as np
import torch

# The sibling script also puts core/ on the path.
from mpn_settle_check import load_network, load_pickle, normalized_step
from compute_device import fixed_point_device, split_allow_cpu  # noqa: E402
from fixed_point import ModulationFixedPointNetwork  # noqa: E402

ARGS, ALLOW_CPU = split_allow_cpu(sys.argv[1:])   # --allow-cpu: run without a GPU
RUNS = ARGS or ["delaygofamily_seed21_reg1e3+hidden200"]
RUN_DIR = Path("twotasks")                 # runs and their analysis pickles (gitignored)
RULES = ("delaygo", "delayanti")
HOLD_MS = 100000
REPORT_MS = (0, 200, 400, 600, 1000, 2000, 4000, 6000, 8000, 10000, 15000, 20000, 30000,
             40000, 60000, 100000)


def flat(points):
    """(points, features) from modulation matrices of any shape."""
    points = np.asarray(points, dtype=float)
    return points.reshape(points.shape[0], -1)


def check_rule(net, results, dt, device):
    memory = flat(results["longdelay"]["fixed_M"])
    centre = memory.mean(axis=0)
    radius = float(np.sqrt(np.mean(np.sum((memory - centre) ** 2, axis=1))))
    plane = np.linalg.svd(memory - centre, full_matrices=False)[2][:2]

    def from_centre(state):
        """Distance of a flattened state from the ring centre, in all of M and
        within the ring plane, in ring radii."""
        offset = state - centre
        return np.linalg.norm(offset) / radius, np.linalg.norm(plane @ offset) / radius

    probe = results["longfixation_trajseed"]
    best = int(np.argmin(probe["rel_step_undamped"]))
    full, in_plane = from_centre(flat(probe["fixed_M"])[best])
    print(f"   synthesized-seed candidate with the smallest step: step "
          f"{probe['rel_step_undamped'][best]:.2e} (strict {bool(probe['is_fixed'][best])}), "
          f"undamped spectral radius {probe['spectral_radius_undamped'][best]:.2f}, "
          f"{full:.3f} radii from the centre, {in_plane:.3f} in the plane")

    context = results["longfixation"]
    stimulus = results["longstimulus"]
    settled = flat(context["fixed_M"]).mean(axis=0)
    # The exemplar trial: its row of the Context input, and its modulation when
    # the Stimulus period begins.
    row = int(np.flatnonzero(np.asarray(context["stim"]) == int(stimulus["traj_stim"]))[0])
    held = torch.as_tensor(np.asarray(context["const_input"])[row:row + 1],
                           dtype=torch.float, device=device)
    start = np.asarray(stimulus["traj_M"][0], dtype=np.float32).reshape(
        (1, *np.shape(context["fixed_M"])[1:]))
    fpn = ModulationFixedPointNetwork(net, start)
    fpn.to(device)
    states = torch.as_tensor(start, dtype=torch.float, device=device)
    print(f"   Context period of the template {np.diff(context['period'])[0] * dt:.0f} ms; "
          f"norm of M at its end {np.linalg.norm(start) / np.linalg.norm(memory, axis=1).mean():.3f} "
          f"of that of the Memory points")
    print(f"   {'time s':>7s} {'step':>9s} {'to centre':>10s} {'in plane':>9s} {'to Context point':>17s}")
    report = {int(round(ms / dt)): ms for ms in REPORT_MS}
    with torch.no_grad():
        for i in range(int(round(HOLD_MS / dt)) + 1):
            next_states = fpn._step_M(held, states)
            if i in report:
                state = flat(states.cpu().numpy())[0]
                full, in_plane = from_centre(state)
                print(f"   {report[i] / 1000:7.1f} {normalized_step(fpn, states, next_states)[0]:9.2e} "
                      f"{full:10.3f} {in_plane:9.3f} {np.linalg.norm(state - settled) / radius:17.3f}")
            states = next_states


def main():
    device = fixed_point_device(allow_cpu=ALLOW_CPU)
    for run in RUNS:
        folder = RUN_DIR / run
        net, checkpoint = load_network(folder, run, device)
        dt = float(checkpoint["task_params"]["dt"])
        print(f"\n================ {run} ================")
        print(f"Context input held for {HOLD_MS / 1000:.0f} s from the end of the Context period; "
              "distances in radii of the ring of Memory fixed points")
        for rule in RULES:
            path = folder / f"fixed_points_grad_{run}_{rule}.pkl"
            if not path.exists():
                print(f"-- {rule}: {path.name} not there")
                continue
            print(f"-- {rule}")
            check_rule(net, load_pickle(path)["results"], dt, device)


if __name__ == "__main__":
    main()
