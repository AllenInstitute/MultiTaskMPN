"""Fixed points of two-task MPN runs, side by side (study script of
docs/two_task_rnn.md).

Reads what two_task/two_task_analysis.py saved in twotasks/{run}/ and prints,
for each run:
  1. the dense solver (64 stimulus angles per rule and probe): strict and
     approximate fixed points, residual, ring spread, undamped spectral radius;
  2. the interpolation solver (the 8 trained directions, seeded at the end of
     the long-period trials; alpha 1 is the MemoryPro input, alpha 0 the
     MemoryAnti input): strict fixed points per alpha;
  3. for both solvers, the two tasks' rings at the same stimulus in the hidden
     activity, W.M and M: radius, cosine, centre offset, top-two-PC share;
  4. the distance between the two solvers' points at the 8 trained directions;
  5. how many distinct points the dense solver's 64 angles end in per period,
     and how far the Context point lies from the nearest Memory point.
A rule or pickle that is not there yet is named and left out. Nothing is
written. Run from the repository root:

    python -u two_task_rnn/mpn_fixed_point_comparison.py [run ...]
"""
import pickle
import sys
from pathlib import Path

import numpy as np

# Default: the standard network of seed 21 and the network of the same seed
# trained under the two penalties of the paper-setting RNN.
RUNS = sys.argv[1:] or ["delaygofamily_seed21_reg1e3+hidden200",
                        "delaygofamily_seed21_mpnw1e6a01+hidden200"]
RUN_DIR = Path("twotasks")                       # runs and their analysis pickles (gitignored)
RULES = ("delaygo", "delayanti")
PERIODS = ("longfixation", "longstimulus", "longdelay", "longresponse")
REPRESENTATIONS = (("hidden", "fixed_hidden"), ("W.M", "fixed_WM"), ("M", "fixed_M"))
PAIR_HEAD = (f"{'radius Pro':>11s}{'Pro/Anti':>10s}{'cos same':>10s}{'cos opp':>9s}"
             f"{'offset/radius':>15s}{'top-2 Pro':>11s}{'top-2 Anti':>12s}")
SAME_POINT = 0.01      # ring radii below which neighbouring angles share a point (mpn_settle_check.py)


def load(path):
    """The pickle at `path`, or None if it is not there."""
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def flat(points):
    """(points, features) from fixed points of any shape."""
    points = np.asarray(points, dtype=float)
    return points.reshape(points.shape[0], -1)


def ring_radius(points):
    """Root mean square distance of the points from their mean."""
    return float(np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1))))


def mean_cosine(a, b):
    return float(np.mean(np.sum(a * b, axis=1)
                         / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))


def top2(points):
    """Share of the variance of centred points on their top two PCs."""
    s = np.linalg.svd(points, compute_uv=False) ** 2
    return float(s[:2].sum() / s.sum()) if s.sum() > 0 else float("nan")


def pair_line(pro, anti):
    """The two tasks' rings, rows in the same stimulus order, each centred on
    its own mean: 'cos same' pairs the same stimulus, 'cos opp' the opposite
    one, the offset is the distance of the two centres."""
    pro_c, anti_c = pro - pro.mean(axis=0), anti - anti.mean(axis=0)
    radius = [ring_radius(pro), ring_radius(anti)]
    if min(radius) < 1e-3 * np.linalg.norm(pro.mean(axis=0)):   # a point (Context)
        return f"{radius[0]:11.3f}   (no ring: every stimulus gives the same point)"
    opposite = np.roll(anti_c, -pro.shape[0] // 2, axis=0)
    offset = np.linalg.norm(pro.mean(axis=0) - anti.mean(axis=0)) / np.mean(radius)
    return (f"{radius[0]:11.3f}{radius[0] / radius[1]:10.2f}{mean_cosine(pro_c, anti_c):10.2f}"
            f"{mean_cosine(pro_c, opposite):9.2f}{offset:15.2f}{top2(pro_c):11.2f}"
            f"{top2(anti_c):12.2f}")


def dense_probes(dense):
    print("DENSE SOLVER (64 angles per probe): strict / approximate fixed points, normalized "
          "step, ring spread, median undamped spectral radius, last Adam loss")
    for rule in RULES:
        d = dense[rule]
        if d is None:
            print(f"-- {rule}: pickle not there yet")
            continue
        print(f"-- {rule}: template {d['selected_seed']} of {d['n_seeds']}, "
              f"score {d['selection_score']:.3f}, input held for "
              f"{d.get('settle_ms', 0.0):g} ms before the period-seeded solves")
        for name, e in d["results"].items():
            step = np.asarray(e["rel_step_undamped"], float)
            radius = np.asarray(e.get("spectral_radius_undamped", np.nan), float)
            # No Adam step is taken from states that already meet the criterion.
            loss = np.asarray(e["loss_hist"], float)
            last_loss = f"{loss[-1]:.2e}" if loss.size else "no Adam"
            print(f"   {name:24s} strict {int(np.asarray(e['is_fixed'], bool).sum()):2d}  "
                  f"approx {int((step <= d['approx_rel_tol_undamped']).sum()):2d}  "
                  f"step median {np.median(step):.2e} min {step.min():.2e}  "
                  f"spread {e['across_angle_spread']:.3f}  radius {np.nanmedian(radius):.3f}  "
                  f"loss {last_loss}")


def dense_pairs(dense):
    print("DENSE SOLVER, the two tasks at the same stimulus (64 angles)")
    print(f"{'rep':8s}{'period':14s}" + PAIR_HEAD)
    for rep, key in REPRESENTATIONS:
        for probe in PERIODS[1:]:
            rings = []
            for rule in RULES:
                e = dense[rule]["results"][probe]
                rings.append(flat(e[key])[np.argsort(np.asarray(e["stim"], dtype=int))])
            print(f"{rep:8s}{probe:14s}" + pair_line(*rings))


def distinct_points(points, angles):
    """How many distinct points the stimulus angles end in: neighbours around
    the ring closer than SAME_POINT ring radii count as one."""
    points = points[np.argsort(angles)]
    spacing = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1) / ring_radius(points)
    return max(int(np.sum(spacing > SAME_POINT)), 1)


def dense_distinct(dense):
    print(f"DENSE SOLVER, distinct points of the 64 angles in M (neighbours within {SAME_POINT} "
          "ring radii count as one), and the Context point's distance to the nearest Memory "
          "point in Memory ring radii")
    for rule in RULES:
        results = dense[rule]["results"]
        line = f"   {rule:10s}"
        for probe in PERIODS[1:]:
            e = results[probe]
            count = distinct_points(flat(e["fixed_M"]), np.asarray(e["stimulus_angle"], float))
            line += f"{probe} {count:2d}  "
        line += "Context to Memory:"
        for rep, key in (("M", "fixed_M"), ("hidden", "fixed_hidden")):
            memory = flat(results["longdelay"][key])
            context = flat(results["longfixation"][key]).mean(axis=0)
            nearest = np.linalg.norm(memory - context, axis=1).min()
            line += f" {rep} {nearest / ring_radius(memory):.3f}"
        print(line)


def interpolation(interp, i_pro, i_anti):
    print("INTERPOLATION SOLVER (8 trained directions): strict fixed points of 8 and median "
          "normalized step, per alpha from 0 (Anti input) to 1 (Pro input)")
    for probe in PERIODS:
        r = interp["results"][probe]
        step = np.median(np.asarray(r["rel_step_undamped"], float), axis=1)
        print(f"   {probe:14s} strict {np.asarray(r['is_fixed'], bool).sum(axis=1).tolist()}  "
              "step " + " ".join(f"{v:.1e}" for v in step))
    print("INTERPOLATION SOLVER, the two tasks at the same stimulus (alpha 1 against alpha 0)")
    print(f"{'rep':8s}{'period':14s}" + PAIR_HEAD)
    for rep, key in REPRESENTATIONS:
        for probe in PERIODS:
            r = interp["results"][probe]
            print(f"{rep:8s}{probe:14s}" + pair_line(flat(r[key][i_pro]), flat(r[key][i_anti])))
    print("INTERPOLATION SOLVER, cosine read-out at the 8 points: Pro input | Anti input")
    for probe in PERIODS:
        out = np.asarray(interp["results"][probe]["fixed_out_cos"], float)
        print(f"   {probe:14s} " + " | ".join(
            " ".join(f"{v:+.2f}" for v in out[i]) for i in (i_pro, i_anti)))


def dense_against_interpolation(dense, interp, i_pro, i_anti):
    print("DENSE AGAINST INTERPOLATION at the 8 trained directions: mean distance of the dense "
          "points of the same rule ('own') and of the other rule, in ring radii of the "
          "interpolation points")
    for rule, other_rule, i_alpha in (("delaygo", "delayanti", i_pro),
                                      ("delayanti", "delaygo", i_anti)):
        if dense[rule] is None:
            continue
        for probe in PERIODS[1:]:
            e = dense[rule]["results"][probe]
            angles = np.asarray(e["stimulus_angle"], float)
            rows = [int(np.argmin(np.abs(np.angle(np.exp(1j * (angles - 2 * np.pi * k / 8))))))
                    for k in range(8)]
            line = f"   {rule:10s}{probe:14s}"
            for rep, key in (("M", "fixed_M"), ("hidden", "fixed_hidden")):
                reference = flat(interp["results"][probe][key][i_alpha])
                radius = ring_radius(reference)
                own = np.linalg.norm(flat(e[key])[rows] - reference, axis=1).mean() / radius
                line += f"  {rep}: own {own:6.3f}"
                if dense[other_rule] is not None:
                    other = flat(dense[other_rule]["results"][probe][key])[rows]
                    line += f" other {np.linalg.norm(other - reference, axis=1).mean() / radius:6.3f}"
            print(line)


for run in RUNS:
    folder = RUN_DIR / run
    dense = {rule: load(folder / f"fixed_points_grad_{run}_{rule}.pkl") for rule in RULES}
    interp = load(folder / f"interp_fixed_points_{run}.pkl")
    print(f"\n================ {run} ================")
    dense_probes(dense)
    if all(dense[rule] is not None for rule in RULES):
        dense_pairs(dense)
        dense_distinct(dense)
    if interp is None:
        print("INTERPOLATION SOLVER: pickle not there yet")
        continue
    alphas = np.asarray(interp["alphas"], float)
    i_pro, i_anti = int(np.argmax(alphas)), int(np.argmin(alphas))
    interpolation(interp, i_pro, i_anti)
    dense_against_interpolation(dense, interp, i_pro, i_anti)
