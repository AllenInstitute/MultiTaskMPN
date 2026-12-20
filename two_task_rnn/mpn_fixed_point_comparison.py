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
After the runs a summary follows: one line per run with the cosine between
the two tasks' rings in the Stimulus and Memory periods, and for the runs of
one setting (names that differ in the seed only) the lowest, median and
highest value. A rule or pickle that is not there yet is named and left out.
Nothing is written. Run from the repository root:

    python -u two_task_rnn/mpn_fixed_point_comparison.py [run ...]
"""
import pickle
import re
import sys
from pathlib import Path

import numpy as np

# Default: the standard network of seed 21 and the network of the same seed
# trained under the two penalties of the paper-setting RNN.
DEFAULT_RUNS = ["delaygofamily_seed21_reg1e3+hidden200",
                "delaygofamily_seed21_mpnw1e6a01+hidden200"]
RUN_DIR = Path("twotasks")                       # runs and their analysis pickles (gitignored)
RULES = ("delaygo", "delayanti")
PERIODS = ("longfixation", "longstimulus", "longdelay", "longresponse")
REPRESENTATIONS = (("hidden", "fixed_hidden"), ("W.M", "fixed_WM"), ("M", "fixed_M"))
PAIR_HEAD = (f"{'radius Pro':>11s}{'Pro/Anti':>10s}{'cos same':>10s}{'cos opp':>9s}"
             f"{'offset/radius':>15s}{'top-2 Pro':>11s}{'top-2 Anti':>12s}")
SAME_POINT = 0.01      # ring radii below which neighbouring angles share a point (mpn_settle_check.py)
# Columns of the summary over the runs: header, solver, pickle key, period and
# the value of pair_values. "I" is the interpolation solver (the two tasks on
# the same 8 trials), "D" the dense solver (64 angles, one template per rule).
SUMMARY_COLUMNS = (
    ("I hid Stim", "interpolation", "fixed_hidden", "longstimulus", "cos_same"),
    ("I hid Mem", "interpolation", "fixed_hidden", "longdelay", "cos_same"),
    ("I W.M Stim", "interpolation", "fixed_WM", "longstimulus", "cos_same"),
    ("I W.M Mem", "interpolation", "fixed_WM", "longdelay", "cos_same"),
    ("I M Stim", "interpolation", "fixed_M", "longstimulus", "cos_same"),
    ("I M Mem", "interpolation", "fixed_M", "longdelay", "cos_same"),
    ("I offs Mem", "interpolation", "fixed_hidden", "longdelay", "offset"),
    ("D hid Stim", "dense", "fixed_hidden", "longstimulus", "cos_same"),
    ("D hid Mem", "dense", "fixed_hidden", "longdelay", "cos_same"),
)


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


def pair_values(pro, anti):
    """The two tasks' rings, rows in the same stimulus order, each centred on
    its own mean: 'cos_same' pairs the same stimulus, 'cos_opp' the opposite
    one, 'offset' is the distance of the two centres in mean ring radii.
    None where there is no ring (Context: every stimulus gives one point)."""
    pro_c, anti_c = pro - pro.mean(axis=0), anti - anti.mean(axis=0)
    radius = [ring_radius(pro), ring_radius(anti)]
    if min(radius) < 1e-3 * np.linalg.norm(pro.mean(axis=0)):
        return None
    opposite = np.roll(anti_c, -pro.shape[0] // 2, axis=0)
    offset = np.linalg.norm(pro.mean(axis=0) - anti.mean(axis=0)) / np.mean(radius)
    return {"radius_pro": radius[0], "radius_ratio": radius[0] / radius[1],
            "cos_same": mean_cosine(pro_c, anti_c), "cos_opp": mean_cosine(pro_c, opposite),
            "offset": float(offset), "top2_pro": top2(pro_c), "top2_anti": top2(anti_c)}


def pair_line(pro, anti):
    """The values of pair_values as one line of the tables headed PAIR_HEAD."""
    v = pair_values(pro, anti)
    if v is None:
        return f"{ring_radius(pro):11.3f}   (no ring: every stimulus gives the same point)"
    return (f"{v['radius_pro']:11.3f}{v['radius_ratio']:10.2f}{v['cos_same']:10.2f}"
            f"{v['cos_opp']:9.2f}{v['offset']:15.2f}{v['top2_pro']:11.2f}{v['top2_anti']:12.2f}")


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


def dense_rings(dense, key, probe):
    """The two rules' dense fixed points of one period, rows in stimulus order."""
    rings = []
    for rule in RULES:
        e = dense[rule]["results"][probe]
        rings.append(flat(e[key])[np.argsort(np.asarray(e["stim"], dtype=int))])
    return rings


def dense_pairs(dense):
    print("DENSE SOLVER, the two tasks at the same stimulus (64 angles)")
    print(f"{'rep':8s}{'period':14s}" + PAIR_HEAD)
    for rep, key in REPRESENTATIONS:
        for probe in PERIODS[1:]:
            print(f"{rep:8s}{probe:14s}" + pair_line(*dense_rings(dense, key, probe)))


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


def stimulus_channels(results):
    """Input channels that carry the stimulus in a dense solve: those in which
    the held Stimulus input differs from the held Memory input by more than
    half the stimulus amplitude (as stimulus_rings of mpn_settle_check.py)."""
    difference = np.abs(np.asarray(results["longstimulus"]["const_input"], float)
                        - np.asarray(results["longdelay"]["const_input"], float))
    changed = difference.reshape(-1, difference.shape[-1]).max(axis=0) > 0.5
    return tuple(int(channel) for channel in np.flatnonzero(changed))


def summary_row(dense, interp, i_pro, i_anti):
    """The values of SUMMARY_COLUMNS for one run, and whether the dense
    solver's templates of the two rules show the stimulus in the same input
    channels: only then does it compare the two tasks on one input."""
    values = []
    for _, solver, key, probe, name in SUMMARY_COLUMNS:
        if solver == "dense":
            rings = dense_rings(dense, key, probe)
        else:
            found = interp["results"][probe][key]
            rings = flat(found[i_pro]), flat(found[i_anti])
        pair = pair_values(*rings)
        values.append(np.nan if pair is None else pair[name])
    channels = [stimulus_channels(dense[rule]["results"]) for rule in RULES]
    return np.array(values), channels[0] == channels[1]


def setting_name(run):
    """The run name without its seed: the runs of one setting share it."""
    return re.sub(r"seed\d+", "seed*", run)


def print_summary(rows):
    """One line per run of `rows` ({run: summary_row}), then for each setting
    with two or more runs the lowest, median and highest value of a column.
    The dense columns of a setting leave out the runs whose two templates
    show the stimulus in different channels."""
    if not rows:
        return
    width = max(len(run) for run in rows) + 2
    is_dense = np.array([solver == "dense" for _, solver, *_ in SUMMARY_COLUMNS])

    def line(label, values):
        return f"{label:{width}s}" + "".join(f"{value:12.2f}" for value in values)

    print("\n================ SUMMARY ================")
    print("The two tasks' rings at the same stimulus: cosine (offs: distance of the two ring "
          "centres in ring radii). I: interpolation solver, D: dense solver")
    print(f"{'':{width}s}" + "".join(f"{header:>12s}" for header, *_ in SUMMARY_COLUMNS)
          + "  dense templates")
    for run, (values, same_channels) in rows.items():
        print(line(run, values)
              + ("  same channels" if same_channels else "  different channels"))
    settings = {}
    for run in rows:
        settings.setdefault(setting_name(run), []).append(run)
    for setting, runs in settings.items():
        if len(runs) < 2:
            continue
        values = np.array([rows[run][0] for run in runs])
        same_channels = np.array([rows[run][1] for run in runs])
        values[np.ix_(~same_channels, is_dense)] = np.nan
        print(f"{setting}: {len(runs)} runs, D columns over the {int(same_channels.sum())} "
              "with templates in the same channels")
        for label, reduce in (("   lowest", np.nanmin), ("   median", np.nanmedian),
                              ("   highest", np.nanmax)):
            print(line(label, reduce(values, axis=0)))


def main(runs):
    rows = {}
    for run in runs:
        folder = RUN_DIR / run
        dense = {rule: load(folder / f"fixed_points_grad_{run}_{rule}.pkl") for rule in RULES}
        interp = load(folder / f"interp_fixed_points_{run}.pkl")
        print(f"\n================ {run} ================")
        dense_probes(dense)
        both_rules = all(dense[rule] is not None for rule in RULES)
        if both_rules:
            dense_pairs(dense)
            dense_distinct(dense)
        if interp is None:
            print("INTERPOLATION SOLVER: pickle not there yet")
            continue
        alphas = np.asarray(interp["alphas"], float)
        i_pro, i_anti = int(np.argmax(alphas)), int(np.argmin(alphas))
        interpolation(interp, i_pro, i_anti)
        dense_against_interpolation(dense, interp, i_pro, i_anti)
        if both_rules:
            rows[run] = summary_row(dense, interp, i_pro, i_anti)
    print_summary(rows)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_RUNS)
