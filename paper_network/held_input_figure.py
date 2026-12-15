"""Figure of the held Response input of a published two-task network.

One row per task. Left: the Response period in the plane of the trial ring,
with the fixed points stored with the paper and the exact fixed points of a
Newton search. Middle: where the trial states are when the Response input
stays on for 20 s, 100 s and 1000 s. Right: ring size, output amplitude and
the number of distinct states over time.

usage:
    python -I paper_network/held_input_figure.py MODEL_DIR --out OUT_DIR
"""
import argparse
import colorsys
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from held_input_check import (CONVERGED, RULE_LABEL, RULES, SAME_POINT, STORED_FIXED_POINTS,  # noqa: E402
                              amplitude, eigenvalue_moduli, find_fixed_point, merge_points, ring_size)
from paper_network import PaperNetwork, test_trials  # noqa: E402

HOLD_MARKS_MS = (20000, 100000, 1000000)                   # held states drawn in the middle column
MARK_STYLE = {20000: ('o', 26), 100000: ('s', 30), 1000000: ('*', 260)}
STORED_FILE = {'delayanti': 'delayanti_delaygo_go1_go1_x180.0_x180.0_step_0.npz',     # pure MemoryAnti input
               'delaygo': 'delayanti_delaygo_go1_go1_x180.0_x180.0_step_19.npz'}      # 95 % MemoryPro input
STORED_NOTE = {'delayanti': 'stored with the paper', 'delaygo': 'stored with the paper\n(95 % MemoryPro input)'}
SEARCH_SHRINK = (0.0, 0.1, 0.25, 0.5)                      # ring states moved toward the mean, as search starts
N_TIMES = 70                                               # log-spaced times of the right column
OUT_OF_PLANE_NOTE = 0.5                                    # label exact fixed points this far (ring sizes) off the plane


def stim_color(k, n):
    """Stimulus direction k of n on a red-to-purple rainbow."""
    return colorsys.hsv_to_rgb(0.83 * k / max(n - 1, 1), 0.85, 0.9)


def held_over_time(net, h0, x_hold, reference, times_ms, marks_ms):
    """Ring size, amplitude and distinct states at `times_ms`, and the states at `marks_ms`."""
    wanted = sorted({int(round(ms / net.dt)) for ms in list(times_ms) + list(marks_ms)})
    h, k, rows, kept = h0.copy(), 0, [], {}
    for step in wanted:
        for _ in range(step - k):
            h = net.step(h, x_hold)
        k = step
        rows.append((step * net.dt, ring_size(h) / reference, amplitude(net, h).mean(),
                     len(merge_points(h, SAME_POINT * reference))))
        kept[step] = h.copy()
    return np.array(rows), {ms: kept[int(round(ms / net.dt))] for ms in marks_ms}


def exact_fixed_points(net, ring, final_states, x_hold):
    """Distinct exact fixed points near the ring: [(state, number of eigenvalues above 1)]."""
    size, centre = ring_size(ring), ring.mean(axis=0)
    starts = [ring, final_states[::8]] + [centre + shrink * (ring[::8] - centre) for shrink in SEARCH_SHRINK]
    found = []
    for h0 in np.concatenate(starts):
        h_star, residual = find_fixed_point(net, h0, x_hold)
        if residual < CONVERGED:
            found.append(h_star)
    merged = merge_points(found, SAME_POINT * size)
    return [(h_star, int((eigenvalue_moduli(net, h_star, x_hold) > 1.0).sum())) for h_star, _ in merged]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='folder of the figure')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    net = PaperNetwork(args.model_dir)
    times_ms = np.geomspace(100, max(HOLD_MARKS_MS), N_TIMES)
    fig, axes = plt.subplots(len(RULES), 3, figsize=(15.5, 9.6), gridspec_kw={'width_ratios': [1, 1, 1.15]})
    for row, rule in enumerate(RULES):
        x, _, epochs = test_trials(rule, net.hp)
        states = net.run(x)
        go, end = epochs['go1'], epochs['end']
        x_hold = x[0, go]
        ring = states[:, end - 1]
        size, centre = ring_size(ring), ring.mean(axis=0)
        # plane of the trial ring at the end of the Response period
        plane = np.linalg.svd(ring - centre, full_matrices=False)[2][:2]

        def project(points):
            return (np.atleast_2d(points) - centre) @ plane.T

        curves, marks = held_over_time(net, states[:, go - 1], x_hold, size, times_ms, HOLD_MARKS_MS)
        fixed_points = exact_fixed_points(net, ring, marks[max(HOLD_MARKS_MS)], x_hold)
        n_dir = x.shape[0] // 2                             # trials alternate between the two modalities
        colors = [stim_color(i // 2, n_dir) for i in range(x.shape[0])]
        print(f'{RULE_LABEL[rule]}: ring size {size:.4f}; exact fixed points '
              + ', '.join(f'{n} above 1 at {np.linalg.norm(h - centre) / size:.2f} ring sizes (amplitude '
                          f'{float(amplitude(net, h)):.3f})' for h, n in fixed_points))

        # left: the Response period of the test trial, stored and exact fixed points
        ax = axes[row, 0]
        stored_path = args.model_dir / STORED_FIXED_POINTS / STORED_FILE[rule]
        if stored_path.exists():
            with np.load(stored_path, allow_pickle=False) as data:
                stored = project(data['xstar'].astype(float))
            ax.scatter(stored[:, 0], stored[:, 1], s=30, color='0.55', linewidths=0, zorder=2,
                       label=f'{len(stored)} fixed points {STORED_NOTE[rule]}')
        for i in range(x.shape[0]):
            path = project(states[i, go - 1:end])
            ax.plot(path[:, 0], path[:, 1], color=colors[i], lw=0.9, alpha=0.8, zorder=3)
        for stable in (True, False):
            points = [h for h, n_unstable in fixed_points if (n_unstable == 0) == stable]
            if points:
                xy = project(np.array(points))
                ax.scatter(xy[:, 0], xy[:, 1], s=120, marker='D', zorder=5, linewidths=1.8, edgecolors='k',
                           facecolors='k' if stable else 'none',
                           label=f'{len(points)} exact fixed point{"s" if len(points) > 1 else ""}, '
                                 f'{"stable" if stable else "unstable"}')
        for h_star, _ in fixed_points:                      # the projection hides the distance from the plane
            offset = h_star - centre
            out_of_plane = np.linalg.norm(offset - (offset @ plane.T) @ plane) / size
            if out_of_plane > OUT_OF_PLANE_NOTE:
                ax.annotate(f'{out_of_plane:.1f} ring sizes\nout of this plane', project(h_star)[0], xytext=(9, -5),
                            textcoords='offset points', fontsize=7, va='top', zorder=6)
        ax.set_title(f'{RULE_LABEL[rule]}: Response of the test trial ({int((end - go) * net.dt)} ms)', fontsize=11)

        # middle: the same plane with the Response input held
        ax = axes[row, 1]
        xy = project(ring)
        ax.scatter(xy[:, 0], xy[:, 1], s=10, color=colors, alpha=0.35, linewidths=0, zorder=2)
        handles = [Line2D([], [], ls='', marker='o', ms=4, color='0.6', alpha=0.6, label='end of the test trial')]
        n_final = 0
        for ms in HOLD_MARKS_MS:
            marker, area = MARK_STYLE[ms]
            last = ms == max(HOLD_MARKS_MS)
            xy = project(marks[ms])
            n_final = len(merge_points(marks[ms], SAME_POINT * size))
            ax.scatter(xy[:, 0], xy[:, 1], s=area, marker=marker, zorder=3 + ms / 1e6, linewidths=0.8,
                       edgecolors='k', facecolors='k' if last else colors)
            handles.append(Line2D([], [], ls='', marker=marker, ms=13 if last else 6, markeredgecolor='k',
                                  color='k' if last else '0.6',
                                  label=f'after {ms / 1000:g} s: {n_final} distinct state{"s" if n_final > 1 else ""}'))
        ax.legend(handles=handles, fontsize=8, loc='upper right', framealpha=0.9)
        ax.set_title('Response input held (colour: stimulus direction)', fontsize=11)
        axes[row, 0].legend(fontsize=8, loc='upper right', framealpha=0.9)
        for ax in axes[row, :2]:
            ax.set_aspect('equal')
            ax.set_xlabel('Response state PC1')
            ax.set_ylabel('Response state PC2')
            low, high = ax.get_ylim()
            ax.set_ylim(low, high + 0.45 * (high - low))    # room for the legend above the ring

        # right: the ring over time
        ax = axes[row, 2]
        seconds = curves[:, 0] / 1000
        ax.plot(seconds, curves[:, 1], color='k', lw=2, label='ring size (relative to the end of the test trial)')
        ax.plot(seconds, curves[:, 2], color='#7e3ff2', lw=2, label='output amplitude')
        ax.plot(seconds, curves[:, 3] / x.shape[0], color='0.55', lw=2, ls='--',
                label=f'distinct states (fraction of {x.shape[0]} trials)')
        ax.axvspan(0.3, 0.7, color='#d1d5db', alpha=0.6, lw=0, label='Response lengths of training')
        ax.set_xscale('log')
        ax.set_ylim(-0.03, 1.32)
        ax.set_xlabel('Time with the Response input on (s)')
        ax.set_title(f'Trial states over time: {n_final} point{"s" if n_final > 1 else ""} of the ring left '
                     f'after {max(HOLD_MARKS_MS) / 1000:g} s', fontsize=11)
        ax.legend(fontsize=8, loc='lower left', framealpha=0.9)
    fig.suptitle(f'{args.model_dir.name}\nResponse input held: the output keeps its amplitude and the states stay on '
                 'the ring, drifting along it to one or two stable points', fontsize=11)
    fig.tight_layout()
    target = args.out / 'held_response_input.png'
    fig.savefig(target, dpi=170)
    print('saved', target)


if __name__ == '__main__':
    main()
